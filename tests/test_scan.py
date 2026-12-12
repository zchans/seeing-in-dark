import numpy as np
import open3d as o3d
import pytest
import trimesh

from src.scan import BACKGROUND_LABEL, build_raycasting_scene, cast_rays, make_ray_directions, scan_room
from src.scene import generate_room


def _plane_x(d, half=5.0):
    """x = d 处的大平面。"""
    v = np.array([[d, -half, -half], [d, half, -half], [d, half, half], [d, -half, half]])
    return trimesh.Trimesh(v, [[0, 1, 2], [0, 2, 3]], process=False)


def test_perpendicular_ray_hits_known_plane_within_1mm():
    d = 2.345
    scene, _ = build_raycasting_scene([_plane_x(d)])
    t, _ = cast_rays(scene, np.zeros(3), np.array([[1.0, 0.0, 0.0]]))
    assert abs(t[0] - d) < 1e-3


def test_oblique_rays_land_on_plane_within_1mm():
    d = 3.0
    scene, _ = build_raycasting_scene([_plane_x(d, half=50.0)])
    rng = np.random.default_rng(0)
    dirs = rng.normal(size=(1000, 3))
    dirs[:, 0] = np.abs(dirs[:, 0]) + 0.3
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    origin = np.array([0.1, -0.2, 0.3])
    t, _ = cast_rays(scene, origin, dirs)
    hits = origin + dirs * t[:, None]
    assert np.isfinite(t).all()
    assert np.abs(hits[:, 0] - d).max() < 1e-3


@pytest.mark.parametrize("sensor", ["hdl32e", "vlp16"])
def test_ray_directions(cfg, sensor):
    s = cfg["sensors"][sensor]
    dirs, ring = make_ray_directions(s["n_lines"], s["vfov"], s["n_cols"])
    assert dirs.shape == (s["n_lines"] * s["n_cols"], 3)
    assert np.allclose(np.linalg.norm(dirs, axis=1), 1.0)
    el = np.rad2deg(np.arcsin(dirs[:, 2]))
    assert el.min() == pytest.approx(s["vfov"][0]) and el.max() == pytest.approx(s["vfov"][1])
    assert len(np.unique(ring)) == s["n_lines"]


@pytest.fixture(scope="module")
def scanned(cfg):
    out = []
    for seed in range(10):
        room = generate_room(seed, cfg)
        out.append((room, scan_room(room, np.random.default_rng([seed, 1]), cfg)))
    return out


def test_labels_match_object_class(scanned):
    for room, scan in scanned:
        classes = np.array([o.class_id for o in room.objects])
        obj = scan["object_id"] >= 0
        assert obj.any()
        assert (scan["label"][obj] == classes[scan["object_id"][obj]]).all()
        assert (scan["label"][~obj] == BACKGROUND_LABEL).all()


def test_points_lie_on_their_labeled_object(scanned):
    """独立的几何验证：每个物体点到它所标物体网格的距离 < 1 mm。"""
    for room, scan in scanned:
        for obj, mesh in zip(room.objects, room.object_meshes):
            pts = scan["points"][scan["object_id"] == obj.object_id]
            if len(pts) == 0:
                continue
            scene = o3d.t.geometry.RaycastingScene()
            scene.add_triangles(np.asarray(mesh.vertices, np.float32), np.asarray(mesh.faces, np.uint32))
            dist = scene.compute_distance(o3d.core.Tensor(pts)).numpy()
            assert dist.max() < 1e-3


def test_outputs_finite_and_respect_min_range(scanned, cfg):
    for _, scan in scanned:
        assert np.isfinite(scan["points"]).all()
        assert (scan["range"] >= cfg["scanner"]["r_min"]).all()
        assert np.allclose(np.linalg.norm(scan["points"] - scan["origin"], axis=1), scan["range"], atol=1e-3)


def test_scanner_outside_objects_and_inside_room(scanned, cfg):
    for room, scan in scanned:
        o = scan["origin"]
        assert (o > 0).all() and (o < room.size).all()
        for obj in room.objects:
            assert np.linalg.norm(o[:2] - obj.center[:2]) >= obj.footprint_radius


def test_line_choices(cfg):
    """每个房间的线数取自 line_choices，视场不变；未配置时固定为传感器线数。"""
    import copy
    c = copy.deepcopy(cfg)
    c["scanner"]["line_choices"] = [32, 16, 8]
    seen = set()
    for seed in range(30):
        scan = scan_room(generate_room(seed, c), np.random.default_rng([seed, 1]), c)
        seen.add(scan["n_lines"])
        assert scan["ring"].max() < scan["n_lines"]
    assert seen == {32, 16, 8}
    assert scan_room(generate_room(0, cfg), np.random.default_rng([0, 1]), cfg)["n_lines"] == 32


def test_fewer_lines_give_fewer_object_points(cfg):
    import copy
    counts = {}
    for lines in (32, 8):
        c = copy.deepcopy(cfg)
        c["scanner"]["line_choices"] = [lines]
        counts[lines] = sum(int((scan_room(generate_room(s, c), np.random.default_rng([s, 1]), c)
                                 ["object_id"] >= 0).sum()) for s in range(10))
    assert counts[8] < counts[32] / 2


def test_scan_reproducible(cfg):
    room = generate_room(3, cfg)
    a = scan_room(room, np.random.default_rng([3, 1]), cfg)
    b = scan_room(room, np.random.default_rng([3, 1]), cfg)
    assert np.array_equal(a["points"], b["points"]) and np.array_equal(a["object_id"], b["object_id"])


@pytest.mark.parametrize('line_step,col_step', [(1, 1), (2, 1), (4, 1), (1, 2), (1, 4), (2, 4)])
def test_thin_mask_keeps_exact_rings_and_columns(line_step, col_step):
    from src.scan import thin_mask

    ring = np.repeat(np.arange(8), 12)
    col = np.tile(np.arange(12), 8)
    mask = thin_mask(ring, col, line_step, col_step)
    expected = [(r, c) for r in range(0, 8, line_step) for c in range(0, 12, col_step)]
    assert list(zip(ring[mask], col[mask])) == expected
    assert np.array_equal(thin_mask(ring, col), np.ones(len(ring), dtype=bool))


def test_scan_columns_in_range_and_unique(scanned, cfg):
    n_cols = cfg['sensors'][cfg['scanner']['sensor']]['n_cols']
    for _, scan in scanned:
        assert scan['col'].shape == scan['ring'].shape == scan['object_id'].shape
        assert ((0 <= scan['col']) & (scan['col'] < n_cols)).all()
        pairs = np.column_stack([scan['ring'], scan['col']])
        assert len(np.unique(pairs, axis=0)) == len(pairs)


def test_scan_alone_preserves_points_and_random_state(cfg):
    import copy

    noisy = copy.deepcopy(cfg)
    noisy['scanner'].update(noise_std=0.02, dropout=0.1)
    room = generate_room(3, noisy)
    rng_a, rng_b = np.random.default_rng(42), np.random.default_rng(42)
    a = scan_room(room, rng_a, noisy, alone=False)
    b = scan_room(room, rng_b, noisy, alone=True)
    for key in a:
        assert np.array_equal(a[key], b[key])
    assert rng_a.random() == rng_b.random()
    assert {'alone_object_id', 'alone_ring', 'alone_col'} <= b.keys()
