import numpy as np
import open3d as o3d
import pytest
import trimesh
from scipy.stats import ks_2samp

from src.scene import CLASSES, generate_room, make_shape_mesh


@pytest.fixture(scope="module")
def rooms(cfg):
    return [generate_room(s, cfg) for s in range(200)]


def test_object_count_in_range(rooms, cfg):
    lo, hi = cfg["room"]["n_objects"]
    assert all(lo <= len(r.objects) <= hi for r in rooms)


def test_objects_inside_room(rooms):
    for r in rooms:
        for m in r.object_meshes:
            lo, hi = m.bounds
            assert (lo >= -1e-9).all() and (hi <= r.size + 1e-9).all()


def test_footprints_do_not_overlap(rooms, cfg):
    margin = cfg["room"]["margin"]
    for r in rooms:
        for i, a in enumerate(r.objects):
            for b in r.objects[i + 1:]:
                d = np.linalg.norm(a.center[:2] - b.center[:2])
                assert d >= a.footprint_radius + b.footprint_radius + margin - 1e-9


def test_object_volumes_do_not_overlap(rooms):
    """独立于外接圆逻辑的检查：A 表面上的采样点不能落在 B 内部。"""
    for r in rooms[:30]:
        for i, a in enumerate(r.object_meshes):
            pts = trimesh.sample.sample_surface(a, 500, seed=i)[0].astype(np.float32)
            for j, b in enumerate(r.object_meshes):
                if i == j:
                    continue
                scene = o3d.t.geometry.RaycastingScene()
                scene.add_triangles(np.asarray(b.vertices, np.float32), np.asarray(b.faces, np.uint32))
                assert scene.compute_occupancy(o3d.core.Tensor(pts)).numpy().sum() == 0


def test_footprint_radius_covers_mesh(rooms):
    for r in rooms[:50]:
        for o, m in zip(r.objects, r.object_meshes):
            horizontal = np.linalg.norm(m.vertices[:, :2] - o.center[:2], axis=1)
            assert horizontal.max() <= o.footprint_radius + 1e-6


@pytest.mark.parametrize("shape", CLASSES)
def test_mesh_watertight_on_floor_with_given_size(shape):
    m = make_shape_mesh(shape, width=0.6, height=0.9 if shape not in ("sphere", "cube") else 0.6,
                        yaw=0.7, center=(2.0, 3.0))
    assert m.is_watertight
    assert abs(m.bounds[0][2]) < 1e-9
    assert abs((m.bounds[1][2] - m.bounds[0][2]) - (0.6 if shape in ("sphere", "cube") else 0.9)) < 1e-6


def test_same_seed_same_room_different_seed_differs(cfg):
    a, b, c = generate_room(7, cfg), generate_room(7, cfg), generate_room(8, cfg)
    assert [o.shape for o in a.objects] == [o.shape for o in b.objects]
    assert all(np.allclose(m1.vertices, m2.vertices) for m1, m2 in zip(a.object_meshes, b.object_meshes))
    assert not (len(a.objects) == len(c.objects)
                and all(np.allclose(o1.center, o2.center) for o1, o2 in zip(a.objects, c.objects)))


def test_scale_independent_of_class(cfg):
    """整体尺度 s 的分布对每一类都相同（该类 vs 其余各类的 KS 检验）。"""
    objs = [o for s in range(500) for o in generate_room(s, cfg).objects]
    scale = np.array([o.scale for o in objs])
    cls = np.array([o.class_id for o in objs])
    for c in range(len(CLASSES)):
        assert ks_2samp(scale[cls == c], scale[cls != c]).pvalue > 0.01
