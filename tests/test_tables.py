"""多密度特征表、结构化抽稀、物体单独存在时的命中（可见率）的测试。"""
import copy

import numpy as np
import pytest

from src.config import apply_condition, load_config, repo_root
from src.dataset import (OBJECT_COLUMNS, TABLE_COLUMNS, build_table, build_tables, build_tables_from_frozen,
                         cached_tables, freeze_split, room_record, simulate, tables_for_record,
                         visibility_counts)
from src.scan import scan_room, thin_mask
from src.scene import generate_room

THINNINGS = [(1, 1), (2, 1), (4, 1), (1, 2), (1, 4)]
SEEDS = list(range(100500, 100512))


@pytest.fixture(scope="module")
def main_cfg():
    return load_config(repo_root() / "configs" / "main.json")


@pytest.fixture(scope="module")
def tables(main_cfg):
    return build_tables(SEEDS, main_cfg, THINNINGS, workers=1)


def _ray_set(ring, col):
    return set(zip(ring.tolist(), col.tolist()))


def test_scene_hits_are_subset_of_alone_hits(main_cfg):
    """物体在房间里被打到的射线，一定也在它单独存在时打到（遮挡只会减少命中）。"""
    for seed in SEEDS[:6]:
        _, scan = simulate(seed, main_cfg, alone=True)
        for k in np.unique(scan["alone_object_id"]):
            in_scene = scan["object_id"] == k
            alone = scan["alone_object_id"] == k
            assert _ray_set(scan["ring"][in_scene], scan["col"][in_scene]) <= \
                _ray_set(scan["alone_ring"][alone], scan["alone_col"][alone])


def test_dropout_applies_to_alone_hits_too(main_cfg):
    """随机丢点的射线在“单独存在”的统计里同样无效；丢点不改变扫描器位置和其余随机数。"""
    cfg = copy.deepcopy(main_cfg)
    cfg["scanner"]["dropout"] = 1.0
    _, scan = simulate(SEEDS[0], cfg, alone=True)
    assert len(scan["points"]) == 0 and len(scan["alone_object_id"]) == 0
    cfg["scanner"]["dropout"] = 0.5
    _, half = simulate(SEEDS[0], cfg, alone=True)
    _, full = simulate(SEEDS[0], main_cfg, alone=True)
    assert np.array_equal(half["origin"], full["origin"])
    assert 0.4 < len(half["alone_object_id"]) / len(full["alone_object_id"]) < 0.6
    for k in np.unique(half["alone_object_id"]):
        in_scene, alone = half["object_id"] == k, half["alone_object_id"] == k
        assert _ray_set(half["ring"][in_scene], half["col"][in_scene]) <= \
            _ray_set(half["alone_ring"][alone], half["alone_col"][alone])
        assert _ray_set(half["alone_ring"][alone], half["alone_col"][alone]) <= \
            _ray_set(full["alone_ring"][full["alone_object_id"] == k], full["alone_col"][full["alone_object_id"] == k])


def test_single_object_room_has_no_occlusion(main_cfg):
    """房间里只有一个物体时，“单独存在的命中”与实际命中完全相同。"""
    room = generate_room(3, main_cfg)
    room.objects, room.object_meshes = room.objects[:1], room.object_meshes[:1]
    scan = scan_room(room, np.random.default_rng([3, 1]), main_cfg, alone=True)
    on_obj = scan["object_id"] == 0
    assert on_obj.sum() > 0
    assert _ray_set(scan["ring"][on_obj], scan["col"][on_obj]) == \
        _ray_set(scan["alone_ring"], scan["alone_col"])


def test_blocked_object_counts_as_occluded_not_blind(main_cfg):
    """把一个大立方体挡在扫描器和小球之间：小球在房间里没有点，但单独存在时有点。"""
    from src.scene import ObjectSpec, Room, make_shape_mesh, make_structure_meshes

    size = np.array([6.0, 6.0, 3.0])
    specs = [("cube", 1.0, 1.0, (3.0, 3.0)), ("sphere", 0.4, 0.4, (4.5, 3.0))]
    objects, meshes = [], []
    for k, (shape, w, h, c) in enumerate(specs):
        objects.append(ObjectSpec(k, shape, k, w, w, h, 0.0, np.array([c[0], c[1], 0.0]), w))
        meshes.append(make_shape_mesh(shape, w, h, 0.0, c))
    room = Room(0, size, objects, meshes, make_structure_meshes(size))

    # 不经过随机的扫描器位置：直接用底层函数从指定位置投射（扫描器、立方体、小球三者共线）
    from src.scan import build_raycasting_scene, cast_rays, hits_alone, make_ray_directions
    sensor = main_cfg["sensors"]["hdl32e"]
    dirs, _ = make_ray_directions(sensor["n_lines"], sensor["vfov"], sensor["n_cols"])
    origin = np.array([1.0, 3.0, 0.3])
    scene, ids = build_raycasting_scene(list(room.structure_meshes.values()) + meshes)
    t, gid = cast_rays(scene, origin, dirs)
    sphere_gid = ids[-1]
    alone = hits_alone(room, origin, dirs, main_cfg["scanner"]["r_min"])
    assert (gid[np.isfinite(t)] == sphere_gid).sum() == 0     # 在房间里完全被挡住
    assert alone[1].sum() > 0                                 # 单独存在时能打到 -> 属于“被遮挡”
    assert alone[0].sum() > 0


def test_thinned_points_are_a_subset_of_the_full_scan(main_cfg):
    rec = room_record(SEEDS[0], main_cfg)
    for line_step, col_step in THINNINGS:
        keep = thin_mask(rec["ring"], rec["col"], line_step, col_step)
        assert (rec["ring"][keep] % line_step == 0).all() and (rec["col"][keep] % col_step == 0).all()
        # 同一次噪声：抽稀只是取子集，不重新采样
        assert np.array_equal(rec["points"][keep], rec["points"][np.nonzero(keep)[0]])
    full = tables_for_record(rec, [(1, 1)], main_cfg["features"])[(1, 1)][1]
    half = tables_for_record(rec, [(2, 1)], main_cfg["features"])[(2, 1)][1]
    for a, b in zip(full, half):
        assert b["n_points"] <= a["n_points"] and b["n_alone"] <= a["n_alone"]


def test_thinned_tables_are_paired_with_full_density(tables):
    """抽稀后参与分类的物体，都是完整密度下同一个房间的同一个物体，类别相同、点数更少。"""
    full = tables[(1, 1)]["table"]
    index = {(r, o): i for i, (r, o) in enumerate(zip(full["room_id"], full["object_id"]))}
    for t in THINNINGS[1:]:
        tab = tables[t]["table"]
        assert len(tab["y"]) > 0
        for r, o, y, n in zip(tab["room_id"], tab["object_id"], tab["y"], tab["n_points"]):
            i = index[(r, o)]
            assert full["y"][i] == y and n < full["n_points"][i]
    # 每 2 条线保留一条：物体上的点数大约减半
    ratio = tables[(2, 1)]["table"]["n_points"].sum() / full["n_points"].sum()
    assert 0.4 < ratio < 0.6


def test_ring_count_shrinks_with_line_thinning_only(tables):
    full, lines4, cols4 = (tables[t]["table"] for t in ((1, 1), (4, 1), (1, 4)))
    assert lines4["n_rings"].mean() < full["n_rings"].mean() / 2
    assert cols4["n_rings"].mean() > full["n_rings"].mean() * 0.8


def test_full_density_table_matches_legacy_builder(cfg):
    """完整密度下，新表与旧的 build_table 得到完全相同的特征（Pilot 配置）。"""
    seeds = list(range(8))
    old, _, counts = build_table(seeds, cfg, workers=1)
    new = build_tables(seeds, cfg, [(1, 1)], workers=1)[(1, 1)]
    for k in ("room_id", "object_id", "y", "n_points", "distance", "x", "x_size"):
        assert np.array_equal(old[k], new["table"][k]), k
    vis = visibility_counts(new["objects"], cfg["features"]["min_points"])
    assert vis["blind_spot"] + vis["occluded"] == counts["never_hit"]
    assert vis["below_min_points"] == counts["below_min_points"] and vis["classified"] == counts["classified"]


def test_visibility_counts_add_up(tables, main_cfg):
    for parts in tables.values():
        vis = visibility_counts(parts["objects"], main_cfg["features"]["min_points"])
        assert vis["blind_spot"] + vis["occluded"] + vis["below_min_points"] + vis["classified"] == vis["objects"]
        assert vis["classified"] == len(parts["table"]["y"])
        assert (parts["objects"]["n_points"] <= parts["objects"]["n_alone"]).all()


def test_noisy_and_clean_scans_are_paired(main_cfg):
    """clean 条件与 main 条件：同一扫描器位置、同一组命中射线，只差沿射线方向的噪声。"""
    clean_cfg = apply_condition(main_cfg, "clean")
    _, noisy = simulate(SEEDS[1], main_cfg)
    _, clean = simulate(SEEDS[1], clean_cfg)
    assert np.array_equal(noisy["origin"], clean["origin"])
    for k in ("object_id", "ring", "col"):
        assert np.array_equal(noisy[k], clean[k]), k
    err = noisy["range"] - clean["range"]
    assert abs(err.std() - main_cfg["scanner"]["noise_std"]) < 0.002 and abs(err.mean()) < 0.001
    # 噪声沿射线方向：带噪点仍在扫描器到无噪点的连线上
    d_clean = clean["points"] - clean["origin"]
    d_noisy = noisy["points"] - noisy["origin"]
    cos = (d_clean * d_noisy).sum(1) / (np.linalg.norm(d_clean, axis=1) * np.linalg.norm(d_noisy, axis=1))
    assert cos.min() > 1 - 1e-6


def test_vlp16_condition_changes_sensor_only_for_the_scan(main_cfg):
    vlp = apply_condition(main_cfg, "vlp16")
    room_a, scan = simulate(SEEDS[2], vlp)
    room_b, _ = simulate(SEEDS[2], main_cfg)
    assert [(o.shape, o.scale) for o in room_a.objects] == [(o.shape, o.scale) for o in room_b.objects]
    assert scan["ring"].max() < 16 and scan["col"].max() < 900


def test_parallel_and_cache_match_serial(tables, main_cfg, tmp_path):
    par = build_tables(SEEDS, main_cfg, THINNINGS, workers=2)
    cached = cached_tables("t", SEEDS, main_cfg, THINNINGS, tmp_path, workers=1)
    again = cached_tables("t", SEEDS, main_cfg, THINNINGS, tmp_path, workers=1)
    assert len(list(tmp_path.glob("t_*.npz"))) == 1
    for other in (par, cached, again):
        for t in THINNINGS:
            for part, columns in (("table", TABLE_COLUMNS), ("objects", OBJECT_COLUMNS)):
                for k in columns:
                    assert np.array_equal(tables[t][part][k], other[t][part][k]), (t, part, k)


def test_cache_key_depends_on_scan_settings(main_cfg, tmp_path):
    cached_tables("t", SEEDS[:2], main_cfg, [(1, 1)], tmp_path, workers=1)
    cached_tables("t", SEEDS[:2], apply_condition(main_cfg, "clean"), [(1, 1)], tmp_path, workers=1)
    cached_tables("t", SEEDS[:2], main_cfg, [(1, 1), (2, 1)], tmp_path, workers=1)
    assert len(list(tmp_path.glob("t_*.npz"))) == 3


def test_frozen_files_give_identical_tables(main_cfg, tmp_path):
    """冻结文件（含列号与单独存在的命中）与现场生成得到完全相同的多密度表。"""
    seeds = SEEDS[:4]
    freeze_split(seeds, main_cfg, tmp_path, workers=1)
    live = build_tables(seeds, main_cfg, THINNINGS, workers=1)
    frozen = build_tables_from_frozen(seeds, main_cfg, tmp_path, THINNINGS, workers=1)
    for t in THINNINGS:
        for part, columns in (("table", TABLE_COLUMNS), ("objects", OBJECT_COLUMNS)):
            for k in columns:
                assert np.array_equal(live[t][part][k], frozen[t][part][k]), (t, part, k)


def test_empty_table_keeps_all_objects(main_cfg):
    """没有任何物体达到点数下限时，特征表为空但物体表仍然完整（不静默丢弃）。"""
    cfg = copy.deepcopy(main_cfg)
    cfg["features"]["min_points"] = 10 ** 9
    parts = build_tables(SEEDS[:2], cfg, [(1, 1)], workers=1)[(1, 1)]
    assert len(parts["table"]["y"]) == 0
    vis = visibility_counts(parts["objects"], cfg["features"]["min_points"])
    assert vis["classified"] == 0 and vis["objects"] == len(parts["objects"]["y"]) > 0
