import numpy as np
import pytest

from src.scan import scan_room
from src.scene import generate_room
from src.segment import ground_truth_groups


def test_ground_truth_groups(cfg):
    for seed in range(10):
        room = generate_room(seed, cfg)
        scan = scan_room(room, np.random.default_rng([seed, 1]), cfg)
        groups = ground_truth_groups(scan, room)
        hit = set(np.unique(scan["object_id"][scan["object_id"] >= 0]))
        assert {g.object_id for g in groups} == hit
        assert sum(g.n_points for g in groups) == int((scan["object_id"] >= 0).sum())
        for g in groups:
            assert g.class_id == room.objects[g.object_id].class_id
            assert g.room_id == seed


# ---- DBSCAN 分组 ---------------------------------------------------------------

from src.pipeline import dbscan_room  # noqa: E402
from src.segment import dbscan_labels, match_clusters, remove_planes  # noqa: E402


ORIGIN = (2.0, 2.0, 1.0)   # 扫描器在房间里


def _box_room(rng):
    """地面 + 两面墙（各 4 m）+ 两团相距 1 m 的小球形点云。"""
    floor = np.c_[rng.uniform(0, 4, (4000, 2)), np.zeros(4000)]
    wall = np.c_[np.zeros(2000), rng.uniform(0, 4, 2000), rng.uniform(0, 2.5, 2000)]
    blob_a = rng.normal((2.0, 2.0, 0.3), 0.08, (300, 3))
    blob_b = rng.normal((3.0, 2.0, 0.3), 0.08, (200, 3))
    pts = np.vstack([floor, wall, blob_a, blob_b])
    oid = np.r_[np.full(4000, -1), np.full(2000, -3), np.zeros(300, int), np.ones(200, int)]
    return pts, oid


def test_remove_planes_keeps_objects_drops_floor_and_wall():
    pts, oid = _box_room(np.random.default_rng(0))
    keep = remove_planes(pts, seed=0, origin=ORIGIN)
    assert keep[oid >= 0].mean() > 0.9
    assert keep[oid < 0].mean() < 0.02


def test_remove_planes_does_not_remove_small_object_faces():
    rng = np.random.default_rng(1)
    face = np.c_[rng.uniform(0, 0.8, 500), np.zeros(500), rng.uniform(0, 0.8, 500)]   # 0.8 m 的立方体侧面
    assert remove_planes(face, seed=0, origin=(0.4, -1.0, 0.4)).all()


def test_dbscan_separates_blobs_and_matching():
    pts, oid = _box_room(np.random.default_rng(2))
    keep = remove_planes(pts, seed=0, origin=ORIGIN)
    labels = dbscan_labels(pts[keep], eps=0.1, min_samples=10)
    found = match_clusters(labels, oid[keep], {0: 300, 1: 200})
    assert set(found) == {0, 1} and found[0][0] != found[1][0]
    assert all(iou > 0.8 for _, iou in found.values())


def test_match_requires_iou_half():
    # 一个簇吞并两个物体：较大物体 IoU = 300 / 500 = 0.6 被找到，较小的 0.4 算漏检
    labels = np.zeros(500, int)
    oid = np.r_[np.zeros(300, int), np.ones(200, int)]
    found = match_clusters(labels, oid, {0: 300, 1: 200})
    assert set(found) == {0} and found[0][1] == pytest.approx(0.6)


def test_dbscan_room_counts():
    pts, oid = _box_room(np.random.default_rng(3))
    scan = {"points": pts.astype(np.float32), "object_id": oid, "origin": np.array(ORIGIN)}
    rows, counts = dbscan_room(scan, 7, eps=0.1, min_samples=10, min_points=10,
                               fcfg={"d2_pairs": 200, "normal_knn": 10}, plane_seed=0)
    assert counts["gt_objects"] == 2 and counts["spurious_clusters"] == counts["clusters"] - 2
    assert all(r["found"] and r["x"].shape == (48,) for r in rows)


def test_plane_through_objects_is_not_removed():
    """两个大物体的侧面共面、合起来跨度 > 2 m，但物体其余部分在平面两侧：不是房间边界，不能去掉。"""
    rng = np.random.default_rng(4)
    face_a = np.c_[np.full(800, 2.0), rng.uniform(0.0, 1.0, 800), rng.uniform(0, 1.0, 800)]
    face_b = np.c_[np.full(800, 2.0), rng.uniform(2.0, 3.0, 800), rng.uniform(0, 1.0, 800)]
    body_a = np.c_[rng.uniform(1.0, 2.0, 600), np.full(600, 0.0), rng.uniform(0, 1.0, 600)]   # 平面一侧
    body_b = np.c_[rng.uniform(2.0, 3.0, 600), np.full(600, 3.0), rng.uniform(0, 1.0, 600)]   # 另一侧
    pts = np.vstack([face_a, face_b, body_a, body_b])
    keep = remove_planes(pts, seed=0, origin=(0.5, 1.5, 1.0))
    # 共面的 x = 2 竖直平面不能被当成墙；数据里没有地面，最底下一薄层可以被当成地面去掉
    removed = pts[~keep]
    assert len(removed) == 0 or np.ptp(removed[:, 2]) < 0.15
    assert keep[:1600].mean() > 0.9


def test_remove_planes_reproducible_on_simulated_room(cfg):
    """同一房间、同一种子，两次去平面结果逐点相同（规则 2：所有随机过程可复现）。"""
    from src.dataset import simulate
    _, scan = simulate(100000, cfg)
    k1 = remove_planes(scan["points"], 100000, scan["origin"], dist=0.05)
    k2 = remove_planes(scan["points"], 100000, scan["origin"], dist=0.05)
    assert np.array_equal(k1, k2)
    oid = scan["object_id"]
    assert k1[oid < 0].mean() < 0.05 and k1[oid >= 0].mean() > 0.8


def test_fit_plane_ransac_recovers_plane():
    from src.segment import fit_plane_ransac
    rng = np.random.default_rng(5)
    xy = rng.uniform(-2, 2, (3000, 2))
    plane = np.c_[xy, 0.5 * xy[:, 0] + 1.0 + rng.normal(0, 0.005, 3000)]
    outliers = rng.uniform(-2, 2, (300, 3))
    n, d, inl = fit_plane_ransac(np.vstack([plane, outliers]), np.random.default_rng(0), dist=0.02)
    true_n = np.array([0.5, 0.0, -1.0]) / np.linalg.norm([0.5, 0.0, -1.0])
    assert abs(abs(n @ true_n) - 1) < 1e-3
    assert inl[:3000].mean() > 0.99 and inl[3000:].mean() < 0.05


# ---- 稀疏扫描下的去平面（阶段 4 发现的问题的回归测试） --------------------------------------

def _main_cfg():
    from src.config import apply_condition, load_config, repo_root
    return apply_condition(load_config(repo_root() / "configs" / "main.json"), "main")


@pytest.mark.parametrize("seed,thinning", [(100501, (4, 1)), (100502, (4, 1)), (100034, (1, 1)),
                                           (100002, (4, 1)), (100022, (1, 1))])
def test_boundary_planes_on_sparse_and_tricky_rooms(seed, thinning):
    """这些房间曾出现：墙没去掉（稀疏扫描下最好的平面是横穿一圈扫描线的水平面；一群斜穿墙角的候选挤掉了墙），
    或物体被当成第二块地面 / 第六面墙删掉。现在墙地点几乎全部去掉，物体点大部分保留。"""
    from src.dataset import simulate
    from src.demo import thin_full_scan
    _, scan = simulate(seed, _main_cfg())
    s = thin_full_scan(scan, *thinning)
    keep = remove_planes(s["points"], seed, s["origin"], dist=0.05)
    oid = s["object_id"]
    assert keep[oid < 0].mean() < 0.03
    assert keep[oid >= 0].mean() > 0.7


def test_same_direction_rejects_second_floor():
    from src.segment import _same_direction
    origin = np.array([2.0, 2.0, 1.0])
    floor_up = np.array([0.0, 0.0, 1.0])
    # 离地 0.5 m、微斜 4° 的平面，扫描器在它上方：朝向与地面相同，应被排除
    n = np.array([np.sin(np.deg2rad(4)), 0.0, np.cos(np.deg2rad(4))])
    assert _same_direction(n, -0.5, origin, [floor_up])
    # 天花板朝下：不重复
    assert not _same_direction(np.array([0.0, 0.0, 1.0]), -3.0, origin, [floor_up])


def test_cluster_labels_variants_split_and_merge():
    """两条相距 0.4 m 的水平线（同一物体在稀疏扫描下的两条线）：三维 eps 0.3 拆成两组，z 压缩或只看水平面则合成一组。"""
    from src.pipeline import cluster_labels
    x = np.linspace(0, 0.5, 30)
    pts = np.r_[np.c_[x, np.zeros(30), np.full(30, 0.2)], np.c_[x, np.zeros(30), np.full(30, 0.6)]]
    base = cluster_labels(pts, {"method": "dbscan", "eps": 0.3, "min_samples": 5, "z_scale": 1.0})
    assert len(np.unique(base[base >= 0])) == 2
    for z in (0.5, 0.0):
        lab = cluster_labels(pts, {"method": "dbscan", "eps": 0.3, "min_samples": 5, "z_scale": z})
        assert len(np.unique(lab[lab >= 0])) == 1
    h = cluster_labels(pts, {"method": "hdbscan", "min_cluster_size": 10})
    assert len(h) == 60
