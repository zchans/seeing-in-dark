"""不使用真值的完整流程：RANSAC 去平面 -> DBSCAN 分组 -> 特征。用于“DBSCAN vs 真值分组”对照与 Demo。

评估时每个真值物体（点数 >= min_points）要么被某个簇以 IoU >= 0.5 “找到”，要么算漏检；
找到的物体用匹配簇的点提取特征，分类器只看到簇的点。多余的簇（没有匹配任何物体）单独计数。
"""
import numpy as np

from src.challenge import simulate_challenge
from src.dataset import simulate
from src.features import extract_features
from src.ring_features import extract_ring_features
from src.segment import dbscan_labels, match_clusters, remove_planes


def dbscan_room(scan, room_id, eps, min_samples, min_points, fcfg, plane_seed, keep=None, iou_threshold=0.5,
                plane_dist=0.03):
    """一个房间的 DBSCAN 评估行。keep 为已算好的去平面掩码（调参时复用）。

    返回 (rows, counts)：rows 每个真值物体一行（found、iou、n_cluster_points、特征）；
    counts 含真值物体数、点数够的簇数、多余的簇数。
    """
    if keep is None:
        keep = remove_planes(scan["points"], plane_seed, scan["origin"], dist=plane_dist)
    pts, oid = scan["points"][keep], scan["object_id"][keep]
    labels = dbscan_labels(pts, eps, min_samples)
    sizes = np.bincount(labels[labels >= 0]) if (labels >= 0).any() else np.zeros(0, int)
    labels = np.where((labels >= 0) & (sizes[np.maximum(labels, 0)] >= min_points) if len(sizes) else False,
                      labels, -1)
    full_oid = scan["object_id"]
    ids, counts = np.unique(full_oid[full_oid >= 0], return_counts=True)
    gt = {int(k): int(n) for k, n in zip(ids, counts) if n >= min_points}
    found = match_clusters(labels, oid, gt, iou_threshold)
    rows = []
    for k in sorted(gt):
        row = {"room_id": int(room_id), "object_id": k, "found": k in found,
               "iou": found[k][1] if k in found else 0.0, "n_cluster_points": 0, "x": None}
        if k in found:
            cp = pts[labels == found[k][0]]
            row["n_cluster_points"] = int(len(cp))
            row["x"] = extract_features(cp, np.random.default_rng([int(room_id), 3, k]),
                                        fcfg["d2_pairs"], fcfg["normal_knn"])
        rows.append(row)
    n_clusters = len(np.unique(labels[labels >= 0]))
    counts = {"gt_objects": len(gt), "clusters": n_clusters, "spurious_clusters": n_clusters - len(found)}
    return rows, counts


def dbscan_rooms_worker(args):
    """多进程用：模拟一个房间（普通或挑战）；每个平面阈值去平面一次，再对每组 (plane_dist, eps, min_samples) 做 DBSCAN。"""
    seed, cfg, ccfg, settings, min_points, iou_threshold = args
    scan = simulate(seed, cfg)[1] if ccfg is None else simulate_challenge(seed, cfg, ccfg, alone=False)[1]
    keeps = {pd: remove_planes(scan["points"], int(seed), scan["origin"], dist=pd) for pd in {s[0] for s in settings}}
    return {tuple(s): dbscan_room(scan, seed, s[1], s[2], min_points, cfg["features"], int(seed), keeps[s[0]],
                                  iou_threshold)
            for s in settings}


# ---- 阶段 5：分组方法的比较（稀疏扫描） ------------------------------------------------

def cluster_labels(points, setting):
    """按 setting 分组：{"method": "dbscan", "eps", "min_samples", "z_scale"} 或 {"method": "hdbscan", "min_cluster_size"}。

    z_scale < 1 时先把竖直坐标缩小再聚类（稀疏扫描的空隙在竖直方向）；z_scale = 0 即只在水平面上聚类
    （物体不堆叠，同一位置的点属于同一个物体）。
    """
    p = np.asarray(points, np.float64).copy()
    if len(p) == 0:
        return np.zeros(0, int)
    p[:, 2] *= setting.get("z_scale", 1.0)
    if setting["method"] == "dbscan":
        return dbscan_labels(p, setting["eps"], setting["min_samples"])
    if setting["method"] == "hdbscan":
        from sklearn.cluster import HDBSCAN
        if len(p) < setting["min_cluster_size"]:
            return np.full(len(p), -1)
        return HDBSCAN(min_cluster_size=setting["min_cluster_size"], copy=True).fit_predict(p)
    raise ValueError(f"unknown method {setting['method']!r}")


def grouping_room(scan, room_id, keep, setting, min_points, fcfg, iou_threshold=0.5, with_features=True):
    """一个房间、一种分组设置：每个真值物体（≥ min_points）是否被找到；找到的给出 48 维特征、轮廓特征和簇的点数。

    rows：(room_id, object_id, 是否找到, 特征, 轮廓特征, 簇点数)；另给簇计数。
    """
    pts, oid = scan["points"][keep], scan["object_id"][keep]
    labels = cluster_labels(pts, setting)
    if (labels >= 0).any():
        sizes = np.bincount(labels[labels >= 0])
        labels = np.where((labels >= 0) & (sizes[np.maximum(labels, 0)] >= min_points), labels, -1)
    full_oid = scan["object_id"]
    ids, counts = np.unique(full_oid[full_oid >= 0], return_counts=True)
    gt = {int(k): int(n) for k, n in zip(ids, counts) if n >= min_points}
    found = match_clusters(labels, oid, gt, iou_threshold)
    rows = []
    rings = scan["ring"][keep]
    for k in sorted(gt):
        x = xr = None
        n_cluster = 0
        if with_features and k in found:
            m = labels == found[k][0]
            x = extract_features(pts[m], np.random.default_rng([int(room_id), 3, k]), fcfg["d2_pairs"], fcfg["normal_knn"])
            xr = extract_ring_features(pts[m], rings[m])
            n_cluster = int(m.sum())
        rows.append((int(room_id), k, k in found, x, xr, n_cluster))
    n_clusters = len(np.unique(labels[labels >= 0]))
    return rows, {"gt_objects": len(gt), "clusters": n_clusters, "spurious_clusters": n_clusters - len(found)}


def grouping_variants_worker(args):
    """多进程用：一个房间（普通或挑战），各密度去平面一次，再对每组设置分组。

    返回 {(密度, 设置序号): (rows, counts)}。settings_by_density 为 {密度: [(序号, setting), ...]}。
    """
    from src.demo import thin_full_scan
    seed, cfg, ccfg, settings_by_density, plane_dist, min_points, iou_threshold, with_features = args
    scan = simulate(seed, cfg)[1] if ccfg is None else simulate_challenge(seed, cfg, ccfg, alone=False)[1]
    out = {}
    for t, settings in settings_by_density.items():
        s = thin_full_scan(scan, *t)
        keep = remove_planes(s["points"], int(seed), s["origin"], dist=plane_dist)
        for i, setting in settings:
            out[(tuple(t), i)] = grouping_room(s, seed, keep, setting, min_points, cfg["features"], iou_threshold,
                                               with_features)
    return out


def final_system_worker(args):
    """最终测试用：读一个冻结的测试房间，按种子重新生成完整扫描（含墙和地面），
    先核对物体上的点与冻结文件逐点相同，再按各密度、各分组设置运行全自动流程（含特征与轮廓特征）。"""
    from src.dataset import load_frozen
    from src.demo import thin_full_scan
    seed, cfg, frozen_file, settings_by_density, plane_dist, min_points, iou_threshold = args
    frozen = load_frozen(frozen_file)
    scan = simulate(seed, cfg)[1]
    obj = scan["object_id"] >= 0
    if not (np.array_equal(scan["points"][obj], frozen["points"]) and np.array_equal(scan["ring"][obj], frozen["ring"])):
        raise RuntimeError(f"room {seed}: regenerated scan differs from the frozen file")
    out = {}
    for t, settings in settings_by_density.items():
        s = thin_full_scan(scan, *t)
        keep = remove_planes(s["points"], int(seed), s["origin"], dist=plane_dist)
        for i, setting in settings:
            out[(tuple(t), i)] = grouping_room(s, seed, keep, setting, min_points, cfg["features"], iou_threshold, True)
    return out
