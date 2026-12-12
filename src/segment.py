"""把扫描点按物体分组：真值分组（主实验）与 RANSAC 去平面 + DBSCAN（不用真值，阶段 3 对照与 Demo）。"""
from dataclasses import dataclass

import numpy as np


@dataclass
class Cluster:
    room_id: int
    object_id: int
    class_id: int
    points: np.ndarray   # (n, 3)，世界坐标；特征提取时再平移到质心
    distance: float      # 质心到扫描器的水平距离（元数据，不作为特征）

    @property
    def n_points(self):
        return len(self.points)


def ground_truth_groups(scan, room):
    """按真值 object_id 分组，只返回至少被打到一个点的物体。"""
    clusters = []
    for obj in room.objects:
        pts = scan["points"][scan["object_id"] == obj.object_id]
        if len(pts) == 0:
            continue
        dist = float(np.linalg.norm(pts.mean(0)[:2] - scan["origin"][:2]))
        clusters.append(Cluster(room.room_id, obj.object_id, obj.class_id, pts, dist))
    return clusters


# ---- DBSCAN 分组：不使用真值 -------------------------------------------------------

def fit_plane_ransac(points, rng, dist, n_iter=1000, n_score=4000):
    """RANSAC 平面拟合（numpy 实现，随机数只来自 rng，可复现）。

    Open3D 的 segment_plane 内部多线程，同一种子两次运行结果可能不同，所以不用它。
    候选平面由随机三点确定，在至多 n_score 个随机点上计内点数，取最多者（并列取先出现者），
    再用全部内点做最小二乘（SVD）精修。返回 (单位法向, d, 内点掩码)，平面为 n·x + d = 0。
    """
    pts = np.asarray(points, np.float64)
    m = len(pts)
    sub = pts if m <= n_score else pts[rng.choice(m, n_score, replace=False)]
    tri = rng.integers(0, m, (n_iter, 3))
    a, b, c = pts[tri[:, 0]], pts[tri[:, 1]], pts[tri[:, 2]]
    normal = np.cross(b - a, c - a)
    length = np.linalg.norm(normal, axis=1)
    ok = length > 1e-12
    if not ok.any():
        return None, None, np.zeros(m, bool)
    normal, a = normal[ok] / length[ok, None], a[ok]
    d = -np.einsum("ij,ij->i", normal, a)
    best = int(np.argmax((np.abs(sub @ normal.T + d) < dist).sum(0)))
    n0, d0 = normal[best], d[best]
    inliers = np.abs(pts @ n0 + d0) < dist
    if inliers.sum() >= 3:
        q = pts[inliers]
        center = q.mean(0)
        n0 = np.linalg.svd(q - center, full_matrices=False)[2][-1]
        d0 = -float(n0 @ center)
        inliers = np.abs(pts @ n0 + d0) < dist
    return n0, d0, inliers


def _facing(n, d, origin):
    """平面法向翻转到指向扫描器一侧，返回单位向量。"""
    return n if float(n @ origin + d) >= 0 else -n


def _same_direction(n, d, origin, removed, max_angle_deg=10.0):
    """朝向扫描器的法向与某个已去掉的边界平面相同（夹角 < max_angle_deg）。

    房间是凸的：每个朝向最多一块边界（一块地面、每面墙一块）。地面去掉之后，
    “贴地一层”或稀疏扫描时一圈扫描线扫过几个矮物体形成的近似平面，下方都已没有点，
    会被误当成第二块地面；按朝向排除它们。
    """
    cos_max = np.cos(np.deg2rad(max_angle_deg))
    f = _facing(n, d, origin)
    return any(float(f @ fe) >= cos_max for fe in removed)


def fit_boundary_plane(points, origin, rng, dist, n_iter=1000, n_score=4000, top_k=50, min_extent=2.0,
                       max_behind=0.01, behind_tol=0.1, min_inliers=100, removed=(), max_tilt_deg=5.0):
    """在候选平面里找内点最多、且是房间边界的那个（numpy RANSAC，随机数只来自 rng）。

    边界平面的条件（不使用房间尺寸）：
    - 内点跨度（三个方向的最大边）>= min_extent 米，内点数 >= min_inliers：物体自身的面（最大约 1.4 m）不算；
    - 其余点几乎都在扫描器一侧（另一侧、离平面超过 behind_tol 的点 < max_behind）：
      房间是凸的、扫描器在房间里，墙和地面后面不会有点；穿过物体或横穿一圈扫描线的平面两侧都有点。
    - 朝向不与已去掉的边界平面重复（removed 为它们朝向扫描器的法向；见 _same_direction）；
    - 与重力对齐：接近水平（地面、天花板）或接近竖直（墙），偏差 <= max_tilt_deg。扫描器水平安装，
      真实机器人可由 IMU 得到重力方向；这条排除了斜穿墙角、斜穿一圈扫描线的平面；
    - 墙与第一面已找到的墙平行或垂直（室内常用的“曼哈顿世界”假设）：排除恰好穿过几个物体侧面的竖直平面。
    先对全部候选向量化地检查后两条，再在合格者中按内点数从高到低检查跨度（至多 top_k 个）。
    只看内点最多的几个候选不行：它们常是同一个“斜穿墙角和残留地面点”的平面的变体，把真正的墙挤出去。
    返回 (单位法向, d, 内点掩码)；没有合格的平面时返回 None。
    """
    pts = np.asarray(points, np.float64)
    m = len(pts)
    if m < 3:
        return None
    origin = np.asarray(origin, float)
    sub = pts if m <= n_score else pts[rng.choice(m, n_score, replace=False)]
    scale = m / len(sub)
    tri = rng.integers(0, m, (n_iter, 3))
    a, b, c = pts[tri[:, 0]], pts[tri[:, 1]], pts[tri[:, 2]]
    normal = np.cross(b - a, c - a)
    length = np.linalg.norm(normal, axis=1)
    ok = length > 1e-12
    normal, a = normal[ok] / length[ok, None], a[ok]
    d = -np.einsum("ij,ij->i", normal, a)
    side = np.sign(normal @ origin + d)
    side[side == 0] = 1.0
    resid = (sub @ normal.T + d) * side                       # 扫描器一侧为正
    counts = (np.abs(resid) < dist).sum(0)
    behind = (resid < -behind_tol).mean(0)
    if len(removed):
        facing = normal * side[:, None]
        dup = (facing @ np.asarray(removed).T >= np.cos(np.deg2rad(10.0))).any(1)
    else:
        dup = np.zeros(len(d), bool)
    nz = np.abs(normal[:, 2])
    aligned = (nz >= np.cos(np.deg2rad(max_tilt_deg))) | (nz <= np.sin(np.deg2rad(max_tilt_deg)))
    sin_t, cos_t = np.sin(np.deg2rad(max_tilt_deg)), np.cos(np.deg2rad(max_tilt_deg))
    walls = [w for w in removed if abs(w[2]) <= sin_t]
    if walls:
        w = np.asarray(walls[0][:2]) / np.linalg.norm(walls[0][:2])
        h = normal[:, :2] / np.maximum(np.linalg.norm(normal[:, :2], axis=1, keepdims=True), 1e-12)
        c_ = np.abs(h @ w)
        aligned &= (nz >= cos_t) | (c_ >= cos_t) | (c_ <= sin_t)
    good = (behind < max_behind) & ~dup & aligned & (counts * scale >= min_inliers)
    for j in np.flatnonzero(good)[np.argsort(-counts[good], kind="stable")][:top_k]:
        inl_sub = np.abs(resid[:, j]) < dist
        if np.ptp(sub[inl_sub], axis=0).max() < min_extent:
            continue
        # 用全部内点做最小二乘精修，再在全部点上复核一次
        inliers = np.abs(pts @ normal[j] + d[j]) < dist
        q = pts[inliers]
        center = q.mean(0)
        n0 = np.linalg.svd(q - center, full_matrices=False)[2][-1]
        d0 = -float(n0 @ center)
        inliers = np.abs(pts @ n0 + d0) < dist
        s0 = 1.0 if n0 @ origin + d0 >= 0 else -1.0
        nz0 = abs(n0[2])
        aligned0 = nz0 >= cos_t or nz0 <= sin_t
        if aligned0 and walls and nz0 < cos_t:
            c0 = abs(n0[:2] @ w) / max(np.linalg.norm(n0[:2]), 1e-12)
            aligned0 = c0 >= cos_t or c0 <= sin_t
        if (aligned0 and inliers.sum() >= min_inliers and np.ptp(pts[inliers], axis=0).max() >= min_extent
                and ((pts @ n0 + d0) * s0 < -behind_tol).mean() < max_behind
                and not _same_direction(n0, d0, origin, removed)):
            return n0, d0, inliers
    return None


def remove_planes(points, seed, origin, dist=0.03, max_planes=8, n_iter=1000, min_share=0.01, **boundary):
    """反复找出并去掉房间的边界平面（地面、墙、天花板），返回保留点的布尔掩码。

    每一轮调用 fit_boundary_plane；找不到合格的边界平面时停止。origin 是扫描器位置（机器人知道自己在哪）。
    边界平面的内点至少占整次扫描点数的 min_share（且不少于 100 个）。
    """
    pts = np.asarray(points, np.float64)
    boundary.setdefault("min_inliers", max(100, int(min_share * len(pts))))
    keep = np.ones(len(pts), bool)
    rng = np.random.default_rng([int(seed), 4])
    removed = []
    for _ in range(max_planes):
        idx = np.flatnonzero(keep)
        found = fit_boundary_plane(pts[idx], origin, rng, dist, n_iter, removed=removed, **boundary)
        if found is None:
            break
        removed.append(_facing(found[0], found[1], np.asarray(origin, float)))
        keep[idx[found[2]]] = False
    return keep


def dbscan_labels(points, eps, min_samples):
    """Open3D 的 DBSCAN；-1 为噪声。"""
    import open3d as o3d

    if len(points) == 0:
        return np.zeros(0, int)
    pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(np.asarray(points, np.float64)))
    return np.asarray(pcd.cluster_dbscan(eps, min_samples), int)


def match_clusters(cluster_ids, object_id, gt_ids, iou_threshold=0.5):
    """簇与真值物体的匹配。

    cluster_ids：保留点（去平面后）的簇号，-1 为噪声；object_id：这些点的真值物体号（结构为负）；
    gt_ids：{物体号: 原始扫描里该物体的点数}，即参与评估的真值物体。
    IoU = 簇与物体的重叠点数 / (簇点数 + 物体点数 - 重叠)；IoU >= 阈值即“找到”。阈值 >= 0.5 时一对一。
    返回 {物体号: (簇号, IoU)}，只含找到的物体。
    """
    found = {}
    for c in np.unique(cluster_ids[cluster_ids >= 0]):
        m = cluster_ids == c
        ids, counts = np.unique(object_id[m], return_counts=True)
        for k, overlap in zip(ids.tolist(), counts.tolist()):
            if k not in gt_ids:
                continue
            iou = overlap / (m.sum() + gt_ids[k] - overlap)
            if iou >= iou_threshold and (k not in found or iou > found[k][1]):
                found[k] = (int(c), float(iou))
    return found
