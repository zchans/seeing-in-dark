"""每团点 -> 固定长度特征向量（48 维）。

所有特征都在平移到质心之后计算，且对整体缩放和绕竖直轴旋转不变：
不含绝对位置、房间 ID，也不含绝对尺寸（尺寸作弊检查另用 size_features）。
"""
import numpy as np
import open3d as o3d

N_HEIGHT_BINS = 8
N_RADIAL_BINS = 8
N_SLICES = 4
N_D2_BINS = 10
N_NORMAL_BINS = 5
EPS = 1e-9

FEATURE_GROUPS = {
    "bbox": ["bbox_mid_over_max", "bbox_min_over_max", "bbox_height_over_width"],
    "pca": ["pca_linearity", "pca_planarity", "pca_sphericity", "pca_anisotropy",
            "pca_eigenentropy", "pca_change_of_curvature"],
    "height_hist": [f"height_hist_{i}" for i in range(N_HEIGHT_BINS)],
    "radial_hist": [f"radial_hist_{i}" for i in range(N_RADIAL_BINS)],
    "slices": [f"slice{i}_{kind}" for i in range(N_SLICES) for kind in ("frac", "spread")],
    "d2": [f"d2_hist_{i}" for i in range(N_D2_BINS)],
    "normals": [f"normal_nz_hist_{i}" for i in range(N_NORMAL_BINS)],
}


def feature_names():
    return [name for names in FEATURE_GROUPS.values() for name in names]


def feature_groups():
    """特征组名 -> 列下标列表，供消融实验使用。"""
    groups, start = {}, 0
    for group, names in FEATURE_GROUPS.items():
        groups[group] = list(range(start, start + len(names)))
        start += len(names)
    return groups


def _hist(values, bins, upper=1.0):
    counts, _ = np.histogram(np.clip(values, 0.0, upper), bins=bins, range=(0.0, upper))
    return counts / max(len(values), 1)


def _align_horizontal(p):
    """绕 z 轴旋转，使水平主方向对齐 x 轴（消除朝向）。"""
    cov = np.cov(p[:, :2].T) if len(p) > 1 else np.eye(2)
    _, vecs = np.linalg.eigh(cov)
    major = vecs[:, -1]
    angle = np.arctan2(major[1], major[0])
    c, s = np.cos(-angle), np.sin(-angle)
    q = p.copy()
    q[:, 0], q[:, 1] = c * p[:, 0] - s * p[:, 1], s * p[:, 0] + c * p[:, 1]
    return q


def _bbox_features(p):
    ext = p.max(0) - p.min(0)
    e = np.sort(ext)[::-1]
    return [e[1] / (e[0] + EPS), e[2] / (e[0] + EPS), ext[2] / (max(ext[0], ext[1]) + EPS)]


def _pca_features(p):
    lam = np.sort(np.linalg.eigvalsh(np.cov(p.T)))[::-1].clip(min=0.0)
    l1, l2, l3 = lam + EPS
    e = lam / (lam.sum() + EPS)
    entropy = -np.sum(e * np.log(e + EPS))
    return [(l1 - l2) / l1, (l2 - l3) / l1, l3 / l1, (l1 - l3) / l1, entropy, l3 / (l1 + l2 + l3)]


def _height_and_radial(p):
    z = p[:, 2]
    zr = (z - z.min()) / (np.ptp(z) + EPS)
    r = np.linalg.norm(p[:, :2], axis=1)
    rr = r / (r.max() + EPS)
    return zr, rr, r.max() + EPS


def _slice_features(p, zr, rmax):
    out = []
    idx = np.minimum((zr * N_SLICES).astype(int), N_SLICES - 1)
    for i in range(N_SLICES):
        q = p[idx == i]
        if len(q) == 0:
            out += [0.0, 0.0]
            continue
        spread = np.sqrt(np.mean(np.sum((q[:, :2] - q[:, :2].mean(0)) ** 2, axis=1)))
        out += [len(q) / len(p), spread / rmax]
    return out


def _d2_features(p, rng, n_pairs):
    i = rng.integers(0, len(p), n_pairs)
    j = rng.integers(0, len(p), n_pairs)
    d = np.linalg.norm(p[i] - p[j], axis=1)
    return _hist(d / (d.max() + EPS), N_D2_BINS)


def _normal_features(p, knn):
    pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(p.astype(np.float64)))
    pcd.estimate_normals(o3d.geometry.KDTreeSearchParamKNN(min(knn, len(p))))
    return _hist(np.abs(np.asarray(pcd.normals)[:, 2]), N_NORMAL_BINS)


def extract_features(points, rng, n_pairs=2000, normal_knn=10):
    """points: (n, 3)，n >= 3。返回 (48,) float32。"""
    p = np.asarray(points, np.float64)
    p = _align_horizontal(p - p.mean(0))
    zr, rr, rmax = _height_and_radial(p)
    feats = np.concatenate([
        _bbox_features(p),
        _pca_features(p),
        _hist(zr, N_HEIGHT_BINS),
        _hist(rr, N_RADIAL_BINS),
        _slice_features(p, zr, rmax),
        _d2_features(p, rng, n_pairs),
        _normal_features(p, normal_knn),
    ])
    return feats.astype(np.float32)


def size_features(points):
    """只含整体尺寸的特征，仅用于“尺寸作弊”检查：可见点的最大范围（一个数）。

    不同时给出水平与竖直范围：两者之比是高宽比，属于形状信息，会让检查失真。
    """
    p = _align_horizontal(np.asarray(points, np.float64) - np.mean(points, 0))
    return np.array([(p.max(0) - p.min(0)).max()], np.float32)
