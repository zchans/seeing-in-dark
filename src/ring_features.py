"""逐扫描线轮廓特征（阶段 5 实验；是否并入主特征由用户决定）。

同一条扫描线（ring）打在物体上的一串点，在水平面上的形状反映表面类型：
平面（立方体、四棱锥的面）是直线或带一个拐角的折线，曲面（圆柱、圆锥、球）是弧线。
各条线的宽度随高度的变化反映轮廓：上窄下宽（圆锥、四棱锥）、上下一致（圆柱、立方体）、中间最宽（球）。

全部特征对平移、整体缩放、绕竖直轴旋转不变，不含到扫描器的距离、点数、线数。
点数不足以定义的特征记为 NaN（梯度提升可直接处理缺失值）；fill_value 不为 None 时改填该值。
"""
import numpy as np

RING_FEATURES = ["ring_line_rms", "ring_circle_rms", "ring_curvature", "ring_corner_vs_arc",
                 "ring_width_slope", "ring_width_curvature", "ring_top_bottom_ratio"]
MIN_RING_POINTS = 4
STRAIGHT = 1e-3      # 直线残差 / 宽度 低于此值视为直线
NOISE_FLOOR = 0.01   # 比较残差时加的下限（相对宽度），避免两者都接近 0 时比值失真
EPS = 1e-9


def _line_rms(xy):
    """直线拟合（主成分）的均方根残差。"""
    c = xy - xy.mean(0)
    s = np.linalg.svd(c, compute_uv=False)
    return float(s[-1] / np.sqrt(len(xy))) if len(s) > 1 else 0.0


def _circle_fit(xy):
    """代数圆拟合（Kåsa）：返回 (半径, 均方根残差)；退化时半径为 inf。"""
    x, y = xy[:, 0], xy[:, 1]
    a = np.c_[2 * x, 2 * y, np.ones(len(x))]
    b = x ** 2 + y ** 2
    sol, *_ = np.linalg.lstsq(a, b, rcond=None)
    cx, cy, c = sol
    r2 = c + cx ** 2 + cy ** 2
    if not np.isfinite(r2) or r2 <= 0:
        return np.inf, _line_rms(xy)
    r = np.sqrt(r2)
    resid = np.hypot(x - cx, y - cy) - r
    return float(r), float(np.sqrt(np.mean(resid ** 2)))


def _ordered(xy):
    """沿主方向排序（扫描线在物体上近似一条有序的曲线）。"""
    c = xy - xy.mean(0)
    axis = np.linalg.svd(c, full_matrices=False)[2][0]
    return xy[np.argsort(c @ axis)]


def _polyline_rms(xy):
    """在离弦最远的点处折成两段直线，两段的合并均方根残差。"""
    q = _ordered(xy)
    if len(q) < 2 * MIN_RING_POINTS:
        return np.nan
    chord = q[-1] - q[0]
    n = np.array([-chord[1], chord[0]]) / (np.linalg.norm(chord) + EPS)
    k = int(np.argmax(np.abs((q - q[0]) @ n)))
    k = min(max(k, MIN_RING_POINTS), len(q) - MIN_RING_POINTS)
    return float(np.sqrt((_line_rms(q[:k + 1]) ** 2 * (k + 1) + _line_rms(q[k:]) ** 2 * (len(q) - k)) / (len(q) + 1)))


def _width(xy):
    """水平宽度：沿主方向的跨度。"""
    c = xy - xy.mean(0)
    axis = np.linalg.svd(c, full_matrices=False)[2][0]
    p = c @ axis
    return float(p.max() - p.min())


def extract_ring_features(points, rings, fill_value=None):
    """points: (n, 3)；rings: (n,) 线号。返回 (7,) float32。"""
    p = np.asarray(points, np.float64)
    rings = np.asarray(rings)
    out = np.full(len(RING_FEATURES), np.nan)
    per_ring = []
    for r in np.unique(rings):
        q = p[rings == r]
        if len(q) >= MIN_RING_POINTS:
            per_ring.append(q)
    if per_ring:
        lin, circ, curv, corner = [], [], [], []
        for q in per_ring:
            xy = q[:, :2]
            w = _width(xy) + EPS
            lrms = _line_rms(xy)
            radius, crms = _circle_fit(xy)
            if lrms < STRAIGHT * w or not np.isfinite(radius) or crms >= lrms:
                # 近乎直线：圆拟合退化，视为半径无穷大
                radius, crms = np.inf, lrms
            lin.append(lrms / w)
            circ.append(crms / w)
            curv.append(min(w / radius, 2.0) if np.isfinite(radius) else 0.0)
            # 折线与圆哪个更贴合：> 0 像拐角（立方体、四棱锥的棱），< 0 像弧（曲面），约 0 像平面
            prms = _polyline_rms(xy)
            floor = NOISE_FLOOR * w
            corner.append(np.log10((crms + floor) / (prms + floor)) if np.isfinite(prms) else np.nan)
        out[0], out[1], out[2] = np.median(lin), np.median(circ), np.median(curv)
        corner = [c for c in corner if np.isfinite(c)]
        if corner:
            out[3] = np.median(corner)
    if len(per_ring) >= 2:
        z = np.array([q[:, 2].mean() for q in per_ring])
        w = np.array([_width(q[:, :2]) for q in per_ring])
        zr = (z - z.min()) / (np.ptp(z) + EPS)
        wr = w / (w.max() + EPS)
        out[4] = np.polyfit(zr, wr, 1)[0]
        lo, hi = wr[np.argmin(z)], wr[np.argmax(z)]
        out[6] = hi / (lo + EPS)
        if len(per_ring) >= 3:
            out[5] = np.polyfit(zr, wr, 2)[0]
    if fill_value is not None:
        out = np.where(np.isfinite(out), out, fill_value)
    return out.astype(np.float32)


# ---- 与 dataset.cached_tables 对齐的特征表 -------------------------------------------

def _room_ring_rows(args):
    """多进程用：重新模拟一个房间（与特征表相同的随机流），按各抽稀密度给出点数 >= min_points 的物体的轮廓特征。"""
    from src.dataset import simulate
    from src.scan import thin_mask
    seed, cfg, thinnings = args
    _, scan = simulate(int(seed), cfg)
    oid, ring = scan["object_id"], scan["ring"]
    out = {}
    for t in thinnings:
        keep = thin_mask(scan["ring"], scan["col"], *t) & (oid >= 0)
        rows = []
        for k in np.unique(oid[keep]):
            sel = keep & (oid == k)
            if sel.sum() >= cfg["features"]["min_points"]:
                rows.append((int(seed), int(k), extract_ring_features(scan["points"][sel], ring[sel])))
        out[tuple(t)] = rows
    return out


def cached_ring_tables(name, seeds, cfg, thinnings, cache_dir, workers=4):
    """{(line_step, col_step): {"room_id", "object_id", "x_ring"}}，按 (room_id, object_id) 排序，与 cached_tables 的行一致。"""
    import hashlib
    import json
    from pathlib import Path
    from src.dataset import DATA_KEYS, _map, data_digest
    from src.config import repo_root
    thinnings = [(int(a), int(b)) for a, b in thinnings]
    digest = hashlib.sha1((repo_root() / "src" / "ring_features.py").read_bytes()).hexdigest()[:12]
    key = hashlib.sha1(json.dumps([list(map(int, seeds)), {k: cfg[k] for k in DATA_KEYS}, thinnings,
                                   data_digest(), digest], sort_keys=True).encode()).hexdigest()[:12]
    path = Path(cache_dir) / f"ring_{name}_{key}.npz"
    if path.exists():
        with np.load(path) as d:
            return {t: {"room_id": d[f"L{t[0]}C{t[1]}_room"], "object_id": d[f"L{t[0]}C{t[1]}_obj"],
                        "x_ring": d[f"L{t[0]}C{t[1]}_x"]} for t in thinnings}
    results = _map(_room_ring_rows, [(s, cfg, thinnings) for s in seeds], workers)
    out = {}
    for t in thinnings:
        rows = sorted((r for res in results for r in res[t]), key=lambda r: (r[0], r[1]))
        out[t] = {"room_id": np.array([r[0] for r in rows], np.int64), "object_id": np.array([r[1] for r in rows]),
                  "x_ring": np.stack([r[2] for r in rows]) if rows else np.zeros((0, len(RING_FEATURES)), np.float32)}
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **{f"L{t[0]}C{t[1]}_{k}": v for t, d in out.items()
                                 for k, v in (("room", d["room_id"]), ("obj", d["object_id"]), ("x", d["x_ring"]))})
    return out


def align_ring(table, ring):
    """把轮廓特征按 (room_id, object_id) 对齐到特征表的行；行集合必须完全一致。"""
    pos = {(int(r), int(o)): i for i, (r, o) in enumerate(zip(ring["room_id"], ring["object_id"]))}
    keys = list(zip(table["room_id"].tolist(), table["object_id"].tolist()))
    if len(keys) != len(pos) or any(k not in pos for k in keys):
        raise ValueError("ring features and feature table cover different objects")
    return ring["x_ring"][[pos[k] for k in keys]]


def ring_rows_from_record(rec, thinnings, min_points):
    """从冻结文件（或同格式的记录）计算各密度下的轮廓特征：{密度: [(room_id, object_id, 特征)]}。"""
    from src.scan import thin_mask
    out = {}
    for t in thinnings:
        keep = thin_mask(rec["ring"], rec["col"], *t)
        rows = []
        for k in np.unique(rec["object_id"][keep]):
            sel = keep & (rec["object_id"] == k)
            if sel.sum() >= min_points:
                rows.append((int(rec["room_id"]), int(k), extract_ring_features(rec["points"][sel], rec["ring"][sel])))
        out[tuple(t)] = rows
    return out


def rows_to_ring_table(rows):
    rows = sorted(rows, key=lambda r: (r[0], r[1]))
    return {"room_id": np.array([r[0] for r in rows], np.int64), "object_id": np.array([r[1] for r in rows]),
            "x_ring": np.stack([r[2] for r in rows]) if rows else np.zeros((0, len(RING_FEATURES)), np.float32)}
