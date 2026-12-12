"""几何拟合参照（非 ML）：对一组点拟合五种竖直轴几何体，按残差选形状。

用来回答“这个问题为什么需要 ML”：不学习，只靠几何模型能分对多少，尤其在点少的时候。

五种模型（扫描器水平安装，物体竖直放置，所以轴都是竖直的；z' = z − 最低点）：
  sphere    |p − c| = R
  cylinder  |xy − c| = R                     （水平欧氏距离不随高度变）
  cone      |xy − c| = a + b·z'               （随高度线性变小）
  cube      max(|u|, |v|) = s                 （u, v 为按朝向 θ 旋转后的水平坐标；方形截面不随高度变）
  pyramid   max(|u|, |v|) = a + b·z'
选择：BIC 式打分 n·ln(RMS²) + penalty·k·ln(n)，k 为参数个数；penalty 在验证房间上选。
所有拟合用 scipy 的 least_squares，初值由简单统计量给出；随机数只来自调用者传入的 rng（大簇下采样）。
"""
import numpy as np
from scipy.optimize import least_squares

SHAPES = ("sphere", "cube", "cylinder", "cone", "pyramid")    # 与配置里的类别顺序一致
N_PARAMS = {"sphere": 4, "cylinder": 3, "cone": 4, "cube": 4, "pyramid": 5}
MAX_POINTS = 400


def _circle_init(xy):
    x, y = xy[:, 0], xy[:, 1]
    a = np.c_[2 * x, 2 * y, np.ones(len(x))]
    sol, *_ = np.linalg.lstsq(a, x ** 2 + y ** 2, rcond=None)
    cx, cy, c = sol
    r = np.sqrt(max(c + cx ** 2 + cy ** 2, 1e-6))
    return cx, cy, r


def _rms(res):
    return float(np.sqrt(np.mean(res ** 2)))


def _fit(fun, x0):
    try:
        r = least_squares(fun, x0, method="lm" if len(x0) <= 5 else "trf", max_nfev=200)
        return r.x, _rms(r.fun)
    except Exception:   # 退化（点太少、共线）时视为拟合失败
        return np.asarray(x0, float), float("inf")


def fit_sphere(p):
    c0 = p.mean(0)
    r0 = np.linalg.norm(p - c0, axis=1).mean()
    return _fit(lambda q: np.linalg.norm(p - q[:3], axis=1) - q[3], [*c0, r0])


def fit_cylinder(p):
    cx, cy, r = _circle_init(p[:, :2])
    return _fit(lambda q: np.hypot(p[:, 0] - q[0], p[:, 1] - q[1]) - q[2], [cx, cy, r])


def fit_cone(p, zr):
    cx, cy, r = _circle_init(p[:, :2])
    return _fit(lambda q: np.hypot(p[:, 0] - q[0], p[:, 1] - q[1]) - (q[2] + q[3] * zr), [cx, cy, r, 0.0])


def _cheb(p, q):
    cx, cy, th = q[0], q[1], q[2]
    c, s = np.cos(th), np.sin(th)
    dx, dy = p[:, 0] - cx, p[:, 1] - cy
    return np.maximum(np.abs(c * dx + s * dy), np.abs(-s * dx + c * dy))


def _square_init(p):
    """在 0–90° 内搜索朝向，使旋转后各点到外接矩形最近边的距离最小。"""
    best = None
    xy = p[:, :2] - p[:, :2].mean(0)
    for th in np.deg2rad(np.arange(0, 90, 5)):
        c, s = np.cos(th), np.sin(th)
        u, v = c * xy[:, 0] + s * xy[:, 1], -s * xy[:, 0] + c * xy[:, 1]
        lo_u, hi_u, lo_v, hi_v = u.min(), u.max(), v.min(), v.max()
        d = np.minimum.reduce([np.abs(u - lo_u), np.abs(u - hi_u), np.abs(v - lo_v), np.abs(v - hi_v)])
        score = np.mean(d ** 2)
        if best is None or score < best[0]:
            half = max(hi_u - lo_u, hi_v - lo_v) / 2
            cu, cv = (lo_u + hi_u) / 2, (lo_v + hi_v) / 2
            center = p[:, :2].mean(0) + np.array([c * cu - s * cv, s * cu + c * cv])
            best = (score, [center[0], center[1], th, half])
    return best[1]


def fit_cube(p):
    x0 = _square_init(p)
    return _fit(lambda q: _cheb(p, q) - q[3], x0)


def fit_pyramid(p, zr):
    cx, cy, th, half = _square_init(p)
    return _fit(lambda q: _cheb(p, q) - (q[3] + q[4] * zr), [cx, cy, th, half, 0.0])


def fit_all(points, rng):
    """五种模型的均方根残差（米）。大簇随机下采样到 MAX_POINTS 个点。"""
    p = np.asarray(points, np.float64)
    if len(p) > MAX_POINTS:
        p = p[rng.choice(len(p), MAX_POINTS, replace=False)]
    zr = p[:, 2] - p[:, 2].min()
    return {
        "sphere": fit_sphere(p)[1], "cylinder": fit_cylinder(p)[1], "cone": fit_cone(p, zr)[1],
        "cube": fit_cube(p)[1], "pyramid": fit_pyramid(p, zr)[1], "n": len(p),
    }


def classify(rms, penalty, noise=0.005):
    """BIC 式打分：n·ln(RMS² + noise²) + penalty·k·ln(n)；返回 SHAPES 中的下标。

    noise 为残差下限（米），避免完美拟合时 ln 发散；扫描噪声 σ = 2 cm，下限取 5 mm。
    """
    n = rms["n"]
    scores = [n * np.log(rms[s] ** 2 + noise ** 2) + penalty * N_PARAMS[s] * np.log(n) if np.isfinite(rms[s])
              else np.inf for s in SHAPES]
    return int(np.argmin(scores))


def _room_geometric_rows(args):
    """多进程用：重新模拟一个房间，对各抽稀密度下点数 >= min_points 的物体做五种拟合。"""
    from src.dataset import simulate
    from src.scan import thin_mask
    seed, cfg, thinnings = args
    _, scan = simulate(int(seed), cfg)
    oid = scan["object_id"]
    out = {}
    for t in thinnings:
        keep = thin_mask(scan["ring"], scan["col"], *t) & (oid >= 0)
        rows = []
        for k in np.unique(oid[keep]):
            sel = keep & (oid == k)
            if sel.sum() >= cfg["features"]["min_points"]:
                rms = fit_all(scan["points"][sel], np.random.default_rng([int(seed), 5, int(k)]))
                rows.append((int(seed), int(k), [rms[s] for s in SHAPES], rms["n"]))
        out[tuple(t)] = rows
    return out
