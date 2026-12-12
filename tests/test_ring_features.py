"""逐扫描线轮廓特征：在已知形状上的方向性，以及平移、缩放、绕竖直轴旋转不变性。"""
import numpy as np
import pytest

from src.ring_features import RING_FEATURES, extract_ring_features


def _rings_on(radius_of_z, heights, kind, n=40, arc=np.pi / 2, rng=None):
    """在若干高度上各取一段水平扫描线：kind = 'circle'（曲面）或 'square'（平面，看见一个角）。"""
    pts, rings = [], []
    for i, z in enumerate(heights):
        r = radius_of_z(z)
        if kind == "circle":
            t = np.linspace(-arc / 2, arc / 2, n)
            xy = np.c_[r * np.cos(t), r * np.sin(t)]
        else:   # 正方形的两条相邻边（从一个角看过去）
            s = np.linspace(0, r, n // 2)
            xy = np.r_[np.c_[s, np.zeros_like(s)], np.c_[np.zeros_like(s), s]]
        pts.append(np.c_[xy, np.full(len(xy), z)])
        rings.append(np.full(len(xy), i))
    p = np.vstack(pts)
    if rng is not None:
        p = p + rng.normal(0, 0.002, p.shape)
    return p, np.concatenate(rings)


def test_feature_count_and_single_ring_nan():
    p, r = _rings_on(lambda z: 0.4, [0.2], "circle")
    f = extract_ring_features(p, r)
    assert f.shape == (len(RING_FEATURES),)
    assert np.isnan(f[4]) and np.isnan(f[5]) and np.isnan(f[6])     # 一条线时没有剖面
    assert np.isfinite(f[:3]).all()
    assert np.isfinite(extract_ring_features(p, r, fill_value=0.0)).all()


def test_curved_vs_flat_and_taper():
    z = [0.1, 0.3, 0.5, 0.7]
    cyl = extract_ring_features(*_rings_on(lambda h: 0.4, z, "circle"))
    cone = extract_ring_features(*_rings_on(lambda h: 0.5 * (1 - h), z, "circle"))
    cube = extract_ring_features(*_rings_on(lambda h: 0.6, z, "square"))
    i = {n: k for k, n in enumerate(RING_FEATURES)}
    flat_p = np.vstack([np.c_[np.linspace(0, 1, 40), np.zeros(40), np.full(40, h)] for h in z])
    flat = extract_ring_features(flat_p, np.repeat(np.arange(4), 40))
    assert cyl[i["ring_curvature"]] > 0.3 and flat[i["ring_curvature"]] == 0.0
    assert cube[i["ring_corner_vs_arc"]] > 0.3 > abs(flat[i["ring_corner_vs_arc"]])
    assert cyl[i["ring_corner_vs_arc"]] < -0.3
    assert cone[i["ring_width_slope"]] < -0.3 < cyl[i["ring_width_slope"]]
    assert cone[i["ring_top_bottom_ratio"]] < 0.6 < cyl[i["ring_top_bottom_ratio"]]


def test_invariant_to_translation_scale_and_yaw():
    rng = np.random.default_rng(0)
    p, r = _rings_on(lambda h: 0.5 * (1 - h), [0.1, 0.3, 0.5], "circle")
    base = extract_ring_features(p, r)
    a = 0.7
    rot = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    moved = (p @ rot.T) * 2.5 + np.array([3.0, -1.0, 0.4])
    assert extract_ring_features(moved, r) == pytest.approx(base, rel=1e-3, abs=1e-4)
