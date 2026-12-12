"""几何拟合参照：在无噪声、点多的已知形状上应能选对。"""
import numpy as np
import pytest

from src.geometric import SHAPES, classify, fit_all
from src.scene import make_shape_mesh


@pytest.mark.parametrize("shape", SHAPES)
def test_fits_pick_the_right_shape_on_clean_samples(shape):
    rng = np.random.default_rng(0)
    width, height = (0.6, 0.6) if shape in ("sphere", "cube") else (0.6, 0.8)
    mesh = make_shape_mesh(shape, width, height, yaw=0.4, center=(2.0, 3.0))
    pts = mesh.sample(3000)
    # 只保留侧面（去掉底面；顶面对立方体、圆柱保留无妨，这里一并去掉以模拟侧视扫描）
    pts = np.asarray(pts)
    keep = (pts[:, 2] > 0.02) & (pts[:, 2] < mesh.bounds[1][2] - 0.02)
    rms = fit_all(pts[keep][:600], rng)
    assert SHAPES[classify(rms, penalty=1.0)] == shape


def test_noisy_few_points_returns_valid_label():
    rng = np.random.default_rng(1)
    pts = rng.normal(0, 0.1, (12, 3))
    rms = fit_all(pts, rng)
    assert 0 <= classify(rms, 1.0) < 5
