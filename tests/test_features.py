import numpy as np
import pytest
import trimesh

from src.features import extract_features, feature_groups, feature_names, size_features
from src.scene import make_shape_mesh


@pytest.fixture
def cone_points():
    mesh = make_shape_mesh("cone", 0.6, 0.9, yaw=0.0, center=(1.0, 2.0))
    return trimesh.sample.sample_surface(mesh, 300, seed=0)[0]


def _feat(p, seed=0):
    return extract_features(p, np.random.default_rng(seed))


def _rot_z(p, a):
    c, s = np.cos(a), np.sin(a)
    return p @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]).T


def test_dimensions_and_names(cone_points):
    f = _feat(cone_points)
    groups = feature_groups()
    assert f.shape == (len(feature_names()),)
    assert sorted(i for idx in groups.values() for i in idx) == list(range(len(f)))
    assert np.isfinite(f).all()


def test_translation_invariant(cone_points):
    """平移不变，说明绝对位置没有进入特征。"""
    assert np.allclose(_feat(cone_points), _feat(cone_points + [100.0, -50.0, 3.0]), atol=1e-5)


def test_rotation_about_vertical_axis_invariant(cone_points):
    assert np.allclose(_feat(cone_points), _feat(_rot_z(cone_points, 1.1)), atol=1e-4)


def test_scale_invariant(cone_points):
    """整体缩放不变，说明绝对尺寸不会进入主特征。"""
    assert np.allclose(_feat(cone_points), _feat(cone_points * 2.5), atol=1e-5)


def test_deterministic_given_seed(cone_points):
    assert np.array_equal(_feat(cone_points, 3), _feat(cone_points, 3))


def test_small_cluster(cone_points):
    f = _feat(cone_points[:10])
    assert np.isfinite(f).all()


def test_size_features_is_single_overall_extent():
    p = np.array([[0, 0, 0], [2, 0, 0], [0, 0.5, 0], [0, 0, 1.5]], float)
    f = size_features(p)
    assert f.shape == (1,)
    assert 2.0 - 1e-9 <= f[0] <= np.sqrt(2.0 ** 2 + 0.5 ** 2) + 1e-9
