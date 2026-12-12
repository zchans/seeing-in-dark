import numpy as np
import pytest

from src.models import (make_gradient_boosting, make_knn, make_mlp, make_model,
                        make_random_forest)


def test_knn_fits_separable_data():
    x, y = _toy(0)
    xt, yt = _toy(1)
    assert (make_knn(5).fit(x, y).predict(xt) == yt).mean() > 0.95


def test_knn_standardizes_features():
    """一个尺度极大的噪声特征不应主导 KNN 的距离。"""
    x, y = _toy(0)
    xt, yt = _toy(1)
    rng = np.random.default_rng(2)
    noisy = np.hstack([x, rng.normal(0, 1e4, (len(x), 1))])
    noisy_t = np.hstack([xt, rng.normal(0, 1e4, (len(xt), 1))])
    assert (make_knn(5).fit(noisy, y).predict(noisy_t) == yt).mean() > 0.9


def _toy(seed):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 3, 300)
    x = rng.normal(size=(300, 4)) + y[:, None] * 3.0
    return x, y


def test_random_forest_fits_separable_data():
    x, y = _toy(0)
    xt, yt = _toy(1)
    assert (make_random_forest(0, 50).fit(x, y).predict(xt) == yt).mean() > 0.95


def test_random_forest_reproducible():
    x, y = _toy(0)
    a = make_random_forest(5, 50).fit(x, y).predict_proba(x)
    b = make_random_forest(5, 50).fit(x, y).predict_proba(x)
    assert np.array_equal(a, b)


@pytest.mark.parametrize('factory', [make_gradient_boosting, make_mlp])
def test_new_models_fit_and_are_reproducible(factory):
    x, y = _toy(0)
    xt, yt = _toy(1)
    params = {"max_iter": 1000} if factory is make_mlp else {}
    a = factory(42, **params).fit(x, y)
    b = factory(42, **params).fit(x, y)
    assert (a.predict(xt) == yt).mean() > 0.95
    assert np.array_equal(a.predict_proba(xt), b.predict_proba(xt))


@pytest.mark.parametrize('name,params', [
    ('knn', {'k': 3, 'weights': 'distance'}),
    ('random_forest', {'n_estimators': 20, 'max_depth': 5}),
    ('gradient_boosting', {'max_iter': 30, 'max_leaf_nodes': 15}),
    ('mlp', {'hidden': [16, 8], 'alpha': 0.01, 'max_iter': 500}),
])
def test_make_model_from_params(name, params):
    x, y = _toy(0)
    model = make_model(name, 42, params)
    model.fit(x, y)
    assert model.predict(x).shape == y.shape
    if name == 'mlp':
        assert model[-1].hidden_layer_sizes == (16, 8)


def test_make_model_rejects_unknown_name():
    with pytest.raises(ValueError, match='unknown model'):
        make_model('unknown', 0, {})
