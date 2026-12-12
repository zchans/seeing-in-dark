"""分类模型：KNN（基线）、随机森林（经典强基线）、梯度提升（主方法，2026-11-23 起）、小型 MLP，全部使用同一套特征。

所有模型都不做“按行随机划分”的内部早停：早停用的留出集会把同一房间的物体拆到两边，
训练轮数一律作为超参在验证集（按房间划分）上选择。
"""
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def make_random_forest(seed, n_estimators=300, **params):
    return RandomForestClassifier(n_estimators=n_estimators, random_state=seed, n_jobs=-1, **params)


def make_knn(k=5, weights="uniform"):
    """特征先标准化：KNN 按欧氏距离比较，各特征量纲不同会让大尺度特征主导。"""
    return make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=k, weights=weights, n_jobs=-1))


def make_gradient_boosting(seed, learning_rate=0.1, max_iter=200, max_leaf_nodes=31):
    """直方图梯度提升树。树模型不需要标准化。"""
    return HistGradientBoostingClassifier(learning_rate=learning_rate, max_iter=max_iter,
                                          max_leaf_nodes=max_leaf_nodes, early_stopping=False,
                                          random_state=seed)


def make_mlp(seed, hidden=(64,), alpha=1e-4, max_iter=300):
    """小型多层感知机；特征先标准化。"""
    return make_pipeline(StandardScaler(),
                         MLPClassifier(hidden_layer_sizes=tuple(hidden), alpha=alpha, max_iter=max_iter,
                                       early_stopping=False, random_state=seed))


def make_model(name, seed, params):
    """按名称和超参字典构造模型；name 取 knn / random_forest / gradient_boosting / mlp。"""
    if name == "knn":
        return make_knn(**params)
    if name == "random_forest":
        return make_random_forest(seed, **params)
    if name == "gradient_boosting":
        return make_gradient_boosting(seed, **params)
    if name == "mlp":
        return make_mlp(seed, **params)
    raise ValueError(f"unknown model {name!r}")
