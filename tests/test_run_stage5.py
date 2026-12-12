"""阶段 5 脚本的端到端冒烟测试：小规模房间与网格，检查四组实验的接线与计数。"""
import importlib.util
import json

import numpy as np
import pytest
from threadpoolctl import threadpool_limits

from src.config import load_config, repo_root

DENSITIES = ("full", "1/2 lines", "1/4 lines", "1/2 columns", "1/4 columns")


@pytest.fixture(scope="module")
def stage5(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("stage5")
    cfg = load_config(repo_root() / "configs" / "main.json")
    for split, n in (("train", 12), ("val", 6), ("dev", 6)):
        cfg["data"][split]["n"] = n
    cfg["eval"]["n_boot"] = 30
    (tmp / "tiny.json").write_text(json.dumps(cfg), encoding="utf-8")
    params = {"knn": {"k": 3, "weights": "uniform"},
              "random_forest": {"n_estimators": 20, "max_depth": None, "min_samples_leaf": 1},
              "gradient_boosting": {"learning_rate": 0.1, "max_iter": 20, "max_leaf_nodes": 15},
              "mlp": {"hidden": [16], "alpha": 0.001}}
    (tmp / "stage2.json").write_text(json.dumps({"tuning": {"best": {k: {"params": v} for k, v in params.items()}}}))
    s5 = json.loads((repo_root() / "configs" / "stage5.json").read_text(encoding="utf-8"))
    s5.update(base_config=str(tmp / "tiny.json"), stage2_metrics=str(tmp / "stage2.json"))
    s5["grouping"].update(tune_rooms=2, challenge_rooms=5)
    s5["grouping"]["families"] = {
        "B 3D DBSCAN, retuned": {"method": "dbscan", "eps": [0.3, 0.5], "min_samples": [5], "z_scale": [1.0]},
        "E DBSCAN, floor plane only": {"method": "dbscan", "eps": [0.15], "min_samples": [5], "z_scale": [0.0]},
        "F HDBSCAN": {"method": "hdbscan", "min_cluster_size": [20]}}
    s5["geometric"].update(tune_rooms=2, penalties=[0.5, 2.0])
    (tmp / "s5.json").write_text(json.dumps(s5), encoding="utf-8")
    spec = importlib.util.spec_from_file_location("run_stage5_smoke", repo_root() / "scripts" / "run_stage5.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    out, cache = tmp / "out", tmp / "cache"
    with threadpool_limits(limits=1):
        metrics = module.main(["--config", str(tmp / "s5.json"), "--workers", "1", "--out", str(out),
                               "--cache", str(cache)])
    return metrics, out


def test_outputs_exist(stage5):
    _, out = stage5
    for name in ("ring_features.png", "ring_features_by_points.png", "calibration_reliability.png",
                 "grouping_methods.png", "grouping_methods_diff.png", "geometric_vs_ml.png", "metrics.json"):
        assert (out / name).is_file() and (out / name).stat().st_size > 0, name


def test_ring_and_calibration(stage5):
    res = stage5[0]["results"]
    assert len(res["ring"]["comparisons"]["pooled"]) == 4
    assert set(res["calibration"]["methods"]) == {"uncalibrated", "temperature", "sigmoid", "isotonic",
                                                  "temperature by point count"}
    for m in res["calibration"]["methods"].values():
        assert 0 <= m["ece"] <= 1 and sum(r["n"] for r in m["reliability"]) > 0


def test_grouping_and_geometric(stage5):
    res = stage5[0]["results"]
    dev = res["dbscan"]["dev"]
    assert "A baseline (stage 3)" in dev and "B 3D DBSCAN, retuned, tuned per density" in dev
    assert "G best method per density" in dev
    system = res["dbscan"]["system"]
    assert set(system["by_density"]) == set(DENSITIES)
    for r in system["by_density"].values():
        assert 0 <= r["pipeline_acc"] <= r["found_rate"] + 1e-12
    for name, by_d in dev.items():
        assert set(by_d) == set(DENSITIES)
        for r in by_d.values():
            assert 0 <= r["found_rate"] <= 1 and 0 <= r["pipeline_acc"] <= r["found_rate"] + 1e-12
    geo = res["geometric"]
    assert geo["penalty"] in (0.5, 2.0)
    assert 0 <= geo["accuracy"]["pooled"]["acc"] <= 1
    assert np.array(geo["confusion_full"]).sum() == stage5[0]["results"]["geometric"]["accuracy"]["full"]["n"]


def test_ring_extra(stage5):
    res = stage5[0]["results"]["ring_extra"]
    assert np.array(res["confusion_full"]["base"]).sum() == np.array(res["confusion_full"]["ring"]).sum()
    assert {"base", "ring", "ring_minus_base"} <= set(res["vlp16"])
    if "skipped" not in res["challenge"]:
        assert set(res["challenge"]["full"]) >= {"occlusion", "crowded", "far", "small", "out_of_range"}
