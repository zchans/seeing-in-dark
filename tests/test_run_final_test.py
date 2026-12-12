"""最终测试脚本的冒烟测试：把“测试集”临时指向 val 区间里没用过的种子，绝不触碰真正的测试种子。"""
import importlib.util
import json

import pytest
from threadpoolctl import threadpool_limits

from src.config import load_config, repo_root


def _module():
    spec = importlib.util.spec_from_file_location("run_final_smoke", repo_root() / "scripts" / "run_final_test.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("final")
    cfg = load_config(repo_root() / "configs" / "main.json")
    for split, n in (("train", 10), ("val", 4), ("dev", 4)):
        cfg["data"][split]["n"] = n
    cfg["data"]["test"] = {"range": "val", "offset": 5000, "n": 4}   # 替身：不是真正的测试种子
    cfg["eval"]["n_boot"] = 20
    (tmp / "tiny.json").write_text(json.dumps(cfg))
    params = {"knn": {"k": 3, "weights": "uniform"},
              "random_forest": {"n_estimators": 10, "max_depth": None, "min_samples_leaf": 1},
              "gradient_boosting": {"learning_rate": 0.1, "max_iter": 10, "max_leaf_nodes": 15},
              "mlp": {"hidden": [8], "alpha": 0.001}}
    (tmp / "s2.json").write_text(json.dumps({"tuning": {"best": {k: {"params": v} for k, v in params.items()}}}))
    fcfg = json.loads((repo_root() / "configs" / "final.json").read_text())
    fcfg.update(base_config=str(tmp / "tiny.json"), stage2_metrics=str(tmp / "s2.json"))
    (tmp / "final.json").write_text(json.dumps(fcfg))
    argv = ["--config", str(tmp / "final.json"), "--workers", "1", "--out", str(tmp / "out"),
            "--cache", str(tmp / "cache"), "--frozen", str(tmp / "frozen")]
    return tmp, argv


def test_refuses_without_final_flag(setup):
    _, argv = setup
    with pytest.raises(SystemExit):
        _module().main(argv)


def test_runs_once_then_refuses(setup):
    tmp, argv = setup
    m = _module()
    with threadpool_limits(limits=1):
        metrics = m.main(argv + ["--final"])
    assert metrics["test_seed_span"][0] == 100000 + 5000 and not metrics["dry_run_on_dev"]
    assert set(metrics["models"]["test"]) == set(json.loads((tmp / "final.json").read_text())["models"])
    assert len(metrics["comparisons"]["pooled"]) == 8
    for tag in ("A", "G"):
        assert set(metrics["system"][tag]) == {"full", "1/2 lines", "1/4 lines", "1/2 columns", "1/4 columns"}
    assert "G_minus_A" in metrics["system"]["G"]["full"]
    for name in ("confusion_test_full.png", "acc_vs_points_test.png", "comparisons_test.png"):
        assert (tmp / "out" / name).is_file()
    with pytest.raises(SystemExit):
        m.main(argv + ["--final"])


def test_dry_run_uses_dev_rooms(setup):
    tmp, argv = setup
    argv = [a if a != str(tmp / "out") else str(tmp / "dry") for a in argv]
    argv = [a if a != str(tmp / "frozen") else str(tmp / "frozen_dry") for a in argv]
    with threadpool_limits(limits=1):
        metrics = _module().main(argv + ["--dry-run-on-dev"])
    assert metrics["dry_run_on_dev"] and metrics["test_seed_span"][0] == 100500
