"""阶段 3 脚本的端到端冒烟测试：小规模房间与模型，检查各实验的接线、计数守恒和统计量的基本性质。"""
import importlib.util
import json

import numpy as np
import pytest
from threadpoolctl import threadpool_limits

from src.config import load_config, repo_root
from src.features import feature_groups

MODELS = ("knn", "random_forest", "gradient_boosting", "mlp")
DENSITIES = ("full", "1/2 lines", "1/4 lines", "1/2 columns", "1/4 columns")
SETS = DENSITIES + ("pooled",)


@pytest.fixture(scope="module")
def stage3(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("stage3")
    cfg = load_config(repo_root() / "configs" / "main.json")
    for split, n in (("train", 20), ("val", 6), ("dev", 10)):
        cfg["data"][split]["n"] = n
    cfg["eval"]["n_boot"] = 50
    (tmp / "tiny.json").write_text(json.dumps(cfg), encoding="utf-8")
    params = {"knn": {"k": 3, "weights": "uniform"},
              "random_forest": {"n_estimators": 20, "max_depth": None, "min_samples_leaf": 1},
              "gradient_boosting": {"learning_rate": 0.1, "max_iter": 20, "max_leaf_nodes": 15},
              "mlp": {"hidden": [16], "alpha": 0.001}}
    (tmp / "stage2.json").write_text(json.dumps(
        {"code_version": "test", "tuning": {"best": {k: {"params": v} for k, v in params.items()}}}), encoding="utf-8")
    s3 = json.loads((repo_root() / "configs" / "stage3.json").read_text(encoding="utf-8"))
    s3.update(base_config=str(tmp / "tiny.json"), stage2_metrics=str(tmp / "stage2.json"),
              train_room_sizes=[8, 13, 26])
    s3["challenge"]["rooms_per_category"] = 2
    s3["dbscan"].update(tune_rooms=3, plane_dist=[0.05], eps=[0.1, 0.2], min_samples=[10])
    (tmp / "s3.json").write_text(json.dumps(s3), encoding="utf-8")
    spec = importlib.util.spec_from_file_location("run_experiments_smoke",
                                                  repo_root() / "scripts" / "run_experiments.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    out, cache = tmp / "out", tmp / "cache"
    with threadpool_limits(limits=1):
        metrics = module.main(["--config", str(tmp / "s3.json"), "--workers", "1", "--out", str(out),
                               "--cache", str(cache), "--challenge-dir", str(tmp / "challenge")])
    return metrics, out, cache


def test_figures_exist(stage3):
    _, out, _ = stage3
    names = ["design_decisions.png", "model_comparison.png", "learning_curve.png", "learning_curve_points_10_20.png",
             "learning_curve_points_20_50.png", "acc_vs_occlusion.png", "acc_vs_points_by_occlusion.png",
             "ablation_random_forest.png", "ablation_gradient_boosting.png", "challenge.png", "metrics.json"]
    for name in names:
        assert (out / name).is_file() and (out / name).stat().st_size > 0, name


def test_eval_sets_and_no_final_test(stage3):
    metrics, _, cache = stage3
    sizes = metrics["eval_sets"]
    assert set(sizes) == set(SETS)
    assert sizes["pooled"] == sum(sizes[d] for d in DENSITIES)
    assert metrics["rooms"] == {"train": 20, "val": 6, "dev": 10}
    for path in cache.rglob("*.npz"):
        assert "test" not in path.name, path


def test_model_family_holm(stage3):
    res = stage3[0]["results"]["models"]
    for s in SETS:
        rows = res[s]
        assert len(rows) == 6
        for r in rows:
            assert r["p_holm"] >= r["bootstrap"]["p"] - 1e-12
            assert r["bootstrap"]["ci_lo"] <= r["bootstrap"]["diff"] + 1e-12 <= r["bootstrap"]["ci_hi"] + 2e-12
            assert (r["mcnemar"] is None) == (s == "pooled")
            assert r["bootstrap"]["diff"] == pytest.approx(r["acc_a"] - r["acc_b"])


def test_augmentation_and_noise_shapes(stage3):
    res = stage3[0]["results"]
    assert all(len(res["augmentation"][s]) == 4 for s in SETS)
    assert set(res["noise"]) == {"full"} and len(res["noise"]["full"]) == 4
    assert set(res["noise_accuracy"]) == {f"{t}/{m}" for t in ("noisy", "clean") for m in MODELS}


def test_ablation_variants(stage3):
    res = stage3[0]["results"]
    n_variants = len(feature_groups()) + 3          # 去掉每组 + 点数 + 距离 + 两者
    for model in ("random_forest", "gradient_boosting"):
        assert len(res["ablation"][model]["pooled"]) == n_variants
        assert len(res["ablation_accuracy"][model]) == n_variants + 1


def test_train_size_nested_and_largest_reuses_base(stage3):
    metrics = stage3[0]
    curve = metrics["results"]["train_size"]["curve"]
    for model, rows in curve.items():
        objs = [r["train_objects"] for r in rows]
        assert objs == sorted(objs) and objs[-1] == metrics["training_objects"]["augmented"]
        # 最大规模就是基础模型（训练 + 验证全部房间）
        assert rows[-1]["pooled"]["acc"] == pytest.approx(
            metrics["results"]["accuracy"][f"augmented/{model}"]["pooled"]["acc"])


def test_density_pairs_conserve_counts(stage3):
    metrics = stage3[0]
    n_full = metrics["eval_sets"]["full"]
    for model, by_density in metrics["results"]["density_pairs"].items():
        assert set(by_density) == set(DENSITIES[1:])
        for d, r in by_density.items():
            assert r["matched"] == metrics["eval_sets"][d]
            assert r["matched"] + r["dropped_below_min_points"] == n_full
            assert (r["both_correct"] + r["full_only_correct"] + r["thinned_only_correct"]
                    + r["both_wrong"]) == r["matched"]


def test_occlusion_bins_cover_all_seen_objects(stage3):
    metrics = stage3[0]
    occ = metrics["results"]["occlusion"]
    assert sum(b["objects"] for b in occ["bins"]) == occ["n_seen"]
    # 每个模型在各箱的样本数之和等于完整密度下参与分类的物体数
    for model in MODELS:
        assert sum(b["models"][model]["n"] for b in occ["bins"]) == metrics["eval_sets"]["full"]
    assert all(b["classified"] <= b["objects"] for b in occ["bins"])
    assert occ["bins"][-1]["fully_occluded"] >= 0 and all(b["fully_occluded"] == 0 for b in occ["bins"][:-1])


def test_challenge_groups_conserve_objects(stage3):
    metrics, _, _ = stage3
    ch = metrics["results"]["challenge"]
    assert set(ch) == {"full", "1/4 lines"}
    full = ch["full"]
    cats = ("occlusion", "crowded", "far", "small", "out_of_range")
    for c in cats:
        v = full[c]["visibility"]
        assert v["objects"] == v["blind_spot"] + v["occluded"] + v["below_min_points"] + v["classified"]
        assert full[c]["rooms"] == 2
        for m in MODELS:
            assert full[c]["models"][m]["n"] == v["classified"]
    # 遮挡类：目标与遮挡物各 pairs_per_room 个；out_of_range 的三个子类之和等于该类
    assert full["occlusion"]["visibility"]["objects"] == full["occlusion: occluders"]["visibility"]["objects"]
    assert sum(full[f"out_of_range: {k}"]["visibility"]["objects"] for k in ("large", "flat", "tall")) == \
        full["out_of_range"]["visibility"]["objects"]


def test_dbscan_matches_gt_objects(stage3):
    metrics, _, _ = stage3
    db = metrics["results"]["dbscan"]
    assert len(db["tuning"]["grid"]) == 2 and db["tuning"]["rooms"] == 3
    dev = db["dev"]
    assert dev["gt_objects"] == dev["gt_grouping_objects"] == metrics["eval_sets"]["full"]
    assert 0 <= dev["found"] <= dev["gt_objects"]
    assert dev["spurious_clusters"] == dev["clusters"] - dev["found"]
    for m, r in dev["models"].items():
        assert r["dbscan_pipeline_acc"] <= r["dbscan_acc_given_found"] + 1e-12 or dev["found"] == 0
        assert r["gt_minus_dbscan"]["diff"] == pytest.approx(r["gt_grouping_acc"] - r["dbscan_pipeline_acc"])
    assert set(db["challenge_found_rate"]) == {"occlusion", "crowded", "far", "small", "out_of_range"}


def test_occlusion_points_stratified(stage3):
    metrics = stage3[0]
    st = metrics["results"]["occlusion"]["points_stratified"]
    for sname in ("full", "pooled"):
        for model in MODELS:
            r = st[sname][model]
            assert r["n_exposed"] + r["n_unexposed"] == metrics["eval_sets"][sname]
            assert r["p_holm"] >= r["p"] - 1e-12
            assert sum(b["exposed_n"] + b["unexposed_n"] for b in r["by_stratum"]) == metrics["eval_sets"][sname]
