"""阶段 2 的端到端冒烟测试：检查条件、训练方式和输出表之间的接线。"""
import importlib.util
import json
import math
import re

import numpy as np
import pytest
from threadpoolctl import threadpool_limits

from src.config import apply_condition, data_seeds, load_config, repo_root
from src.dataset import build_tables
from src.models import make_model


MODELS = ("knn", "random_forest", "gradient_boosting", "mlp")
REGIMES = ("full_only", "augmented")
DENSITIES = ("full", "1/2 lines", "1/4 lines", "1/2 columns", "1/4 columns")
SPLITS = ("train", "val", "dev")
CONDITIONS = ("main", "clean", "vlp16")


@pytest.fixture(scope="module")
def stage2(tmp_path_factory):
    """保留真实扫描参数，只缩小房间数和调参网格；整个模块仅运行一次脚本。"""
    tmp_path = tmp_path_factory.mktemp("stage2")
    cfg = load_config(repo_root() / "configs" / "main.json")
    for split, n in (("train", 24), ("val", 8), ("dev", 12)):
        cfg["data"][split]["n"] = n
    cfg["tuning"] = {
        "knn": {"k": [1, 5], "weights": ["uniform"]},
        "random_forest": {"n_estimators": [20], "max_depth": [None], "min_samples_leaf": [1]},
        "gradient_boosting": {"learning_rate": [0.1], "max_iter": [20], "max_leaf_nodes": [15]},
        "mlp": {"hidden": [[16]], "alpha": [0.001]},
    }
    cfg["eval"]["n_boot"] = 50
    cfg_path = tmp_path / "tiny.json"
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
    out, cache = tmp_path / "out", tmp_path / "cache"
    spec = importlib.util.spec_from_file_location("run_stage2_smoke", repo_root() / "scripts" / "run_stage2.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    # 小表使用单线程数值计算，避免线程调度开销；退出后恢复其他测试的设置。
    with threadpool_limits(limits=1):
        module.main(["--config", str(cfg_path), "--workers", "1", "--out", str(out), "--cache", str(cache)])
    metrics = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
    return metrics, cfg_path, out, cache


def test_expected_figures(stage2):
    """显式列出图名，避免脚本漏掉某个模型、训练方式或房间图。"""
    _, _, out, _ = stage2
    expected = {"knn_tuning.png", "noise_transfer.png"}
    for regime in REGIMES:
        expected.update(f"{plot}_{regime}.png" for plot in ("acc_vs_points", "acc_vs_rings", "acc_by_density"))
        expected.update(f"confusion_{model}_{regime}.png" for model in MODELS)
    expected.update(f"rooms/room_100500_{density}.png" for density in
                    ("full", "1-2_lines", "1-4_lines", "1-2_columns", "1-4_columns", "full_clean"))
    for name in sorted(expected):
        path = out / name
        assert path.is_file(), name
        assert path.stat().st_size > 0, name


def test_room_splits_and_no_final_test_artifacts(stage2):
    """检查结果中的种子范围，以及所有缓存表和房间文件的真实种子。"""
    metrics, cfg_path, out, cache = stage2
    cfg = load_config(cfg_path)
    assert metrics["rooms"] == {"train": 24, "val": 8, "dev": 12}
    assert metrics["seed_spans"] == {"train": [0, 24], "val": [100000, 100008], "dev": [100500, 100512]}
    assert metrics["shortcut_checks"]["final_test_seeds_untouched"] is True
    assert metrics["shortcut_checks"]["room_ids_disjoint"] is True
    assert len(list(cache.rglob("*.npz"))) == 9
    for root in (cache, out):
        for path in root.rglob("*"):
            if not path.is_file():
                continue
            for seed in re.findall(r"(?:room|seed)_(\d+)", str(path.relative_to(root))):
                assert int(seed) < 200000, path
            if path.suffix == ".npz":
                split = path.stem.split("_")[1]
                allowed = set(data_seeds(cfg, split))
                with np.load(path, allow_pickle=False) as arrays:
                    keys = [key for key in arrays.files if key.endswith("__room_id")]
                    assert keys, path
                    for key in keys:
                        ids = arrays[key]
                        assert np.all((ids >= 0) & (ids < 200000)), (path, key)
                        assert set(ids) <= allowed, (path, key)
            else:
                assert path.suffix in (".json", ".png"), path


def _check_bins(evaluation):
    """分箱计数不能超过同一张表的总行数，也不能有比样本数更多的正确预测。"""
    n = evaluation["overall"]["n"]
    for key in ("by_points", "by_rings"):
        assert sum(row["n"] for row in evaluation[key]) <= n
        for row in evaluation[key]:
            assert 0 <= row["correct"] <= row["n"]


def test_main_table_counts_and_training_regimes(stage2):
    metrics, _, _, _ = stage2
    visibility = metrics["visibility"]["main"]
    assert set(metrics["main"]) == set(REGIMES)
    for regime in REGIMES:
        assert set(metrics["main"][regime]) == set(MODELS)
        for model in MODELS:
            result = metrics["main"][regime][model]
            densities = result["by_density"]
            assert set(densities) == set(DENSITIES)
            assert densities["full"]["overall"]["n"] == visibility["dev"]["classified"]
            assert result["pooled_densities"]["overall"]["n"] == sum(
                densities[density]["overall"]["n"] for density in DENSITIES)
            for evaluation in (*densities.values(), result["pooled_densities"]):
                _check_bins(evaluation)
    training = metrics["training_objects"]
    assert training["augmented"] > training["full_only"]
    assert training["full_only"] == visibility["train"]["classified"] + visibility["val"]["classified"]


def test_noise_transfer_and_vlp16_tables(stage2):
    metrics, _, _, _ = stage2
    assert set(metrics["noise_transfer"]) == set(metrics["vlp16"]) == set(MODELS)
    for model in MODELS:
        transfer = metrics["noise_transfer"][model]
        assert transfer["train_main__test_main"]["overall"] == (
            metrics["main"]["full_only"][model]["by_density"]["full"]["overall"])
        assert transfer["train_clean__test_clean"]["overall"]["n"] == (
            metrics["visibility"]["clean"]["dev"]["classified"])
        assert metrics["vlp16"][model]["overall"]["n"] == (
            metrics["visibility"]["vlp16"]["dev"]["classified"])
        for evaluation in (*transfer.values(), metrics["vlp16"][model]):
            _check_bins(evaluation)


def test_visibility_accounting(stage2):
    metrics, _, _, _ = stage2
    visibility = metrics["visibility"]
    categories = ("blind_spot", "occluded", "below_min_points", "classified")
    for condition in CONDITIONS:
        for split in SPLITS:
            counts = visibility[condition][split]
            assert sum(counts[key] for key in categories) == counts["objects"]
    for split in SPLITS:
        assert len({visibility[condition][split]["objects"] for condition in CONDITIONS}) == 1
        assert visibility["vlp16"][split]["blind_spot"] >= visibility["main"][split]["blind_spot"]
    for density in DENSITIES:
        counts = visibility["main_dev_by_density"][density]
        assert sum(counts[key] for key in categories) == counts["objects"]
        assert counts["objects"] == visibility["main"]["dev"]["objects"]


def test_accuracy_and_interval_ranges(stage2):
    """递归覆盖所有结果；空分箱的准确率和区间按接口约定为 NaN。"""
    metrics, _, _, _ = stage2

    def check(value, trail="metrics"):
        if isinstance(value, dict):
            for key in ("acc", "val_acc", "balanced_acc", "majority_baseline"):
                if key in value:
                    accuracy = value[key]
                    if value.get("n") == 0:
                        assert math.isnan(accuracy), (trail, key)
                    else:
                        assert 0 <= accuracy <= 1, (trail, key)
            intervals = []
            if "room_boot95" in value:
                intervals.append(value["room_boot95"])
            if "boot_lo" in value:
                intervals.append((value["boot_lo"], value["boot_hi"]))
            for lo, hi in intervals:
                if value.get("n") == 0:
                    assert math.isnan(lo) and math.isnan(hi), trail
                else:
                    # 百分位区间不保证包含点估计，但端点必须有序且为合法概率。
                    assert 0 <= lo <= hi <= 1, trail
            for key, child in value.items():
                check(child, f"{trail}.{key}")
        elif isinstance(value, list):
            for i, child in enumerate(value):
                check(child, f"{trail}[{i}]")

    check(metrics)


def test_knn_accuracy_independently_recomputed(stage2):
    """不调用脚本辅助函数或缓存，独立重建带噪完整密度的训练及 dev 表。"""
    metrics, cfg_path, _, _ = stage2
    cfg = apply_condition(load_config(cfg_path), "main")
    train_seeds = np.concatenate([data_seeds(cfg, "train"), data_seeds(cfg, "val")])
    with threadpool_limits(limits=1):
        train = build_tables(train_seeds, cfg, [(1, 1)], workers=1)[(1, 1)]["table"]
        dev = build_tables(data_seeds(cfg, "dev"), cfg, [(1, 1)], workers=1)[(1, 1)]["table"]
        params = metrics["tuning"]["best"]["knn"]["params"]
        model = make_model("knn", 0, params).fit(train["x"], train["y"])
        accuracy = float(np.mean(model.predict(dev["x"]) == dev["y"]))
    reported = metrics["main"]["full_only"]["knn"]["by_density"]["full"]["overall"]
    assert len(dev["y"]) == reported["n"]
    assert accuracy == pytest.approx(reported["acc"], rel=0, abs=1e-12)
