"""阶段 1 Pilot：可视化 20 个房间；140 / 60 个房间、真值分组、特征 + 随机森林；
画“准确率 vs 每个物体点数”曲线；做防作弊检查。结果写到 results/pilot/。

用法：python scripts/run_pilot.py --config configs/pilot.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.stats import ks_2samp
from sklearn.metrics import f1_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import check_disjoint, load_config, repo_root, split_seeds  # noqa: E402
from src.dataset import build_table, simulate  # noqa: E402
from src.evaluate import (accuracy_by_bin, bin_edges_from_config, plot_accuracy_vs_points,  # noqa: E402
                          plot_confusion_matrix, wilson_ci)
from src.features import feature_names  # noqa: E402
from src.models import make_random_forest  # noqa: E402
from src.visualize import plot_room_grid, plot_room_scan  # noqa: E402

MODEL_SEED = 0


def summarize(y, pred):
    k, n = int((y == pred).sum()), len(y)
    lo, hi = wilson_ci(k, n)
    return {"n": n, "acc": k / n, "ci95": [lo, hi], "macro_f1": float(f1_score(y, pred, average="macro"))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/pilot.json")
    args = ap.parse_args()
    cfg = load_config(args.config)
    classes = cfg["objects"]["classes"]
    out = repo_root() / "results" / "pilot"
    (out / "rooms").mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    train_seeds = split_seeds(cfg, "train", cfg["pilot"]["n_train"])
    test_seeds = split_seeds(cfg, "test", cfg["pilot"]["n_test"])
    check_disjoint(train=train_seeds, test=test_seeds)

    # 1. 可视化前 n_visualize 个训练房间
    vis = [simulate(s, cfg) for s in train_seeds[:cfg["pilot"]["n_visualize"]]]
    for room, scan in vis:
        plot_room_scan(scan, room, classes, out / "rooms" / f"room_{room.room_id:06d}.png")
    plot_room_grid([s for _, s in vis], [r for r, _ in vis], classes, out / "rooms_grid.png")

    # 2. 数据与特征（由种子现场生成，不保存点）
    train, train_objs, train_counts = build_table(train_seeds, cfg)
    test, test_objs, test_counts = build_table(test_seeds, cfg)
    check_disjoint(train=train["room_id"], test=test["room_id"])

    # 3. 随机森林
    rf = make_random_forest(MODEL_SEED, cfg["model"]["n_estimators"])
    rf.fit(train["x"], train["y"])
    pred = rf.predict(test["x"])
    edges = bin_edges_from_config(cfg["eval"]["bin_edges"])
    bins = accuracy_by_bin(test["y"], pred, test["n_points"], edges)
    targets = {"target 90%": (50, np.inf, 0.90), "target 75%": (10, 20, 0.75)}
    plot_accuracy_vs_points({"Random forest": bins}, out / "acc_vs_points.png",
                            f"Random forest, pilot test set ({len(test['y'])} objects, "
                            f"{len(test_seeds)} rooms)", targets)
    cm = plot_confusion_matrix(test["y"], pred, classes, out / "confusion.png",
                               "Random forest, pilot test set")

    # 4. 防作弊检查
    rf_size = make_random_forest(MODEL_SEED, cfg["model"]["n_estimators"]).fit(train["x_size"], train["y"])
    rf_count = make_random_forest(MODEL_SEED, cfg["model"]["n_estimators"]).fit(
        train["n_points"][:, None], train["y"])
    all_objs = np.vstack([train_objs, test_objs])
    ks = {classes[c]: float(ks_2samp(all_objs[all_objs[:, 0] == c, 1],
                                     all_objs[all_objs[:, 0] != c, 1]).pvalue)
          for c in range(len(classes))}
    importances = sorted(zip(feature_names(), rf.feature_importances_), key=lambda t: -t[1])

    metrics = {
        "config": args.config,
        "rooms": {"train": len(train_seeds), "test": len(test_seeds)},
        "object_counts": {"train": train_counts, "test": test_counts},
        "test_class_counts": {classes[c]: int((test["y"] == c).sum()) for c in range(len(classes))},
        "random_forest": {"train": summarize(train["y"], rf.predict(train["x"])),
                          "test": summarize(test["y"], pred)},
        "accuracy_by_points": bins,
        "confusion_matrix": cm.tolist(),
        "shortcut_checks": {
            "size_only_test": summarize(test["y"], rf_size.predict(test["x_size"])),
            "point_count_only_test": summarize(test["y"], rf_count.predict(test["n_points"][:, None])),
            "scale_ks_pvalue_class_vs_rest": ks,
            "room_ids_disjoint": True,
        },
        "test_points_per_object": {"median": float(np.median(test["n_points"])),
                                   "p10": float(np.percentile(test["n_points"], 10)),
                                   "p90": float(np.percentile(test["n_points"], 90))},
        "top_features": [[n, float(v)] for n, v in importances[:10]],
        "runtime_s": round(time.time() - t0, 1),
    }
    with open(out / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2, default=float)
    print(json.dumps({k: metrics[k] for k in ("object_counts", "random_forest", "shortcut_checks",
                                              "runtime_s")}, indent=2, default=float))


if __name__ == "__main__":
    main()
