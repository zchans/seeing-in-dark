"""阶段 2（正式配置）：带噪声的完整数据 + 四个模型 + 验证集调参 + 抽稀 / 噪声 / VLP-16 对照。

- 数据：训练 3000、验证 500、dev 1000 个房间（见配置 data 段）。**不生成、不读取最终测试集。**
- 调参：只在 main 条件（HDL-32E，σ = 2 cm）、完整密度下，用 训练 -> 验证 选超参；
  其余条件沿用同一组超参。
- 评估：选定超参后在 训练 + 验证 上重训，所有数字报在 dev 房间上。
- main 条件给出两种训练方式（超参相同）：
  full_only —— 只用完整密度的扫描训练；
  augmented —— 训练房间另加各抽稀密度的副本（稀疏增强；dev 房间从不进入训练）。
  只用完整密度训练的模型在抽稀扫描上会因分布偏移而大幅掉点，所以“准确率 vs 点数 / 线数”曲线
  以 augmented 为主，full_only 作为对照一并保存。两者差异的显著性检验留到阶段 3。

结果写到 results/stage2/。用法：python scripts/run_stage2.py --config configs/main.json
"""
import argparse
import itertools
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from scipy.stats import ks_2samp
from sklearn.metrics import f1_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import apply_condition, check_disjoint, data_seeds, load_config, repo_root  # noqa: E402
from src.dataset import cached_tables, code_version, simulate, visibility_counts  # noqa: E402
from src.evaluate import (accuracy_by_bin, bin_edges_from_config, plot_accuracy_by_condition,  # noqa: E402
                          plot_accuracy_vs_points, plot_confusion_matrix, plot_knn_tuning,
                          room_bootstrap_ci, wilson_ci)
from src.features import feature_groups, feature_names  # noqa: E402
from src.models import make_model, make_random_forest  # noqa: E402
from src.scan import thin_mask  # noqa: E402
from src.visualize import plot_room_scan  # noqa: E402

MODEL_SEED = 0
MODEL_LABELS = {"knn": "KNN", "random_forest": "Random forest",
                "gradient_boosting": "Gradient boosting", "mlp": "MLP"}
FULL = (1, 1)
REGIME_TITLES = {"full_only": "trained on full-density scans only",
                 "augmented": "trained with thinned copies of the training rooms"}
POINT_ARRAYS = ("points", "object_id", "label", "ring", "col", "range")


def density_label(thinning):
    lines, cols = thinning
    if (lines, cols) == FULL:
        return "full"
    return f"1/{lines} lines" if cols == 1 else f"1/{cols} columns"


def grid(space):
    """超参网格的笛卡尔积，按配置中的书写顺序（简单的设置写在前面）。"""
    keys = list(space)
    for values in itertools.product(*(space[k] for k in keys)):
        yield dict(zip(keys, values))


def tune(name, space, train, val):
    results = []
    for params in grid(space):
        t0 = time.time()
        pred = make_model(name, MODEL_SEED, params).fit(train["x"], train["y"]).predict(val["x"])
        results.append({"params": params, "val_acc": float((pred == val["y"]).mean()),
                        "fit_s": round(time.time() - t0, 1)})
    return results


def best_of(results):
    """验证集准确率最高者；并列时取网格中靠前（更简单）的设置。"""
    return max(results, key=lambda r: r["val_acc"])


def concat(*tables):
    return {k: np.concatenate([t[k] for t in tables]) for k in tables[0]}


def summarize(y, pred, room_id, n_boot):
    k, n = int((y == pred).sum()), len(y)
    return {"n": n, "acc": k / n, "wilson95": list(wilson_ci(k, n)),
            "room_boot95": list(room_bootstrap_ci(y == pred, room_id, n_boot)),
            "macro_f1": float(f1_score(y, pred, average="macro"))}


def evaluate(pred, table, ecfg):
    """一组预测的完整统计：总体、按点数分箱、按物体上的扫描线数分箱。"""
    y, rooms, n_boot = table["y"], table["room_id"], ecfg["n_boot"]
    return {
        "overall": summarize(y, pred, rooms, n_boot),
        "by_points": accuracy_by_bin(y, pred, table["n_points"], bin_edges_from_config(ecfg["bin_edges"]),
                                     rooms, n_boot),
        "by_rings": accuracy_by_bin(y, pred, table["n_rings"], bin_edges_from_config(ecfg["ring_edges"]),
                                    rooms, n_boot),
    }


def fit_models(params, table, columns=None):
    x = table["x"] if columns is None else table["x"][:, columns]
    return {name: make_model(name, MODEL_SEED, p).fit(x, table["y"]) for name, p in params.items()}


def points_distribution(table, edges):
    """参与分类的物体在各点数箱里的数量与占比。"""
    n = table["n_points"]
    return [{"lo": lo, "hi": hi, "n": int(((n >= lo) & (n < hi)).sum()),
             "share": float(((n >= lo) & (n < hi)).mean())} for lo, hi in zip(edges[:-1], edges[1:])]


def thin_scan(scan, thinning):
    keep = thin_mask(scan["ring"], scan["col"], *thinning)
    return {k: (v[keep] if k in POINT_ARRAYS else v) for k, v in scan.items()}


def condition_row(label, stats):
    """summarize 的结果 -> plot_accuracy_by_condition 的一行（区间用按房间 bootstrap）。"""
    return {"label": label, "n": stats["n"], "acc": stats["acc"],
            "ci_lo": stats["room_boot95"][0], "ci_hi": stats["room_boot95"][1]}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/main.json")
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    ap.add_argument("--out", default=None, help="结果目录，默认 results/stage2")
    ap.add_argument("--cache", default=None, help="特征表缓存目录，默认 data/features")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    classes = cfg["objects"]["classes"]
    ecfg = cfg["eval"]
    edges = bin_edges_from_config(ecfg["bin_edges"])
    min_points = cfg["features"]["min_points"]
    thinnings = [tuple(t) for t in cfg["thinning"]]
    out = Path(args.out) if args.out else repo_root() / "results" / "stage2"
    (out / "rooms").mkdir(parents=True, exist_ok=True)
    cache = Path(args.cache) if args.cache else repo_root() / "data" / "features"
    t0 = time.time()

    # 1. 种子：训练 / 验证 / dev 互不相交；最终测试集的种子只用于确认不相交，本脚本不生成也不读取
    seeds = {s: data_seeds(cfg, s) for s in ("train", "val", "dev")}
    check_disjoint(**seeds, final_test=data_seeds(cfg, "test"))

    # 2. 特征表：三个扫描条件；只有 main 条件需要全部抽稀密度（dev 用于评估，训练 / 验证用于稀疏增强）
    conds = {name: apply_condition(cfg, name) for name in cfg["conditions"]}
    tables = {}
    for cond, ccfg in conds.items():
        for split in seeds:
            need = thinnings if cond == "main" else [FULL]
            tables[cond, split] = cached_tables(f"{cond}_{split}", seeds[split], ccfg, need, cache, args.workers)
    tab = lambda cond, split, thinning=FULL: tables[cond, split][thinning]["table"]  # noqa: E731
    for cond in conds:
        check_disjoint(**{s: tab(cond, s)["room_id"] for s in seeds})
    t_data = time.time() - t0

    # 3. 验证集调参（main 条件，完整密度，训练 -> 验证）
    tuning = {name: tune(name, space, tab("main", "train"), tab("main", "val"))
              for name, space in cfg["tuning"].items()}
    best = {name: best_of(results) for name, results in tuning.items()}
    params = {name: b["params"] for name, b in best.items()}
    plot_knn_tuning([{**r["params"], "val_acc": r["val_acc"]} for r in tuning["knn"]], out / "knn_tuning.png",
                    f"KNN on the validation set ({len(tab('main', 'val')['y'])} objects, "
                    f"{len(seeds['val'])} rooms, noise 2 cm)")
    t_tune = time.time() - t0 - t_data

    # 4. 各条件在 训练 + 验证 上重训
    trval = {cond: concat(tab(cond, "train"), tab(cond, "val")) for cond in conds}
    models = {cond: fit_models(params, trval[cond]) for cond in conds}

    # 5. main 条件：两种训练方式在 dev 各抽稀密度上的结果，以及五个密度合并后的“准确率 vs 点数 / 线数”
    augmented_train = concat(*(tab("main", s, t) for s in ("train", "val") for t in thinnings))
    regime_models = {"full_only": models["main"], "augmented": fit_models(params, augmented_train)}
    dev_pooled = concat(*(tab("main", "dev", t) for t in thinnings))
    n_dev = len(seeds["dev"])
    targets = {"target 90%": (50, np.inf, 0.90), "target 75%": (10, 20, 0.75)}
    main_results = {}
    for regime, fitted in regime_models.items():
        res = {}
        for name, model in fitted.items():
            preds = {t: model.predict(tab("main", "dev", t)["x"]) for t in thinnings}
            res[name] = {
                "by_density": {density_label(t): evaluate(preds[t], tab("main", "dev", t), ecfg)
                               for t in thinnings},
                "pooled_densities": evaluate(np.concatenate([preds[t] for t in thinnings]), dev_pooled, ecfg),
            }
            cm = plot_confusion_matrix(tab("main", "dev")["y"], preds[FULL], classes,
                                       out / f"confusion_{name}_{regime}.png",
                                       f"{MODEL_LABELS[name]}, dev rooms, full density, noise 2 cm\n"
                                       f"({REGIME_TITLES[regime]})")
            res[name]["confusion_matrix_full"] = cm.tolist()
        main_results[regime] = res
        plot_accuracy_vs_points(
            {MODEL_LABELS[m]: r["pooled_densities"]["by_points"] for m, r in res.items()},
            out / f"acc_vs_points_{regime}.png",
            f"Accuracy vs points per object ({n_dev} dev rooms, 5 scan densities pooled, noise 2 cm)\n"
            f"Models {REGIME_TITLES[regime]}",
            targets, ci_keys=("boot_lo", "boot_hi"))
        plot_accuracy_vs_points(
            {MODEL_LABELS[m]: r["pooled_densities"]["by_rings"] for m, r in res.items()},
            out / f"acc_vs_rings_{regime}.png",
            f"Accuracy vs scan lines on the object ({n_dev} dev rooms, 5 scan densities pooled, noise 2 cm)\n"
            f"Models {REGIME_TITLES[regime]}",
            xlabel="Scan lines hitting the object", ci_keys=("boot_lo", "boot_hi"))
        plot_accuracy_by_condition(
            {MODEL_LABELS[m]: [condition_row(d, s["overall"]) for d, s in r["by_density"].items()]
             for m, r in res.items()},
            out / f"acc_by_density_{regime}.png",
            f"Accuracy by scan density ({n_dev} dev rooms, same objects thinned, noise 2 cm)\n"
            f"Models {REGIME_TITLES[regime]}",
            xlabel="Scan density (structured thinning of the HDL-32E scan)")

    # 6. 噪声对照：训练条件 x 测试条件（完整密度）；随机森林去掉法向特征组的对照
    noise = {}
    for name in params:
        noise[name] = {}
        for tr, te in (("clean", "clean"), ("clean", "main"), ("main", "main"), ("main", "clean")):
            t = tab(te, "dev")
            noise[name][f"train_{tr}__test_{te}"] = evaluate(models[tr][name].predict(t["x"]), t, ecfg)
    keep_cols = [i for g, idx in feature_groups().items() if g != "normals" for i in idx]
    rf_params = {"random_forest": params["random_forest"]}
    no_normals = {}
    for tr in ("clean", "main"):
        rf = fit_models(rf_params, trval[tr], keep_cols)["random_forest"]
        t = tab("main", "dev")
        no_normals[f"train_{tr}__test_main"] = summarize(t["y"], rf.predict(t["x"][:, keep_cols]),
                                                         t["room_id"], ecfg["n_boot"])
    transfer_labels = {"train_clean__test_clean": "clean → clean", "train_clean__test_main": "clean → noisy",
                       "train_main__test_main": "noisy → noisy"}
    plot_accuracy_by_condition(
        {MODEL_LABELS[m]: [condition_row(lab, r[key]["overall"]) for key, lab in transfer_labels.items()]
         for m, r in noise.items()},
        out / "noise_transfer.png",
        f"Training noise → test noise ({n_dev} dev rooms, full density, noisy = 2 cm)",
        xlabel="Training scans → test scans")

    # 7. VLP-16（σ = 3 cm）：在该条件自己的 训练 + 验证 房间上训练
    vlp = {}
    for name, model in models["vlp16"].items():
        t = tab("vlp16", "dev")
        vlp[name] = evaluate(model.predict(t["x"]), t, ecfg)

    # 8. 可见率（全部物体四类计数）与点数分布
    visibility = {cond: {s: visibility_counts(tables[cond, s][FULL]["objects"], min_points) for s in seeds}
                  for cond in conds}
    visibility["main_dev_by_density"] = {
        density_label(t): visibility_counts(tables["main", "dev"][t]["objects"], min_points) for t in thinnings}
    distribution = {cond: points_distribution(tab(cond, "dev"), edges) for cond in conds}
    distribution["main_dev_pooled_densities"] = points_distribution(dev_pooled, edges)

    # 9. 防作弊检查（main 条件）
    dev = tab("main", "dev")
    rf_size = make_random_forest(MODEL_SEED, 300).fit(trval["main"]["x_size"], trval["main"]["y"])
    rf_count = make_random_forest(MODEL_SEED, 300).fit(trval["main"]["n_points"][:, None], trval["main"]["y"])
    objs = concat(*(tables["main", s][FULL]["objects"] for s in seeds))
    ks = {classes[c]: float(ks_2samp(objs["scale"][objs["y"] == c], objs["scale"][objs["y"] != c]).pvalue)
          for c in range(len(classes))}
    dense = {cond: {m: r[-1] for m, r in
                    ((m, (main_results["full_only"][m]["by_density"]["full"] if cond == "main"
                          else noise[m]["train_clean__test_clean"])["by_points"]) for m in params)}
             for cond in ("main", "clean")}
    shortcut = {
        "size_only_dev": summarize(dev["y"], rf_size.predict(dev["x_size"]), dev["room_id"], ecfg["n_boot"]),
        "point_count_only_dev": summarize(dev["y"], rf_count.predict(dev["n_points"][:, None]),
                                          dev["room_id"], ecfg["n_boot"]),
        "scale_ks_pvalue_class_vs_rest": ks,
        "room_ids_disjoint": True,
        "final_test_seeds_untouched": True,
        "accuracy_at_200plus_points": {cond: {m: {"n": r["n"], "acc": r["acc"]} for m, r in d.items()}
                                       for cond, d in dense.items()},
    }

    # 10. 同一个 dev 房间：五个抽稀密度（带噪）和无噪声完整扫描，供肉眼检查
    room, scan = simulate(seeds["dev"][0], conds["main"])
    for t in thinnings:
        plot_room_scan(thin_scan(scan, t), room, classes,
                       out / "rooms" / f"room_{room.room_id:06d}_{density_label(t).replace('/', '-').replace(' ', '_')}.png")
    room, scan = simulate(seeds["dev"][0], conds["clean"])
    plot_room_scan(scan, room, classes, out / "rooms" / f"room_{room.room_id:06d}_full_clean.png")

    rf_imp = models["main"]["random_forest"].feature_importances_
    metrics = {
        "config": args.config,
        "code_version": code_version(),
        "evaluation_rooms": "dev (val seed range, disjoint from tuning rooms); final test set not used",
        "rooms": {k: len(v) for k, v in seeds.items()},
        "seed_spans": {k: [int(v[0]), int(v[-1]) + 1] for k, v in seeds.items()},
        "conditions": {name: {"sensor": c["scanner"]["sensor"], "noise_std": c["scanner"]["noise_std"]}
                       for name, c in conds.items()},
        "visibility": visibility,
        "dev_points_distribution": distribution,
        "dev_class_counts_main_full": {classes[c]: int((dev["y"] == c).sum()) for c in range(len(classes))},
        "tuning": {"results": tuning, "best": best},
        "training_objects": {"full_only": int(len(trval["main"]["y"])), "augmented": int(len(augmented_train["y"]))},
        "main": main_results,
        "noise_transfer": noise,
        "random_forest_without_normals": no_normals,
        "vlp16": vlp,
        "shortcut_checks": shortcut,
        "top_features_rf": [[f, float(v)] for f, v in
                            sorted(zip(feature_names(), rf_imp), key=lambda t: -t[1])[:10]],
        "runtime_s": {"data": round(t_data, 1), "tuning": round(t_tune, 1), "total": round(time.time() - t0, 1)},
    }
    with open(out / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2, default=float)

    print(json.dumps({"best": {k: {"params": v["params"], "val_acc": round(v["val_acc"], 4)} for k, v in best.items()},
                      "runtime_s": metrics["runtime_s"]}, indent=2))
    for regime, res in main_results.items():
        for name, r in res.items():
            print(f"{regime:10s} {MODEL_LABELS[name]:18s}", " ".join(
                f"{d}: {s['overall']['acc']:.3f} (n={s['overall']['n']})" for d, s in r["by_density"].items()))

if __name__ == "__main__":
    main()
