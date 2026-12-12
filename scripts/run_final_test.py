"""最终测试：在 1000 个从未使用过的房间（种子 [201000, 202000)）上评估一次。

**只运行一次。** 要比较的全部内容预先写在 configs/final.json（预先登记），运行后不再增减；
必须显式加 --final；results/final/metrics.json 已存在时拒绝再次运行。

预先登记的内容：
- 模型：KNN、随机森林、梯度提升、MLP（48 维，稀疏增强训练）；梯度提升、随机森林加逐扫描线轮廓特征。
  主分析为梯度提升（48 维，原计划的主方法）；“加轮廓特征”是对阶段 5 在 dev 上发现的验证性检验。
- 配对比较（按房间 bootstrap + McNemar，同一评估集内 Holm 校正）：模型族两两、加 / 不加轮廓特征。
- 校准：梯度提升（48 维与加轮廓特征）用按点数分档的温度缩放；温度由只用训练房间训练的同款模型在验证房间上拟合。
- 全自动流程（不用真值）：A = 阶段 3 的分组 + 梯度提升 48 维；
  G = 阶段 5 每个密度最好的分组 + 梯度提升加轮廓特征 + 按点数分档的温度校准。
  需要墙和地面，按种子重新生成测试房间，并核对物体上的点与冻结文件逐点相同。
- 防作弊检查、可见率；所有模型在 dev 上的同一指标并列，检查一致性。

--dry-run-on-dev：把“测试集”换成 dev 房间做全规模彩排（冻结到另一个目录），用来在真正运行前核对脚本；
彩排的结果应与阶段 2、3、5 在 dev 上的数字一致。

用法：python scripts/run_final_test.py --config configs/final.json --final
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from src.config import apply_condition, check_disjoint, data_seeds, load_config, repo_root  # noqa: E402
from src.dataset import (_map, build_tables_from_frozen, cached_tables, code_version, freeze_split,  # noqa: E402
                         frozen_path, load_frozen, visibility_counts)
from src.evaluate import (bin_edges_from_config, expected_calibration_error, paired_room_bootstrap,  # noqa: E402
                          plot_accuracy_vs_points, plot_confusion_matrix, plot_differences)
from src.models import make_model, make_random_forest  # noqa: E402
from src.pipeline import final_system_worker  # noqa: E402
from src.ring_features import (align_ring, cached_ring_tables, ring_rows_from_record,  # noqa: E402
                               rows_to_ring_table)
from run_experiments import comparison_family, forest_rows  # noqa: E402
from run_stage2 import FULL, MODEL_LABELS, MODEL_SEED, concat, density_label, evaluate, summarize  # noqa: E402
from run_stage5 import _apply_temperature, _temperature  # noqa: E402

POOLED = "pooled"


def load_json(path):
    p = Path(path)
    return json.loads((p if p.is_absolute() else repo_root() / p).read_text(encoding="utf-8"))


def xmat(table, ring, use_ring):
    return np.hstack([table["x"], ring]) if use_ring else table["x"]


def label(key):
    name, feats = key.split("/")
    return MODEL_LABELS[name] + (" + contour" if feats == "ring" else "")


def calibrated(proba, n_points, temps, edges):
    """按点数分档的温度缩放；temps 为 {档序号: T}。"""
    idx = np.digitize(n_points, edges[1:-1])
    out = np.empty_like(proba)
    for b, t in temps.items():
        m = idx == b
        if m.any():
            out[m] = _apply_temperature(proba[m], t)
    return out


def fit_temps(proba_val, y_val, n_val, edges):
    t_all = _temperature(proba_val, y_val)
    idx = np.digitize(n_val, edges[1:-1])
    return {b: (_temperature(proba_val[idx == b], y_val[idx == b]) if (idx == b).sum() >= 50 else t_all)
            for b in range(len(edges) - 1)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/final.json")
    ap.add_argument("--final", action="store_true", help="确认这是唯一一次最终评估")
    ap.add_argument("--dry-run-on-dev", action="store_true", help="彩排：用 dev 房间代替测试集")
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    ap.add_argument("--out", default=None, help="默认 results/final")
    ap.add_argument("--cache", default=None)
    ap.add_argument("--frozen", default=None, help="默认 data/test_frozen")
    args = ap.parse_args(argv)
    if not (args.final or args.dry_run_on_dev):
        raise SystemExit("最终测试只运行一次：确认所有决策已定后加 --final（或用 --dry-run-on-dev 彩排）")
    if args.final and args.dry_run_on_dev:
        raise SystemExit("--final 与 --dry-run-on-dev 不能同时使用")
    fcfg = load_json(args.config)
    base = Path(fcfg["base_config"])
    cfg = load_config(base if base.is_absolute() else repo_root() / base)
    dry = args.dry_run_on_dev
    out = Path(args.out) if args.out else repo_root() / "results" / ("final_dry_run" if dry else "final")
    if (out / "metrics.json").exists() and not dry:
        raise SystemExit(f"{out / 'metrics.json'} 已存在：最终测试已经运行过，不再重复")
    out.mkdir(parents=True, exist_ok=True)
    cache = Path(args.cache) if args.cache else repo_root() / "data" / "features"
    frozen = Path(args.frozen) if args.frozen else repo_root() / "data" / ("dev_frozen_dry_run" if dry else "test_frozen")
    t0 = time.time()

    seeds = {s: data_seeds(cfg, s) for s in ("train", "val", "dev", "test")}
    if dry:
        seeds["test"] = seeds["dev"]
        check_disjoint(train=seeds["train"], val=seeds["val"], dev=seeds["dev"])
    else:
        check_disjoint(**seeds)
    main_cfg = apply_condition(cfg, "main")
    thinnings = [tuple(t) for t in cfg["thinning"]]
    min_points, ecfg = cfg["features"]["min_points"], cfg["eval"]
    edges = bin_edges_from_config(ecfg["bin_edges"])
    n_boot = ecfg["n_boot"]
    params = {n: b["params"] for n, b in load_json(fcfg["stage2_metrics"])["tuning"]["best"].items()}
    classes = cfg["objects"]["classes"]

    # 1. 冻结测试房间（已存在的不覆盖），只从冻结文件读
    freeze_split(seeds["test"], main_cfg, frozen, args.workers)
    test = build_tables_from_frozen(seeds["test"], main_cfg, frozen, thinnings, args.workers)
    rows = {t: [] for t in thinnings}
    for s in seeds["test"]:
        r = ring_rows_from_record(load_frozen(frozen_path(frozen, s)), thinnings, min_points)
        for t in thinnings:
            rows[t] += r[t]
    test_ring = {t: align_ring(test[t]["table"], rows_to_ring_table(rows[t])) for t in thinnings}
    test_tabs = {t: test[t]["table"] for t in thinnings}

    # 2. 训练数据（稀疏增强）与 dev 对照
    tabs = {s: cached_tables(f"main_{s}", seeds[s], main_cfg, thinnings, cache, args.workers) for s in ("train", "val", "dev")}
    rings = {s: cached_ring_tables(f"main_{s}", seeds[s], main_cfg, thinnings, cache, args.workers) for s in ("train", "val", "dev")}
    part = lambda s: (concat(*(tabs[s][t]["table"] for t in thinnings)),  # noqa: E731
                      np.concatenate([align_ring(tabs[s][t]["table"], rings[s][t]) for t in thinnings]))
    tr, tr_r = part("train")
    va, va_r = part("val")
    trval, trval_r = concat(tr, va), np.concatenate([tr_r, va_r])
    dev_tabs = {t: tabs["dev"][t]["table"] for t in thinnings}
    dev_ring = {t: align_ring(dev_tabs[t], rings["dev"][t]) for t in thinnings}

    models = {}
    for key in fcfg["models"]:
        name, feats = key.split("/")
        models[key] = make_model(name, MODEL_SEED, params[name]).fit(xmat(trval, trval_r, feats == "ring"), trval["y"])

    def predict_sets(model, use_ring, tables, ring):
        p = {density_label(t): model.predict(xmat(tables[t], ring[t], use_ring)) for t in thinnings}
        p[POOLED] = np.concatenate([p[density_label(t)] for t in thinnings])
        return p

    def eval_sets(tables):
        s = {density_label(t): tables[t] for t in thinnings}
        s[POOLED] = concat(*tables.values())
        return s

    sets = {"test": eval_sets(test_tabs), "dev": eval_sets(dev_tabs)}
    preds = {"test": {}, "dev": {}}
    for key, m in models.items():
        use_ring = key.endswith("/ring")
        preds["test"][key] = predict_sets(m, use_ring, test_tabs, test_ring)
        preds["dev"][key] = predict_sets(m, use_ring, dev_tabs, dev_ring)
    res_models = {split: {key: {s: evaluate(p[s], sets[split][s], ecfg) for s in sets[split]}
                          for key, p in preds[split].items()} for split in ("test", "dev")}

    # 3. 预先登记的配对比较（测试集）
    pairs = [(f"{label(a)} − {label(b)}", a, b) for a, b in fcfg["comparisons"]]
    comparisons = comparison_family(pairs, preds["test"], sets["test"], n_boot, list(sets["test"]))

    # 4. 校准（只用 train 训练的同款模型 + val 拟合温度）
    calibration = {}
    temps_by_key = {}
    for key in fcfg["calibrated_models"]:
        name, feats = key.split("/")
        use_ring = feats == "ring"
        m_tr = make_model(name, MODEL_SEED, params[name]).fit(xmat(tr, tr_r, use_ring), tr["y"])
        temps = fit_temps(m_tr.predict_proba(xmat(va, va_r, use_ring)), va["y"], va["n_points"], edges)
        temps_by_key[key] = temps
        pooled = sets["test"][POOLED]
        p_raw = models[key].predict_proba(np.vstack([xmat(test_tabs[t], test_ring[t], use_ring) for t in thinnings]))
        p_cal = calibrated(p_raw, pooled["n_points"], temps, edges)
        calibration[key] = {"temperatures": {str(b): t for b, t in temps.items()}}
        for nm, p in (("uncalibrated", p_raw), ("temperature by point count", p_cal)):
            ece, _ = expected_calibration_error(p, pooled["y"])
            per_bin = []
            for lo, hi in zip(edges[:-1], edges[1:]):
                mm = (pooled["n_points"] >= lo) & (pooled["n_points"] < hi)
                if mm.any():
                    per_bin.append({"lo": lo, "hi": hi, "n": int(mm.sum()),
                                    "mean_confidence": float(p[mm].max(1).mean()),
                                    "accuracy": float((models[key].classes_[p[mm].argmax(1)] == pooled["y"][mm]).mean()),
                                    "ece": expected_calibration_error(p[mm], pooled["y"][mm])[0]})
            calibration[key][nm] = {"ece": ece, "by_points": per_bin}

    # 5. 全自动流程 A 与 G（按种子重新生成含墙的扫描，并核对与冻结文件一致）
    s3 = load_json(fcfg["stage3_metrics"])["results"]["dbscan"]["tuning"]["best"]
    s5 = load_json(fcfg["stage5_metrics"])["results"]["dbscan"]["tuning"]["G best method per density"]
    setting_a = {"method": "dbscan", "eps": s3["eps"], "min_samples": s3["min_samples"], "z_scale": 1.0}
    settings = {t: [(0, setting_a), (1, s5[density_label(t)])] for t in thinnings}
    sys_res = _map(final_system_worker, [(s, main_cfg, frozen_path(frozen, s), settings, s3["plane_dist"], min_points,
                                          0.5) for s in seeds["test"]], args.workers)
    system = {}
    sys_correct = {}
    ring_key, base_key = fcfg["system"]["G_model"], fcfg["system"]["A_model"]
    for t in thinnings:
        table = sets["test"][density_label(t)]
        pos = {(int(a), int(b)): k for k, (a, b) in enumerate(zip(table["room_id"], table["object_id"]))}
        for tag, i, key, use_ring, cal in (("A", 0, base_key, False, False), ("G", 1, ring_key, True, True)):
            rows_ = [row for r in sys_res for row in r[(t, i)][0]]
            counts = [r[(t, i)][1] for r in sys_res]
            order = np.array([pos[(r[0], r[1])] for r in rows_])
            found = np.array([r[2] for r in rows_])
            ok = np.zeros(len(rows_), bool)
            conf = np.full(len(rows_), np.nan)
            if found.any():
                x = np.stack([np.r_[r[3], r[4]] if use_ring else r[3] for r in rows_ if r[2]])
                p = models[key].predict_proba(x)
                if cal:
                    p = calibrated(p, np.array([r[5] for r in rows_ if r[2]]), temps_by_key[key], edges)
                ok[found] = models[key].classes_[p.argmax(1)] == table["y"][order][found]
                conf[found] = p.max(1)
            c = np.zeros(len(table["y"]), bool)
            c[order] = ok
            sys_correct[(tag, t)] = (c, table["room_id"])
            f = found & np.isfinite(conf)
            ece = expected_calibration_error(np.c_[conf[f], 1 - conf[f]], np.where(ok[f], 0, 1))[0] if f.any() else None
            system.setdefault(tag, {})[density_label(t)] = {
                "found_rate": float(found.mean()), "pipeline_acc": float(ok.mean()),
                "spurious_per_room": float(np.mean([x["spurious_clusters"] for x in counts])), "ece_found": ece}
        c_g, rooms = sys_correct[("G", t)]
        system["G"][density_label(t)]["G_minus_A"] = paired_room_bootstrap(c_g, sys_correct[("A", t)][0], rooms, n_boot)

    # 6. 防作弊、可见率
    rf_size = make_random_forest(MODEL_SEED, 300).fit(trval["x_size"], trval["y"])
    rf_count = make_random_forest(MODEL_SEED, 300).fit(trval["n_points"][:, None], trval["y"])
    full = test_tabs[FULL]
    shortcut = {"size_only": summarize(full["y"], rf_size.predict(full["x_size"]), full["room_id"], n_boot),
                "point_count_only": summarize(full["y"], rf_count.predict(full["n_points"][:, None]), full["room_id"], n_boot)}
    visibility = {density_label(t): visibility_counts(test[t]["objects"], min_points) for t in thinnings}

    # 7. 图
    primary = fcfg["primary"]
    plot_confusion_matrix(full["y"], preds["test"][primary]["full"], classes, out / "confusion_test_full.png",
                          f"{'Dry run on dev' if dry else 'Final test'}: {label(primary)}, "
                          f"{len(seeds['test'])} rooms, full density")
    plot_accuracy_vs_points(
        {f"Test, {label(primary)}": res_models["test"][primary][POOLED]["by_points"],
         f"Test, {label(fcfg['secondary'])}": res_models["test"][fcfg["secondary"]][POOLED]["by_points"],
         f"Dev, {label(primary)}": res_models["dev"][primary][POOLED]["by_points"]},
        out / "acc_vs_points_test.png",
        f"{'Dry run on dev rooms' if dry else 'Final test'}: accuracy vs points per object "
        f"({len(seeds['test'])} rooms, 5 densities pooled)",
        {"target 90%": (50, np.inf, 0.90), "target 75%": (10, 20, 0.75)}, ci_keys=("boot_lo", "boot_hi"))
    plot_differences(forest_rows(comparisons[POOLED]), out / "comparisons_test.png",
                     f"{'Dry run' if dry else 'Final test'}: pre-registered paired comparisons "
                     f"({len(seeds['test'])} rooms, 5 densities pooled)\nroom bootstrap 95% CI; filled = significant after Holm")

    frozen_versions = sorted({str(load_frozen(frozen_path(frozen, s))["code_version"]) for s in seeds["test"][:20]})
    metrics = {
        "dry_run_on_dev": dry, "config": args.config, "preregistered": fcfg, "code_version": code_version(),
        "test_seed_span": [int(seeds["test"][0]), int(seeds["test"][-1]) + 1], "frozen_code_versions": frozen_versions,
        "params": params, "visibility_test": visibility, "models": res_models, "comparisons": comparisons,
        "calibration": calibration, "system": system, "shortcut_checks_test": shortcut,
        "runtime_s": round(time.time() - t0, 1),
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2, default=float, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: round(v[POOLED]["overall"]["acc"], 4) for k, v in res_models["test"].items()}, indent=2))
    return metrics


if __name__ == "__main__":
    main()
