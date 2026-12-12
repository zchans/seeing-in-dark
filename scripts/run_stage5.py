"""阶段 5：收尾前的补充实验（全部在 dev 上报告；调参、校准只用 train / val；**不读最终测试集**）。

实验（--only 可选其中几个）：
  ring         逐扫描线轮廓特征：梯度提升 48 维 vs 加轮廓特征（缺失值保留 / 填 0）vs 只用轮廓特征；
               随机森林 48 维 vs 加轮廓特征（填 0）；缺失模式本身的防作弊检查
  calibration  概率校准：train 训练、val 校准、dev 评估；不校准 / 温度缩放 / sigmoid / isotonic
  dbscan       稀疏扫描下的分组：多种 DBSCAN 变体，val 调参，dev 五个密度 + 挑战集评估
  geometric    RANSAC 式几何拟合参照（非 ML），dev 各点数档与梯度提升配对比较
  ring_extra   轮廓特征在训练分布之外：挑战集（冻结文件）、VLP-16 条件；完整密度的混淆矩阵对比

用法：python scripts/run_stage5.py --config configs/stage5.json [--only ring,calibration]
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator
from sklearn.metrics import log_loss

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from src.config import apply_condition, check_disjoint, data_seeds, load_config, repo_root  # noqa: E402
from src.challenge import CATEGORIES, challenge_seeds  # noqa: E402
from src.dataset import _map, cached_tables, code_version  # noqa: E402
from src.evaluate import paired_room_bootstrap, holm, plot_accuracy_by_condition  # noqa: E402
from src.geometric import SHAPES, _room_geometric_rows, classify  # noqa: E402
from src.pipeline import grouping_variants_worker  # noqa: E402
from src.evaluate import (accuracy_by_bin, bin_edges_from_config, expected_calibration_error,  # noqa: E402
                          multiclass_brier, plot_accuracy_vs_points, plot_differences, plot_reliability)
from src.models import make_model  # noqa: E402
from src.ring_features import (RING_FEATURES, align_ring, cached_ring_tables, ring_rows_from_record,  # noqa: E402
                               rows_to_ring_table)
from run_experiments import comparison_family, forest_rows, overall  # noqa: E402
from run_stage2 import FULL, MODEL_LABELS, MODEL_SEED, concat, density_label  # noqa: E402

POOLED = "pooled"


def load_json(path):
    p = Path(path)
    return json.loads((p if p.is_absolute() else repo_root() / p).read_text(encoding="utf-8"))


def stack_x(table, ring=None, mode="base"):
    """特征矩阵：base（48 维）、ring_nan / ring_zero（48 维 + 轮廓，缺失保留 / 填 0）、ring_only。"""
    if mode == "base":
        return table["x"]
    r = ring if mode != "ring_zero" else np.nan_to_num(ring, nan=0.0)
    if mode == "ring_only":
        return r
    return np.hstack([table["x"], r])


def eval_sets(dev_tables):
    sets = {density_label(t): tab for t, tab in dev_tables.items()}
    sets[POOLED] = concat(*dev_tables.values())
    return sets


def predict_all(model, dev_tables, dev_ring, mode):
    preds = {density_label(t): model.predict(stack_x(tab, None if dev_ring is None else dev_ring[t], mode))
             for t, tab in dev_tables.items()}
    preds[POOLED] = np.concatenate([preds[density_label(t)] for t in dev_tables])
    return preds


# ---- 5a 轮廓特征 -----------------------------------------------------------------

def run_ring(ctx, out):
    t0 = time.time()
    params, n_boot, edges = ctx["params"], ctx["n_boot"], ctx["edges"]
    dev_tables, sets = ctx["dev_tables"], ctx["sets"]
    tr_tab, tr_ring, dev_ring = ctx["trval_aug"], ctx["trval_ring"], ctx["dev_ring"]
    variants = {
        "gradient_boosting/base": ("gradient_boosting", "base"),
        "gradient_boosting/ring_nan": ("gradient_boosting", "ring_nan"),
        "gradient_boosting/ring_zero": ("gradient_boosting", "ring_zero"),
        "gradient_boosting/ring_only": ("gradient_boosting", "ring_only"),
        "random_forest/base": ("random_forest", "base"),
        "random_forest/ring_zero": ("random_forest", "ring_zero"),
    }
    preds = {}
    for key, (name, mode) in variants.items():
        model = make_model(name, MODEL_SEED, params[name]).fit(stack_x(tr_tab, tr_ring, mode), tr_tab["y"])
        preds[key] = predict_all(model, dev_tables, dev_ring, mode)
    set_names = list(sets)
    pairs = [("GB: + ring features (NaN kept) − base", "gradient_boosting/ring_nan", "gradient_boosting/base"),
             ("GB: + ring features (NaN → 0) − base", "gradient_boosting/ring_zero", "gradient_boosting/base"),
             ("GB: ring features only − base", "gradient_boosting/ring_only", "gradient_boosting/base"),
             ("RF: + ring features (NaN → 0) − base", "random_forest/ring_zero", "random_forest/base")]
    comp = comparison_family(pairs, preds, sets, n_boot, set_names)
    accs = {k: {s: overall(p[s], sets[s], n_boot) for s in set_names} for k, p in preds.items()}
    by_points = {k: accuracy_by_bin(sets[POOLED]["y"], p[POOLED], sets[POOLED]["n_points"], edges,
                                    sets[POOLED]["room_id"], n_boot) for k, p in preds.items()}
    # 防作弊：只看“哪些轮廓特征缺失”（反映线数）能猜对多少
    nan_tr = np.isnan(tr_ring).astype(np.float32)
    leak = make_model("gradient_boosting", MODEL_SEED, params["gradient_boosting"]).fit(nan_tr, tr_tab["y"])
    nan_dev = np.concatenate([np.isnan(dev_ring[t]).astype(np.float32) for t in dev_tables])
    leak_acc = overall(leak.predict(nan_dev), sets[POOLED], n_boot)

    plot_differences(
        [{"header": "Five densities pooled"}] + forest_rows(comp[POOLED])
        + [{"header": "1/4 of the scan lines"}] + forest_rows(comp["1/4 lines"]),
        out / "ring_features.png",
        f"Per-scan-line contour features: paired accuracy differences\n{ctx['n_dev']} dev rooms; "
        "room bootstrap 95% CI; filled = significant after Holm correction")
    plot_accuracy_vs_points(
        {"Gradient boosting, 48 features": by_points["gradient_boosting/base"],
         "+ contour features (NaN kept)": by_points["gradient_boosting/ring_nan"]},
        out / "ring_features_by_points.png",
        f"Accuracy vs points per object, with and without contour features\n"
        f"({ctx['n_dev']} dev rooms, 5 densities pooled, noise 2 cm)",
        {"target 90%": (50, np.inf, 0.90), "target 75%": (10, 20, 0.75)}, ci_keys=("boot_lo", "boot_hi"))
    return {"features": RING_FEATURES, "comparisons": comp, "accuracy": accs, "by_points": by_points,
            "nan_share_dev_pooled": dict(zip(RING_FEATURES, np.isnan(np.concatenate(
                [dev_ring[t] for t in dev_tables])).mean(0).round(4).tolist())),
            "leak_check_nan_pattern_only": leak_acc, "runtime_s": round(time.time() - t0, 1)}


def run_ring_extra(ctx, out, s5, cfg, cache, workers):
    """轮廓特征在训练分布之外：挑战集（按类别，只看目标）、VLP-16（σ = 3 cm，在其自己的房间上训练）。"""
    from sklearn.metrics import confusion_matrix
    from src.dataset import build_tables_from_frozen, load_frozen, frozen_path
    from src.evaluate import wilson_ci
    t0 = time.time()
    params, n_boot = ctx["params"], ctx["n_boot"]
    gb = lambda: make_model("gradient_boosting", MODEL_SEED, params["gradient_boosting"])  # noqa: E731
    base = gb().fit(ctx["trval_aug"]["x"], ctx["trval_aug"]["y"])
    ring = gb().fit(stack_x(ctx["trval_aug"], ctx["trval_ring"], "ring_nan"), ctx["trval_aug"]["y"])
    classes = cfg["objects"]["classes"]
    full = ctx["dev_tables"][FULL]
    cms = {"base": confusion_matrix(full["y"], base.predict(full["x"]), labels=list(range(len(classes)))).tolist(),
           "ring": confusion_matrix(full["y"], ring.predict(stack_x(full, ctx["dev_ring"][FULL], "ring_nan")),
                                    labels=list(range(len(classes)))).tolist()}
    # 挑战集：读冻结文件（manifest 给出类别与 role）
    s3 = load_json(s5["stage3_config"])
    ccfg = s3["challenge"]
    cdir = repo_root() / "data" / "challenge_frozen"
    challenge = {}
    if not (cdir / "manifest.json").exists():
        challenge = {"skipped": "data/challenge_frozen 不存在；先运行 scripts/generate_challenge.py"}
        ch_th = []
    else:
        manifest = {m["room_id"]: m for m in json.loads((cdir / "manifest.json").read_text())}
        ch_th = [tuple(t) for t in ccfg["thinnings"]]
    ch_seeds = challenge_seeds(ccfg)
    ch_tabs = build_tables_from_frozen(ch_seeds, cfg, cdir, ch_th, workers) if ch_th else {}
    ch_rows = {t: [] for t in ch_th}
    for sd in ch_seeds if ch_th else []:
        r = ring_rows_from_record(load_frozen(frozen_path(cdir, sd)), ch_th, cfg["features"]["min_points"])
        for t in ch_th:
            ch_rows[t] += r[t]
    for t in ch_th:
        tabl = ch_tabs[t]["table"]
        xr = align_ring(tabl, rows_to_ring_table(ch_rows[t]))
        pb, pr = base.predict(tabl["x"]), ring.predict(stack_x(tabl, xr, "ring_nan"))
        role = np.array([manifest[int(r)]["roles"][int(o)] for r, o in zip(tabl["room_id"], tabl["object_id"])])
        cat = np.array([manifest[int(r)]["category"] for r in tabl["room_id"]])
        res = {}
        for c in CATEGORIES:
            m = (cat == c) & (role == "target")
            kb, kr, n = int((pb[m] == tabl["y"][m]).sum()), int((pr[m] == tabl["y"][m]).sum()), int(m.sum())
            res[c] = {"n": n, "base_acc": kb / max(n, 1), "ring_acc": kr / max(n, 1),
                      "base_wilson95": list(wilson_ci(kb, n)), "ring_wilson95": list(wilson_ci(kr, n))}
        m = role == "target"
        res["all targets"] = {"n": int(m.sum()), "bootstrap_ring_minus_base": paired_room_bootstrap(
            pr[m] == tabl["y"][m], pb[m] == tabl["y"][m], tabl["room_id"][m], n_boot)}
        challenge[density_label(t)] = res
    # VLP-16：在该条件自己的训练 + 验证房间上训练（完整密度），dev 上评估
    vcfg = apply_condition(cfg, "vlp16")
    seeds = ctx["seeds"]
    vt = {s: cached_tables(f"vlp16_{s}", seeds[s], vcfg, [FULL], cache, workers)[FULL]["table"] for s in seeds}
    vr = {s: align_ring(vt[s], cached_ring_tables(f"vlp16_{s}", seeds[s], vcfg, [FULL], cache, workers)[FULL])
          for s in seeds}
    vtr = concat(vt["train"], vt["val"])
    vtr_ring = np.concatenate([vr["train"], vr["val"]])
    vb = gb().fit(vtr["x"], vtr["y"]).predict(vt["dev"]["x"])
    vrg = gb().fit(stack_x(vtr, vtr_ring, "ring_nan"), vtr["y"]).predict(stack_x(vt["dev"], vr["dev"], "ring_nan"))
    edges = ctx["edges"]
    vlp = {"base": overall(vb, vt["dev"], n_boot), "ring": overall(vrg, vt["dev"], n_boot),
           "ring_minus_base": paired_room_bootstrap(vrg == vt["dev"]["y"], vb == vt["dev"]["y"], vt["dev"]["room_id"], n_boot),
           "by_points_base": accuracy_by_bin(vt["dev"]["y"], vb, vt["dev"]["n_points"], edges, vt["dev"]["room_id"], n_boot),
           "by_points_ring": accuracy_by_bin(vt["dev"]["y"], vrg, vt["dev"]["n_points"], edges, vt["dev"]["room_id"], n_boot)}
    return {"confusion_full": cms, "classes": classes, "challenge": challenge, "vlp16": vlp,
            "runtime_s": round(time.time() - t0, 1)}


# ---- 5b 概率校准 -------------------------------------------------------------------

def _temperature(proba, y):
    """在校准集上找使负对数似然最小的温度 T：p ∝ p^(1/T)。"""
    logp = np.log(np.clip(proba, 1e-12, 1.0))

    def nll(t):
        z = logp / t
        z = z - z.max(1, keepdims=True)
        q = np.exp(z) / np.exp(z).sum(1, keepdims=True)
        return log_loss(y, q, labels=np.arange(proba.shape[1]))

    return float(minimize_scalar(nll, bounds=(0.05, 20.0), method="bounded").x)


def _apply_temperature(proba, t):
    z = np.log(np.clip(proba, 1e-12, 1.0)) / t
    z = z - z.max(1, keepdims=True)
    return np.exp(z) / np.exp(z).sum(1, keepdims=True)


def run_calibration(ctx, out):
    t0 = time.time()
    params, n_boot, edges = ctx["params"], ctx["n_boot"], ctx["edges"]
    tr = ctx["train_aug"]
    va = ctx["val_aug"]
    dev = ctx["sets"][POOLED]
    model = make_model("gradient_boosting", MODEL_SEED, params["gradient_boosting"]).fit(tr["x"], tr["y"])
    p_val, p_dev = model.predict_proba(va["x"]), model.predict_proba(dev["x"])
    temp = _temperature(p_val, va["y"])
    methods = {"uncalibrated": p_dev, "temperature": _apply_temperature(p_dev, temp)}
    # 按点数分档各拟合一个温度：机器人知道每个物体上有多少个点；点数只用来调整显示的置信度，不参与分类
    bins_ = list(zip(edges[:-1], edges[1:]))
    temp_by_bin, p_bin = {}, np.empty_like(p_dev)
    assigned = np.zeros(len(dev["y"]), bool)
    for lo, hi in bins_:
        mv = (va["n_points"] >= lo) & (va["n_points"] < hi)
        md = (dev["n_points"] >= lo) & (dev["n_points"] < hi)
        t_b = _temperature(p_val[mv], va["y"][mv]) if mv.sum() >= 50 else temp
        temp_by_bin[f"{int(lo)}+" if not np.isfinite(hi) else f"{int(lo)}-{int(hi) - 1}"] = t_b
        p_bin[md] = _apply_temperature(p_dev[md], t_b)
        assigned |= md
    p_bin[~assigned] = _apply_temperature(p_dev[~assigned], temp)
    methods["temperature by point count"] = p_bin
    for m in ("sigmoid", "isotonic"):
        cal = CalibratedClassifierCV(FrozenEstimator(model), method=m).fit(va["x"], va["y"])
        methods[m] = cal.predict_proba(dev["x"])
    res, rel = {}, {}
    bins = list(zip(edges[:-1], edges[1:]))
    for name, p in methods.items():
        ece, rows = expected_calibration_error(p, dev["y"])
        rel[name] = (ece, rows)
        per_bin = []
        for lo, hi in bins:
            m = (dev["n_points"] >= lo) & (dev["n_points"] < hi)
            if m.sum() == 0:
                continue
            e, _ = expected_calibration_error(p[m], dev["y"][m])
            per_bin.append({"lo": lo, "hi": hi, "n": int(m.sum()), "ece": e,
                            "mean_confidence": float(p[m].max(1).mean()),
                            "accuracy": float((p[m].argmax(1) == dev["y"][m]).mean())})
        res[name] = {"accuracy": float((p.argmax(1) == dev["y"]).mean()), "ece": ece,
                     "nll": float(log_loss(dev["y"], np.clip(p, 1e-12, 1), labels=np.arange(p.shape[1]))),
                     "brier": multiclass_brier(p, dev["y"]), "by_points": per_bin, "reliability": rows}
    plot_reliability({k.capitalize(): v for k, v in rel.items() if k != "sigmoid"}, out / "calibration_reliability.png",
                     f"Calibration of gradient boosting ({ctx['n_dev']} dev rooms, 5 densities pooled)\n"
                     "trained on training rooms, calibrated on validation rooms")
    return {"temperature": temp, "temperature_by_point_count": temp_by_bin, "methods": res,
            "note": "模型只用训练房间（稀疏增强）训练，校准器在验证房间上拟合；dev 只用于评估",
            "runtime_s": round(time.time() - t0, 1)}


# ---- 5c 稀疏扫描下的分组 ------------------------------------------------------------

def _grid(spec):
    """{"method": ..., 参数: [取值...]} -> 设置列表（笛卡尔积）。"""
    import itertools
    keys = [k for k in spec if k != "method"]
    return [{"method": spec["method"], **dict(zip(keys, v))} for v in itertools.product(*(spec[k] for k in keys))]


def _f1(rows_counts):
    gt = sum(c["gt_objects"] for _, c in rows_counts)
    cl = sum(c["clusters"] for _, c in rows_counts)
    fd = sum(sum(r[2] for r in rows) for rows, _ in rows_counts)
    rec, prec = fd / max(gt, 1), fd / max(cl, 1)
    return {"recall": rec, "precision": prec, "f1": 2 * rec * prec / max(rec + prec, 1e-12),
            "spurious_per_room": sum(c["spurious_clusters"] for _, c in rows_counts) / max(len(rows_counts), 1)}


def run_dbscan(ctx, out, s5, cfg, workers):
    t0 = time.time()
    dcfg = s5["grouping"]
    plane_dist = ctx["stage3_dbscan"]["plane_dist"]
    min_points, iou = cfg["features"]["min_points"], dcfg["iou_threshold"]
    densities = [tuple(t) for t in cfg["thinning"]]
    main_cfg = ctx["main_cfg"]
    base = {"method": "dbscan", "eps": ctx["stage3_dbscan"]["eps"], "min_samples": ctx["stage3_dbscan"]["min_samples"],
            "z_scale": 1.0}
    families = {name: _grid(spec) for name, spec in dcfg["families"].items()}
    settings = [base] + [st for f in families.values() for st in f]
    idx = {json.dumps(st, sort_keys=True): i for i, st in enumerate(settings)}
    by_density = {t: list(enumerate(settings)) for t in densities}
    tune_seeds = ctx["seeds"]["val"][:dcfg["tune_rooms"]]
    tuned = _map(grouping_variants_worker, [(s, main_cfg, None, by_density, plane_dist, min_points, iou, False)
                                            for s in tune_seeds], workers)
    score = lambda i, ts: _f1([r[(t, i)] for r in tuned for t in ts])  # noqa: E731
    chosen = {"A baseline (stage 3)": {t: 0 for t in densities}}
    tuning = {}
    for name, grid in families.items():
        ids = [idx[json.dumps(st, sort_keys=True)] for st in grid]
        scores = {i: score(i, densities) for i in ids}
        best = max(ids, key=lambda i: scores[i]["f1"])
        chosen[name] = {t: best for t in densities}
        tuning[name] = {"best": settings[best], "val": scores[best]}
        if name == dcfg["per_density_family"]:
            per = {t: max(ids, key=lambda i: score(i, [t])["f1"]) for t in densities}
            chosen[name + ", tuned per density"] = per
            tuning[name + ", tuned per density"] = {density_label(t): settings[per[t]] for t in densities}
    # G：每个密度在全部方法与参数中按验证集 F1 选最好的一组（机器人知道自己的扫描密度）
    all_ids = list(range(len(settings)))
    best_any = {t: max(all_ids, key=lambda i: score(i, [t])["f1"]) for t in densities}
    chosen["G best method per density"] = best_any
    tuning["G best method per density"] = {density_label(t): settings[best_any[t]] for t in densities}
    # dev：每种方法用选中的设置，找到的物体用梯度提升分类
    need = {t: sorted({c[t] for c in chosen.values()}) for t in densities}
    dev_by = {t: [(i, settings[i]) for i in need[t]] for t in densities}
    dev_res = _map(grouping_variants_worker, [(s, main_cfg, None, dev_by, plane_dist, min_points, iou, True)
                                              for s in ctx["seeds"]["dev"]], workers)
    model = ctx["gb_trval"]
    sets, n_boot = ctx["sets"], ctx["n_boot"]
    results, correct, system_rows = {}, {}, {}
    for name, ch in chosen.items():
        results[name] = {}
        for t in densities:
            rows = [row for r in dev_res for row in r[(t, ch[t])][0]]
            counts = [r[(t, ch[t])][1] for r in dev_res]
            table = sets[density_label(t)]
            pos = {(int(a), int(b)): k for k, (a, b) in enumerate(zip(table["room_id"], table["object_id"]))}
            order = np.array([pos[(r[0], r[1])] for r in rows])
            found = np.array([r[2] for r in rows])
            ok = np.zeros(len(rows), bool)
            if found.any():
                x = np.stack([r[3] for r in rows if r[2]])
                ok[found] = model.predict(x) == table["y"][order][found]
            if name == "G best method per density":
                system_rows[t] = (rows, order)
            c = np.zeros(len(table["y"]), bool)
            c[order] = ok
            correct[(name, t)] = c
            results[name][density_label(t)] = {
                "gt_objects": int(len(rows)), "found_rate": float(found.mean()),
                "spurious_per_room": float(np.mean([x["spurious_clusters"] for x in counts])),
                "pipeline_acc": float(ok.mean()), "setting": settings[ch[t]]}
    comparisons = {}
    for t in densities:
        table = sets[density_label(t)]
        rows_ = []
        for name in chosen:
            if name == "A baseline (stage 3)":
                continue
            b = paired_room_bootstrap(correct[(name, t)], correct[("A baseline (stage 3)", t)], table["room_id"], n_boot)
            rows_.append({"label": name, "bootstrap": b})
        for r, padj in zip(rows_, holm([r["bootstrap"]["p"] for r in rows_])):
            r["p_holm"] = padj
        comparisons[density_label(t)] = rows_
    # 挑战集：完整密度与 1/4 线下各方法的找到率
    s3 = load_json(s5["stage3_config"])
    ccfg = s3["challenge"]
    ch_dens = [(1, 1), (4, 1)]
    ch_by = {t: [(i, settings[i]) for i in sorted({c[t] for c in chosen.values()})] for t in ch_dens}
    ch_seeds = challenge_seeds(ccfg)
    if dcfg.get("challenge_rooms"):
        ch_seeds = ch_seeds[::max(1, len(ch_seeds) // dcfg["challenge_rooms"])][:dcfg["challenge_rooms"]]
    ch_res = _map(grouping_variants_worker, [(s, cfg, ccfg, ch_by, plane_dist, min_points, iou, False)
                                             for s in ch_seeds], workers)
    cat = {int(s): CATEGORIES[(int(s) - ccfg["seed_range"][0]) // ccfg["rooms_per_category"]] for s in ch_seeds}
    challenge = {}
    for name, ch in chosen.items():
        challenge[name] = {}
        for t in ch_dens:
            per_cat = {}
            for s, r in zip(ch_seeds, ch_res):
                rows, cnt = r[(t, ch[t])]
                d = per_cat.setdefault(cat[int(s)], [0, 0])
                d[0] += cnt["gt_objects"]
                d[1] += sum(x[2] for x in rows)
            challenge[name][density_label(t)] = {c: {"gt_objects": v[0], "found_rate": v[1] / max(v[0], 1)}
                                                 for c, v in per_cat.items()}
    plot_accuracy_by_condition(
        {name: [{"label": density_label(t), "n": results[name][density_label(t)]["gt_objects"],
                 "acc": results[name][density_label(t)]["pipeline_acc"],
                 "ci_lo": results[name][density_label(t)]["pipeline_acc"],
                 "ci_hi": results[name][density_label(t)]["pipeline_acc"]} for t in densities]
         for name in [n for n in chosen if n.startswith(("A ", "E ", "F ")) or "per density" in n]},
        out / "grouping_methods.png",
        f"Full pipeline without ground truth (grouping + gradient boosting), {ctx['n_dev']} dev rooms\n"
        "grouping parameters tuned on validation rooms", xlabel="Scan density")
    forest = []
    for t in [(1, 1), (4, 1), (1, 4)]:
        forest.append({"header": f"{density_label(t)}: each method − baseline"})
        forest += [{"label": r["label"], "diff": r["bootstrap"]["diff"], "ci_lo": r["bootstrap"]["ci_lo"],
                    "ci_hi": r["bootstrap"]["ci_hi"], "p_holm": r["p_holm"]} for r in comparisons[density_label(t)]]
    plot_differences(forest, out / "grouping_methods_diff.png",
                     f"Grouping methods: change in full-pipeline accuracy vs the stage-3 baseline\n"
                     f"{ctx['n_dev']} dev rooms; room bootstrap 95% CI; filled = significant after Holm correction")
    system = run_system(ctx, system_rows, correct, densities, out) if "ring_model" in ctx else None
    return {"tuning_rooms": int(len(tune_seeds)), "tuning": tuning, "dev": results, "comparisons": comparisons,
            "challenge_found_rate": challenge, "system": system, "runtime_s": round(time.time() - t0, 1)}


def run_system(ctx, system_rows, correct, densities, out):
    """完整系统：G 分组 + 梯度提升（48 维 + 轮廓特征）+ 按簇点数分档的温度校准。与阶段 3 的流程（A + 48 维）配对比较。"""
    sets, n_boot, edges = ctx["sets"], ctx["n_boot"], ctx["edges"]
    model, temps = ctx["ring_model"], ctx["ring_temps"]
    res, conf_all, ok_all = {}, [], []
    for t in densities:
        rows, order = system_rows[t]
        table = sets[density_label(t)]
        found = np.array([r[2] for r in rows])
        ok = np.zeros(len(rows), bool)
        conf = np.full(len(rows), np.nan)
        if found.any():
            x = np.stack([np.r_[r[3], r[4]] for r in rows if r[2]])
            ncl = np.array([r[5] for r in rows if r[2]])
            p = model.predict_proba(x)
            tb = np.array([temps[int(np.digitize(n, edges[1:-1]))] for n in ncl])
            z = np.log(np.clip(p, 1e-12, 1.0)) / tb[:, None]
            z -= z.max(1, keepdims=True)
            q = np.exp(z) / np.exp(z).sum(1, keepdims=True)
            pred = model.classes_[q.argmax(1)]
            ok[found] = pred == table["y"][order][found]
            conf[found] = q.max(1)
        c = np.zeros(len(table["y"]), bool)
        c[order] = ok
        b = paired_room_bootstrap(c, correct[("A baseline (stage 3)", t)], table["room_id"], n_boot)
        f = found & np.isfinite(conf)
        ece, _ = expected_calibration_error(np.c_[conf[f], 1 - conf[f]], np.where(ok[f], 0, 1)) if f.any() else (np.nan, None)
        res[density_label(t)] = {"found_rate": float(found.mean()), "pipeline_acc": float(ok.mean()),
                                 "acc_given_found": float(ok[found].mean()) if found.any() else float("nan"),
                                 "ece_found": float(ece), "mean_confidence_found": float(np.nanmean(conf[f])),
                                 "minus_stage3_pipeline": b}
        conf_all.append(conf[f]); ok_all.append(ok[f])
    conf_all, ok_all = np.concatenate(conf_all), np.concatenate(ok_all)
    ece, rows_ = expected_calibration_error(np.c_[conf_all, 1 - conf_all], np.where(ok_all, 0, 1))
    plot_reliability({"Full system (found objects, 5 densities)": (ece, rows_)}, out / "system_reliability.png",
                     "Full system without ground truth: is the displayed confidence honest?\n"
                     f"{ctx['n_dev']} dev rooms; grouping G + contour features + per-point-count temperature")
    return {"by_density": res, "ece_pooled_found": float(ece),
            "note": "温度由只用训练房间训练的同款模型在验证房间上拟合，再用于训练 + 验证房间训练的模型（近似）"}


# ---- 5d 几何拟合参照 -----------------------------------------------------------------

def _geometric_table(seeds, cfg, thinnings, workers):
    res = _map(_room_geometric_rows, [(s, cfg, thinnings) for s in seeds], workers)
    out = {}
    for t in thinnings:
        rows = [r for x in res for r in x[tuple(t)]]
        out[tuple(t)] = {(r[0], r[1]): (dict(zip(SHAPES, r[2])), r[3]) for r in rows}
    return out


def run_geometric(ctx, out, s5, workers):
    t0 = time.time()
    gcfg = s5["geometric"]
    thinnings = list(ctx["dev_tables"])
    main_cfg = ctx["main_cfg"]
    val_seeds = ctx["seeds"]["val"][:gcfg["tune_rooms"]]
    val_fit = _geometric_table(val_seeds, main_cfg, thinnings, workers)
    classes = main_cfg["objects"]["classes"]
    to_class = np.array([classes.index(s) for s in SHAPES])   # SHAPES 下标 -> 类别号

    def predict(fits, table):
        keys = zip(table["room_id"].tolist(), table["object_id"].tolist())
        return lambda pen: np.array([to_class[classify({**fits[k][0], "n": fits[k][1]}, pen)] for k in keys])

    val_tabs = ctx["val_tables_by_density"]
    tune = {}
    for pen in gcfg["penalties"]:
        ys, ps = [], []
        for t in thinnings:
            tab = val_tabs[t]
            m = np.isin(tab["room_id"], val_seeds)
            sub = {k: v[m] for k, v in tab.items()}
            ys.append(sub["y"])
            ps.append(predict(val_fit[t], sub)(pen))
        tune[pen] = float((np.concatenate(ps) == np.concatenate(ys)).mean())
    pen = max(gcfg["penalties"], key=lambda q: tune[q])
    dev_fit = _geometric_table(ctx["seeds"]["dev"], main_cfg, thinnings, workers)
    preds = {density_label(t): predict(dev_fit[t], ctx["dev_tables"][t])(pen) for t in thinnings}
    preds[POOLED] = np.concatenate([preds[density_label(t)] for t in thinnings])
    gb = predict_all(ctx["gb_trval"], ctx["dev_tables"], None, "base")
    sets, n_boot, edges = ctx["sets"], ctx["n_boot"], ctx["edges"]
    comp = comparison_family([("Gradient boosting − geometric fitting", "gb", "geo")], {"gb": gb, "geo": preds},
                             sets, n_boot, list(sets))
    acc = {s: overall(preds[s], sets[s], n_boot) for s in sets}
    by_points = {"Gradient boosting": accuracy_by_bin(sets[POOLED]["y"], gb[POOLED], sets[POOLED]["n_points"], edges,
                                                      sets[POOLED]["room_id"], n_boot),
                 "Geometric fitting (no learning)": accuracy_by_bin(sets[POOLED]["y"], preds[POOLED],
                                                                     sets[POOLED]["n_points"], edges,
                                                                     sets[POOLED]["room_id"], n_boot)}
    plot_accuracy_vs_points(by_points, out / "geometric_vs_ml.png",
                            f"Why learning? Gradient boosting vs fitting five shapes directly\n"
                            f"({ctx['n_dev']} dev rooms, 5 densities pooled, noise 2 cm)",
                            {"target 90%": (50, np.inf, 0.90), "target 75%": (10, 20, 0.75)},
                            ci_keys=("boot_lo", "boot_hi"))
    from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(sets["full"]["y"], preds["full"], labels=list(range(len(classes))))
    return {"penalty_tuning_val": tune, "penalty": pen, "tune_rooms": int(len(val_seeds)), "accuracy": acc,
            "comparisons": comp, "by_points": by_points, "confusion_full": cm.tolist(),
            "runtime_s": round(time.time() - t0, 1)}


# ---- 主程序 -------------------------------------------------------------------------

def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/stage5.json")
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    ap.add_argument("--out", default=None)
    ap.add_argument("--cache", default=None)
    ap.add_argument("--only", default=None)
    args = ap.parse_args(argv)
    s5 = load_json(args.config)
    base = Path(s5["base_config"])
    cfg = load_config(base if base.is_absolute() else repo_root() / base)
    params = {n: b["params"] for n, b in load_json(s5["stage2_metrics"])["tuning"]["best"].items()}
    only = set(args.only.split(",")) if args.only else None
    run = lambda n: only is None or n in only  # noqa: E731
    out = Path(args.out) if args.out else repo_root() / "results" / "stage5"
    out.mkdir(parents=True, exist_ok=True)
    cache = Path(args.cache) if args.cache else repo_root() / "data" / "features"
    t0 = time.time()

    seeds = {s: data_seeds(cfg, s) for s in ("train", "val", "dev")}
    check_disjoint(**seeds, final_test=data_seeds(cfg, "test"))
    main_cfg = apply_condition(cfg, "main")
    thinnings = [tuple(t) for t in cfg["thinning"]]
    tables = {s: cached_tables(f"main_{s}", seeds[s], main_cfg, thinnings, cache, args.workers) for s in seeds}
    tab = lambda s, t: tables[s][t]["table"]  # noqa: E731
    dev_tables = {t: tab("dev", t) for t in thinnings}
    ctx = {"params": params, "n_boot": cfg["eval"]["n_boot"], "edges": bin_edges_from_config(cfg["eval"]["bin_edges"]),
           "dev_tables": dev_tables, "sets": eval_sets(dev_tables), "n_dev": len(seeds["dev"]),
           "train_aug": concat(*(tab("train", t) for t in thinnings)),
           "val_aug": concat(*(tab("val", t) for t in thinnings)),
           "trval_aug": concat(*(tab(s, t) for s in ("train", "val") for t in thinnings))}
    results, timings = {}, {"data": round(time.time() - t0, 1)}

    if run("ring") or run("ring_extra"):
        t1 = time.time()
        rings = {s: cached_ring_tables(f"main_{s}", seeds[s], main_cfg, thinnings, cache, args.workers) for s in seeds}
        ctx["trval_ring"] = np.concatenate([align_ring(tab(s, t), rings[s][t]) for s in ("train", "val") for t in thinnings])
        ctx["dev_ring"] = {t: align_ring(tab("dev", t), rings["dev"][t]) for t in thinnings}
        timings["ring_data"] = round(time.time() - t1, 1)
        ctx["seeds"] = seeds
    if run("ring"):
        results["ring"] = run_ring(ctx, out)
    if run("ring_extra"):
        results["ring_extra"] = run_ring_extra(ctx, out, s5, cfg, cache, args.workers)
    if run("calibration"):
        results["calibration"] = run_calibration(ctx, out)
    if run("dbscan") or run("geometric"):
        ctx["main_cfg"] = main_cfg
        ctx["seeds"] = seeds
        ctx["gb_trval"] = make_model("gradient_boosting", MODEL_SEED, params["gradient_boosting"]).fit(
            ctx["trval_aug"]["x"], ctx["trval_aug"]["y"])
        ctx["stage3_dbscan"] = load_json(s5["stage3_metrics"])["results"]["dbscan"]["tuning"]["best"]
        ctx["val_tables_by_density"] = {t: tab("val", t) for t in thinnings}
    if run("dbscan"):
        if "trval_ring" not in ctx:
            rings = {s: cached_ring_tables(f"main_{s}", seeds[s], main_cfg, thinnings, cache, args.workers) for s in seeds}
            ctx["trval_ring"] = np.concatenate([align_ring(tab(s, t), rings[s][t]) for s in ("train", "val") for t in thinnings])
        gbm = lambda: make_model("gradient_boosting", MODEL_SEED, params["gradient_boosting"])  # noqa: E731
        ctx["ring_model"] = gbm().fit(stack_x(ctx["trval_aug"], ctx["trval_ring"], "ring_nan"), ctx["trval_aug"]["y"])
        n_tr = len(ctx["train_aug"]["y"])
        tr_only = gbm().fit(stack_x(ctx["train_aug"], ctx["trval_ring"][:n_tr], "ring_nan"), ctx["train_aug"]["y"])
        p_val = tr_only.predict_proba(stack_x(ctx["val_aug"], ctx["trval_ring"][n_tr:], "ring_nan"))
        e = ctx["edges"]
        idx_bin = np.digitize(ctx["val_aug"]["n_points"], e[1:-1])
        t_all = _temperature(p_val, ctx["val_aug"]["y"])
        ctx["ring_temps"] = {b: (_temperature(p_val[idx_bin == b], ctx["val_aug"]["y"][idx_bin == b])
                                 if (idx_bin == b).sum() >= 50 else t_all) for b in range(len(e) - 1)}
        results["dbscan"] = run_dbscan(ctx, out, s5, cfg, args.workers)
    if run("geometric"):
        results["geometric"] = run_geometric(ctx, out, s5, args.workers)

    metrics_path = out / "metrics.json"
    previous = json.loads(metrics_path.read_text()) if (only and metrics_path.exists()) else {}
    merged = {**previous.get("results", {}), **results}
    metrics = {"config": args.config, "code_version": code_version(),
               "evaluation_rooms": "dev (val seed range); final test set not used",
               "rooms": {k: len(v) for k, v in seeds.items()}, "params": params, "results": merged,
               "runtime_s": {**previous.get("runtime_s", {}), **timings, "total_last_run": round(time.time() - t0, 1)},
               "code_version_by_experiment": {**previous.get("code_version_by_experiment", {}),
                                              **{k: code_version() for k in results}}}
    metrics_path.write_text(json.dumps(metrics, indent=2, default=float, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(metrics["runtime_s"], indent=2))
    return metrics


if __name__ == "__main__":
    main()
