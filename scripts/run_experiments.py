"""阶段 3：设计决策的显著性比较、成对的密度分析、遮挡分析。

全部在 dev 房间（main 条件：HDL-32E，σ = 2 cm）上评估；**不生成、不读取最终测试集**。
特征表与阶段 2 共用缓存（data/features/），超参取自阶段 2 的 metrics.json（验证集上选出），本脚本不再调参。

比较方式（每个比较都是同一批 dev 物体上的两组预测）：
- 主要：按房间配对 bootstrap 的准确率差、95% 区间和双侧 p 值（同一房间的物体不独立）；
- 补充：精确 McNemar 检验（假设物体独立；五个密度合并时同一物体出现多次，不做 McNemar）；
- 同一实验、同一评估集内的多次比较用 Holm 校正。

实验：
1. models        四个模型两两比较（稀疏增强训练）
2. augmentation  稀疏增强 vs 只用完整密度训练（每个模型）
3. noise         带噪训练 vs 无噪训练，测试都是带噪（完整密度，两者都不做稀疏增强）
4. ablation      特征组逐一去掉；另加入点数、到扫描器距离（禁用于主实验的两个量）
5. train_size    训练房间数的学习曲线（稀疏增强），最大规模对一半规模
6. density_pairs 同一物体在完整密度与各抽稀密度下的对错变化
7. occlusion     遮挡比例 o = 1 - n_scene / n_alone 分箱的准确率与可见率；
                 另按点数分层：被遮挡（o >= 阈值）对未遮挡、点数构成相同时的准确率差（直接标准化）
8. challenge     挑战测试集（50 个手工设计的困难房间，冻结文件），按类别报告可见率与准确率
9. dbscan        不用真值的分组（RANSAC 去边界平面 + DBSCAN；平面阈值、eps、min_samples 在验证房间上
                 按“找到率与簇精度的 F1”选）对真值分组：
                 dev 上同一批物体的配对比较，以及挑战房间各类别的找到率

用法：python scripts/run_experiments.py --config configs/stage3.json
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
from src.challenge import CATEGORIES, challenge_seeds  # noqa: E402
from src.dataset import _map, build_tables_from_frozen, cached_tables, code_version, visibility_counts  # noqa: E402
from src.evaluate import (accuracy_by_bin, bin_edges_from_config, holm, mcnemar_exact,  # noqa: E402
                          paired_room_bootstrap, plot_accuracy_by_condition, plot_accuracy_vs_points,
                          plot_differences, plot_learning_curve, room_bootstrap_ci,
                          standardized_difference, wilson_ci)
from src.features import feature_groups  # noqa: E402
from src.models import make_model  # noqa: E402
from src.pipeline import dbscan_rooms_worker  # noqa: E402
from run_stage2 import FULL, MODEL_LABELS, MODEL_SEED, concat, density_label, summarize  # noqa: E402
from generate_challenge import freeze_challenge  # noqa: E402

POOLED = "pooled"


# ---- 小工具 ------------------------------------------------------------------

def columns(table, keep=None, extra=()):
    """特征矩阵：保留 keep 列（None 为全部），再在右侧拼接 extra 中的标量列（如 n_points）。"""
    x = table["x"] if keep is None else table["x"][:, keep]
    if extra:
        x = np.hstack([x] + [np.asarray(table[e], np.float32)[:, None] for e in extra])
    return x


def fit(name, params, table, keep=None, extra=()):
    return make_model(name, MODEL_SEED, params).fit(columns(table, keep, extra), table["y"])


def predict_sets(model, dev_tables, keep=None, extra=()):
    """各密度及五个密度合并后的预测：{密度标签 | "pooled": 预测}。"""
    preds = {density_label(t): model.predict(columns(tab, keep, extra)) for t, tab in dev_tables.items()}
    preds[POOLED] = np.concatenate([preds[density_label(t)] for t in dev_tables])
    return preds


def eval_sets(dev_tables):
    """与 predict_sets 对应的真值表：{密度标签 | "pooled": 表}。"""
    sets = {density_label(t): tab for t, tab in dev_tables.items()}
    sets[POOLED] = concat(*dev_tables.values())
    return sets


def compare(pred_a, pred_b, table, n_boot):
    """同一批物体上 A 与 B 的配对比较。"""
    ca, cb = pred_a == table["y"], pred_b == table["y"]
    return {"acc_a": float(ca.mean()), "acc_b": float(cb.mean()),
            "bootstrap": paired_room_bootstrap(ca, cb, table["room_id"], n_boot),
            "mcnemar": mcnemar_exact(ca, cb)}


def comparison_family(pairs, preds, sets, n_boot, set_names):
    """pairs：[(标签, A 的键, B 的键)]；preds[键][评估集] 为预测。

    每个评估集内对全部 pairs 做 Holm 校正；合并评估集里同一物体出现多次，McNemar 不适用，置为 None。
    """
    out = {}
    for s in set_names:
        rows = [{"label": lab, "a": a, "b": b, **compare(preds[a][s], preds[b][s], sets[s], n_boot)}
                for lab, a, b in pairs]
        for r, p in zip(rows, holm([r["bootstrap"]["p"] for r in rows])):
            r["p_holm"] = p
        if s == POOLED:
            for r in rows:
                r["mcnemar"] = None
        else:
            for r, p in zip(rows, holm([r["mcnemar"]["p"] for r in rows])):
                r["mcnemar"]["p_holm"] = p
        out[s] = rows
    return out


def forest_rows(rows, label_fn=lambda r: r["label"]):
    return [{"label": label_fn(r), "diff": r["bootstrap"]["diff"], "ci_lo": r["bootstrap"]["ci_lo"],
             "ci_hi": r["bootstrap"]["ci_hi"], "p_holm": r["p_holm"]} for r in rows]


def overall(pred, table, n_boot):
    return summarize(table["y"], pred, table["room_id"], n_boot)


# ---- 实验 6、7 ---------------------------------------------------------------

def density_pairs(preds, dev_tables, n_boot):
    """同一物体在完整密度与某个抽稀密度下都参与分类时的 2x2 对错计数，以及抽稀后点数不足而退出的物体数。"""
    full = dev_tables[FULL]
    key = lambda tab: tab["room_id"].astype(np.int64) * 100 + tab["object_id"]  # noqa: E731
    full_key = key(full)
    full_correct = preds["full"] == full["y"]
    out = {}
    for t, tab in dev_tables.items():
        if t == FULL:
            continue
        lab = density_label(t)
        k = key(tab)
        pos = {v: i for i, v in enumerate(full_key)}
        idx_full = np.array([pos[v] for v in k])
        cf, ct = full_correct[idx_full], preds[lab] == tab["y"]
        out[lab] = {
            "matched": int(len(k)),
            "dropped_below_min_points": int(len(full_key) - len(k)),
            "both_correct": int((cf & ct).sum()), "full_only_correct": int((cf & ~ct).sum()),
            "thinned_only_correct": int((~cf & ct).sum()), "both_wrong": int((~cf & ~ct).sum()),
            "bootstrap_full_minus_thinned": paired_room_bootstrap(cf, ct, tab["room_id"], n_boot),
            "mcnemar": mcnemar_exact(cf, ct),
        }
    return out


def occlusion_table(dev_objects, dev_table, preds, edges, min_points, n_boot):
    """按遮挡比例 o = 1 - n_scene / n_alone 分箱（只含单独存在时能被打到的物体，即排除视场盲区）。

    每箱给出全部物体数、参与分类的比例、各模型的准确率（按房间 bootstrap 区间）。
    最后一箱含 o = 1（完全被遮挡），这些物体不参与分类，只计入可见率。
    """
    n, n_alone = dev_objects["n_points"].astype(float), dev_objects["n_alone"].astype(float)
    seen = n_alone > 0
    o_all = np.clip(1.0 - n[seen] / n_alone[seen], 0.0, 1.0)
    classified_all = n[seen] >= min_points
    o_tab = np.clip(1.0 - dev_table["n_points"] / np.maximum(dev_table["n_alone"], 1), 0.0, 1.0)
    rows = []
    for i, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
        last = i == len(edges) - 2
        in_all = (o_all >= lo) & ((o_all <= hi) if last else (o_all < hi))
        in_tab = (o_tab >= lo) & ((o_tab <= hi) if last else (o_tab < hi))
        row = {"lo": lo, "hi": hi, "objects": int(in_all.sum()), "classified": int((in_all & classified_all).sum()),
               "fully_occluded": int((in_all & (o_all >= 1.0)).sum()), "models": {}}
        for name, p in preds.items():
            c = p[in_tab] == dev_table["y"][in_tab]
            k, m = int(c.sum()), int(len(c))
            lo_b, hi_b = room_bootstrap_ci(c, dev_table["room_id"][in_tab], n_boot)
            row["models"][name] = {"n": m, "acc": k / m if m else float("nan"), "boot_lo": lo_b, "boot_hi": hi_b,
                                   "wilson95": list(wilson_ci(k, m))}
        rows.append(row)
    return {"n_seen": int(seen.sum()), "n_blind_spot": int((~seen).sum()),
            "share_unoccluded": float((o_all < edges[1]).mean()), "bins": rows}


# ---- 主程序 -------------------------------------------------------------------

def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/stage3.json")
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    ap.add_argument("--out", default=None, help="结果目录，默认 results/stage3")
    ap.add_argument("--cache", default=None, help="特征表缓存目录，默认 data/features")
    ap.add_argument("--only", default=None, help="逗号分隔，只跑这些实验（调试用）")
    ap.add_argument("--challenge-dir", default=None, help="挑战集冻结目录，默认 data/challenge_frozen")
    args = ap.parse_args(argv)
    root = repo_root()
    with open(root / args.config if not Path(args.config).is_absolute() else args.config) as f:
        s3 = json.load(f)
    base_path = Path(s3["base_config"])
    cfg = load_config(base_path if base_path.is_absolute() else root / base_path)
    metrics_path = Path(s3["stage2_metrics"])
    with open(metrics_path if metrics_path.is_absolute() else root / metrics_path) as f:
        stage2 = json.load(f)
    params = {name: b["params"] for name, b in stage2["tuning"]["best"].items()}
    only = set(args.only.split(",")) if args.only else None
    run = lambda name: only is None or name in only  # noqa: E731
    n_boot = cfg["eval"]["n_boot"]
    min_points = cfg["features"]["min_points"]
    thinnings = [tuple(t) for t in cfg["thinning"]]
    out = Path(args.out) if args.out else root / "results" / "stage3"
    out.mkdir(parents=True, exist_ok=True)
    cache = Path(args.cache) if args.cache else root / "data" / "features"
    t0 = time.time()
    timings = {}

    # 数据：与阶段 2 相同的缓存键，命中阶段 2 生成的特征表
    seeds = {s: data_seeds(cfg, s) for s in ("train", "val", "dev")}
    check_disjoint(**seeds, final_test=data_seeds(cfg, "test"))
    conds = {name: apply_condition(cfg, name) for name in ("main", "clean")}
    tables = {}
    for cond, ccfg in conds.items():
        for split in seeds:
            need = thinnings if cond == "main" else [FULL]
            tables[cond, split] = cached_tables(f"{cond}_{split}", seeds[split], ccfg, need, cache, args.workers)
    tab = lambda cond, split, t=FULL: tables[cond, split][t]["table"]  # noqa: E731
    dev_tables = {t: tab("main", "dev", t) for t in thinnings}
    sets = eval_sets(dev_tables)
    set_names = list(sets)
    trval_full = concat(tab("main", "train"), tab("main", "val"))
    trval_aug = concat(*(tab("main", s, t) for s in ("train", "val") for t in thinnings))
    trval_clean = concat(tab("clean", "train"), tab("clean", "val"))
    timings["data"] = round(time.time() - t0, 1)
    results = {}

    # 基础模型：四个模型 x 两种训练方式（实验 1、2、4、5、6、7 共用）
    t1 = time.time()
    base = {"augmented": {n: fit(n, p, trval_aug) for n, p in params.items()},
            "full_only": {n: fit(n, p, trval_full) for n, p in params.items()}}
    preds = {f"{regime}/{n}": predict_sets(m, dev_tables) for regime, ms in base.items() for n, m in ms.items()}
    timings["base_models"] = round(time.time() - t1, 1)
    main_regime = s3["main_regime"]
    names = list(params)
    accs = {key: {s: overall(p[s], sets[s], n_boot) for s in set_names} for key, p in preds.items()}
    results["accuracy"] = accs

    # 1. 模型族两两比较
    if run("models"):
        pairs = [(f"{MODEL_LABELS[b]} − {MODEL_LABELS[a]}", f"{main_regime}/{b}", f"{main_regime}/{a}")
                 for i, a in enumerate(names) for b in names[i + 1:]]
        results["models"] = comparison_family(pairs, preds, sets, n_boot, set_names)

    # 2. 稀疏增强
    if run("augmentation"):
        pairs = [(f"{MODEL_LABELS[n]}: augmented − full-only", f"augmented/{n}", f"full_only/{n}") for n in names]
        results["augmentation"] = comparison_family(pairs, preds, sets, n_boot, set_names)

    # 3. 训练噪声（完整密度，不做稀疏增强）
    if run("noise"):
        t1 = time.time()
        noisy_set = {"full": sets["full"]}
        npreds = {}
        for n, p in params.items():
            npreds[f"noisy/{n}"] = {"full": base["full_only"][n].predict(sets["full"]["x"])}
            npreds[f"clean/{n}"] = {"full": fit(n, p, trval_clean).predict(sets["full"]["x"])}
        pairs = [(f"{MODEL_LABELS[n]}: noisy − clean training", f"noisy/{n}", f"clean/{n}") for n in names]
        results["noise"] = comparison_family(pairs, npreds, noisy_set, n_boot, ["full"])
        results["noise_accuracy"] = {k: overall(v["full"], sets["full"], n_boot) for k, v in npreds.items()}
        timings["noise"] = round(time.time() - t1, 1)

    # 4. 特征组消融（稀疏增强训练）
    if run("ablation"):
        t1 = time.time()
        groups = feature_groups()
        all_cols = list(range(sum(len(v) for v in groups.values())))
        extras = s3["ablation_extra_features"]
        variants = {f"− {g}": ([c for c in all_cols if c not in idx], ()) for g, idx in groups.items()}
        variants.update({f"+ {e}": (None, (e,)) for e in extras})
        if len(extras) > 1:
            variants["+ " + " + ".join(extras)] = (None, tuple(extras))
        abl, abl_acc = {}, {}
        for n in s3["ablation_models"]:
            vpreds = {"all": preds[f"{main_regime}/{n}"]}
            for v, (keep, extra) in variants.items():
                vpreds[v] = predict_sets(fit(n, params[n], trval_aug, keep, extra), dev_tables, keep, extra)
            pairs = [(v, v, "all") for v in variants]
            abl[n] = comparison_family(pairs, vpreds, sets, n_boot, set_names)
            abl_acc[n] = {v: {s: overall(p[s], sets[s], n_boot) for s in ("full", "1/4 lines", POOLED)}
                          for v, p in vpreds.items()}
        results["ablation"], results["ablation_accuracy"] = abl, abl_acc
        timings["ablation"] = round(time.time() - t1, 1)

    # 5. 训练集大小（稀疏增强；房间子集嵌套）
    if run("train_size"):
        t1 = time.time()
        rooms = np.concatenate([seeds["train"], seeds["val"]])
        order = np.random.default_rng(s3["train_size_subset_seed"]).permutation(rooms)
        sizes = [int(n) for n in s3["train_room_sizes"] if n <= len(rooms)]
        edges = bin_edges_from_config(cfg["eval"]["bin_edges"])
        curve, spreds = {}, {}
        for size in sizes:
            sub = np.isin(trval_aug["room_id"], order[:size])
            sub_tab = {k: v[sub] for k, v in trval_aug.items()}
            for n, p in params.items():
                pr = predict_sets(fit(n, p, sub_tab), dev_tables) if size < len(rooms) else preds[f"{main_regime}/{n}"]
                spreds[f"{size}/{n}"] = pr
                curve.setdefault(n, []).append({
                    "rooms": size, "train_objects": int(sub.sum()),
                    "pooled": overall(pr[POOLED], sets[POOLED], n_boot),
                    "full": overall(pr["full"], sets["full"], n_boot),
                    "pooled_by_points": accuracy_by_bin(sets[POOLED]["y"], pr[POOLED], sets[POOLED]["n_points"], edges,
                                                        sets[POOLED]["room_id"], n_boot)})
        half = max(s for s in sizes if s <= sizes[-1] // 2) if any(s <= sizes[-1] // 2 for s in sizes) else sizes[0]
        pairs = [(f"{MODEL_LABELS[n]}: {sizes[-1]} − {half} rooms", f"{sizes[-1]}/{n}", f"{half}/{n}") for n in names]
        results["train_size"] = {"curve": curve, "largest_vs_half": comparison_family(pairs, spreds, sets, n_boot,
                                                                                     ["full", POOLED])}
        timings["train_size"] = round(time.time() - t1, 1)
        plot_learning_curve(
            {MODEL_LABELS[n]: [{"x": r["rooms"], "acc": r["pooled"]["acc"], "ci_lo": r["pooled"]["room_boot95"][0],
                                "ci_hi": r["pooled"]["room_boot95"][1]} for r in rs] for n, rs in curve.items()},
            out / "learning_curve.png",
            f"Accuracy vs training rooms ({len(seeds['dev'])} dev rooms, 5 scan densities pooled, noise 2 cm)")
        sparse = [i for i, b in enumerate(edges[:-1]) if b >= 10][:2]
        for i in sparse:
            lo, hi = int(edges[i]), int(edges[i + 1])
            plot_learning_curve(
                {MODEL_LABELS[n]: [{"x": r["rooms"], "acc": r["pooled_by_points"][i]["acc"],
                                    "ci_lo": r["pooled_by_points"][i]["boot_lo"],
                                    "ci_hi": r["pooled_by_points"][i]["boot_hi"]} for r in rs]
                 for n, rs in curve.items()},
                out / f"learning_curve_points_{lo}_{hi}.png",
                f"Accuracy vs training rooms, objects with {lo}–{hi - 1} points "
                f"(n = {curve[names[0]][0]['pooled_by_points'][i]['n']}, pooled densities)")

    # 6. 成对的密度分析
    if run("density_pairs"):
        results["density_pairs"] = {n: density_pairs(preds[f"{main_regime}/{n}"], dev_tables, n_boot) for n in names}

    # 7. 遮挡
    if run("occlusion"):
        edges = [float(e) for e in s3["occlusion_edges"]]
        occ = occlusion_table(tables["main", "dev"][FULL]["objects"], sets["full"],
                              {n: preds[f"{main_regime}/{n}"]["full"] for n in names}, edges, min_points, n_boot)
        results["occlusion"] = occ
        lab = lambda r: f"{r['lo']:.0%}–{r['hi']:.0%}"  # noqa: E731
        plot_accuracy_by_condition(
            {MODEL_LABELS[n]: [{"label": lab(r), "n": r["models"][n]["n"], "acc": r["models"][n]["acc"],
                                "ci_lo": r["models"][n]["boot_lo"], "ci_hi": r["models"][n]["boot_hi"]}
                               for r in occ["bins"] if r["models"][n]["n"] > 0] for n in names},
            out / "acc_vs_occlusion.png",
            f"Accuracy vs occlusion ({len(seeds['dev'])} dev rooms, full density, noise 2 cm)\n"
            "occlusion = 1 − points in the room / points if the object were alone",
            xlabel="Occlusion of the object")

        # 按点数分层：遮挡与点数相关（被遮挡的物体点也少），比较点数构成相同时的准确率
        thr = float(s3["occluded_if_at_least"])
        pedges = bin_edges_from_config(cfg["eval"]["bin_edges"])
        ref = s3["reference_model"]
        strat = {}
        for sname in ("full", POOLED):
            t = sets[sname]
            o = np.clip(1.0 - t["n_points"] / np.maximum(t["n_alone"], 1), 0.0, 1.0)
            occluded = o >= thr
            stratum = np.digitize(t["n_points"], pedges[1:-1])
            rows = {n: standardized_difference(preds[f"{main_regime}/{n}"][sname] == t["y"], occluded, stratum,
                                               t["room_id"], n_boot) for n in names}
            for n, padj in zip(names, holm([rows[n]["p"] for n in names])):
                rows[n]["p_holm"] = padj
            strat[sname] = rows
            if sname == POOLED:
                c_ = preds[f"{main_regime}/{ref}"][sname]
                plot_accuracy_vs_points(
                    {f"occlusion < {thr:.0%} (n = {int((~occluded).sum())})":
                         accuracy_by_bin(t["y"][~occluded], c_[~occluded], t["n_points"][~occluded], pedges,
                                         t["room_id"][~occluded], n_boot),
                     f"occlusion ≥ {thr:.0%} (n = {int(occluded.sum())})":
                         accuracy_by_bin(t["y"][occluded], c_[occluded], t["n_points"][occluded], pedges,
                                         t["room_id"][occluded], n_boot)},
                    out / "acc_vs_points_by_occlusion.png",
                    f"{MODEL_LABELS[ref]}: occluded vs unoccluded objects at the same point count\n"
                    f"({len(seeds['dev'])} dev rooms, 5 densities pooled; x-axis n = unoccluded objects)",
                    ci_keys=("boot_lo", "boot_hi"))
        results["occlusion"]["points_stratified"] = {"occluded_if_at_least": thr, "point_edges": pedges, **strat}

    # 8. 挑战测试集（冻结文件；已存在的文件不覆盖）
    if run("challenge"):
        t1 = time.time()
        ccfg = s3["challenge"]
        cdir = Path(args.challenge_dir) if args.challenge_dir else root / "data" / "challenge_frozen"
        manifest = {m["room_id"]: m for m in freeze_challenge(cfg, ccfg, cdir, args.workers)}
        ch_thin = [tuple(t) for t in ccfg["thinnings"]]
        ch_tables = build_tables_from_frozen(challenge_seeds(ccfg), cfg, cdir, ch_thin, args.workers)
        meta = lambda t, field: np.array([manifest[int(r)][field][int(o)]  # noqa: E731
                                          for r, o in zip(t["room_id"], t["object_id"])], dtype=object)
        cat_of = lambda t: np.array([manifest[int(r)]["category"] for r in t["room_id"]])  # noqa: E731
        ch_res = {}
        for t in ch_thin:
            lab = density_label(t)
            tabl, objs = ch_tables[t]["table"], ch_tables[t]["objects"]
            cpred = {n: base[main_regime][n].predict(tabl["x"]) for n in names}
            role_t, kind_t, cat_t = meta(tabl, "roles"), meta(tabl, "kinds"), cat_of(tabl)
            role_o, kind_o, cat_o = meta(objs, "roles"), meta(objs, "kinds"), cat_of(objs)
            groups = [(c, (cat_t == c) & (role_t == "target"), (cat_o == c) & (role_o == "target")) for c in CATEGORIES]
            groups.append(("occlusion: occluders", (cat_t == "occlusion") & (role_t == "occluder"),
                           (cat_o == "occlusion") & (role_o == "occluder")))
            groups += [(f"out_of_range: {k}", (cat_t == "out_of_range") & (kind_t == k), (cat_o == "out_of_range") & (kind_o == k))
                       for k in ("large", "flat", "tall")]
            res = {}
            for g, mt, mo in groups:
                res[g] = {"visibility": visibility_counts({k: v[mo] for k, v in objs.items()}, min_points),
                          "rooms": int(len(np.unique(objs["room_id"][mo]))),
                          "models": {n: summarize(tabl["y"][mt], cpred[n][mt], tabl["room_id"][mt], n_boot)
                                     if mt.any() else {"n": 0} for n in names}}
            ch_res[lab] = res
        results["challenge"] = ch_res
        timings["challenge"] = round(time.time() - t1, 1)
        full_lab = density_label(FULL)
        ref_rows = lambda n: [{"label": "random dev rooms", "n": accs[f"{main_regime}/{n}"]["full"]["n"],  # noqa: E731
                               "acc": accs[f"{main_regime}/{n}"]["full"]["acc"],
                               "ci_lo": accs[f"{main_regime}/{n}"]["full"]["room_boot95"][0],
                               "ci_hi": accs[f"{main_regime}/{n}"]["full"]["room_boot95"][1]}]
        plot_accuracy_by_condition(
            {MODEL_LABELS[n]: ref_rows(n) + [
                {"label": c.replace("_", " "), "n": ch_res[full_lab][c]["models"][n]["n"],
                 "acc": ch_res[full_lab][c]["models"][n]["acc"],
                 "ci_lo": ch_res[full_lab][c]["models"][n]["wilson95"][0],
                 "ci_hi": ch_res[full_lab][c]["models"][n]["wilson95"][1]} for c in CATEGORIES]
             for n in names},
            out / "challenge.png",
            f"Challenge rooms ({len(manifest)} hand-designed rooms, targets only, full density, noise 2 cm)\n"
            "95% Wilson intervals; only 10 rooms per category",
            xlabel="Challenge category")

    # 9. DBSCAN 分组 vs 真值分组
    if run("dbscan"):
        t1 = time.time()
        dcfg = s3["dbscan"]
        settings = [(float(pd), float(e), int(m)) for pd in dcfg["plane_dist"] for e in dcfg["eps"]
                    for m in dcfg["min_samples"]]
        iou_thr = dcfg["iou_threshold"]
        tune_seeds = seeds["val"][:dcfg["tune_rooms"]]
        tuned = _map(dbscan_rooms_worker, [(s, conds["main"], None, settings, min_points, iou_thr)
                                           for s in tune_seeds], args.workers)
        grid_res = []
        for st in settings:
            gt = sum(r[st][1]["gt_objects"] for r in tuned)
            cl = sum(r[st][1]["clusters"] for r in tuned)
            fd = sum(sum(row["found"] for row in r[st][0]) for r in tuned)
            rec, prec = fd / max(gt, 1), fd / max(cl, 1)
            grid_res.append({"plane_dist": st[0], "eps": st[1], "min_samples": st[2], "recall": rec, "precision": prec,
                             "f1": 2 * rec * prec / max(rec + prec, 1e-12)})
        best_st = max(grid_res, key=lambda r: r["f1"])
        best = (best_st["plane_dist"], best_st["eps"], best_st["min_samples"])

        def collect(per_room):
            rows = [row for r in per_room for row in r[best][0]]
            cnt = {k: sum(r[best][1][k] for r in per_room) for k in per_room[0][best][1]}
            return rows, cnt

        dev_rows, dev_cnt = collect(_map(dbscan_rooms_worker, [(s, conds["main"], None, [best], min_points, iou_thr)
                                                              for s in seeds["dev"]], args.workers))
        full = sets["full"]
        pos = {(int(r), int(o)): i for i, (r, o) in enumerate(zip(full["room_id"], full["object_id"]))}
        idx = np.array([pos[(r["room_id"], r["object_id"])] for r in dev_rows])
        found = np.array([r["found"] for r in dev_rows])
        db = {"tuning": {"rooms": int(len(tune_seeds)), "grid": grid_res, "best": best_st},
              "dev": {"gt_objects": int(len(dev_rows)), "gt_grouping_objects": int(len(full["y"])),
                      "found": int(found.sum()), "found_rate": float(found.mean()),
                      "mean_iou_found": float(np.mean([r["iou"] for r in dev_rows if r["found"]])),
                      **dev_cnt, "models": {}}}
        for n in dcfg["eval_models"]:
            gt_correct = preds[f"{main_regime}/{n}"]["full"][idx] == full["y"][idx]
            pc = np.zeros(len(dev_rows), bool)
            if found.any():
                x = np.stack([r["x"] for r in dev_rows if r["found"]])
                pc[found] = base[main_regime][n].predict(x) == full["y"][idx][found]
            db["dev"]["models"][n] = {
                "gt_grouping_acc": float(gt_correct.mean()), "dbscan_pipeline_acc": float(pc.mean()),
                "dbscan_acc_given_found": float(pc[found].mean()) if found.any() else float("nan"),
                "gt_minus_dbscan": paired_room_bootstrap(gt_correct, pc, full["room_id"][idx], n_boot),
                "mcnemar": mcnemar_exact(gt_correct, pc)}
        if "challenge" in results:
            ccfg = s3["challenge"]
            ch_seeds = challenge_seeds(ccfg)
            per_room = _map(dbscan_rooms_worker, [(s, cfg, ccfg, [best], min_points, iou_thr) for s in ch_seeds],
                            args.workers)
            cat = {int(m["room_id"]): m for m in manifest.values()}
            by_cat = {}
            for s, r in zip(ch_seeds, per_room):
                c = cat[int(s)]["category"]
                d = by_cat.setdefault(c, {"gt_objects": 0, "found": 0, "spurious_clusters": 0})
                d["gt_objects"] += r[best][1]["gt_objects"]
                d["found"] += sum(row["found"] for row in r[best][0])
                d["spurious_clusters"] += r[best][1]["spurious_clusters"]
            for d in by_cat.values():
                d["found_rate"] = d["found"] / max(d["gt_objects"], 1)
            db["challenge_found_rate"] = by_cat
        results["dbscan"] = db
        timings["dbscan"] = round(time.time() - t1, 1)

    # 主图：设计决策的配对差值。效应量级相差很大，分两张图，各用自己的横轴：
    #   design_decisions.png —— 训练数据的决策（稀疏增强、训练噪声），效应 10–40 个百分点
    #   model_comparison.png —— 模型族与训练房间数，效应约 1 个百分点
    ref = s3["reference_model"]
    n_dev = len(seeds["dev"])
    big, small = [], []
    if "augmentation" in results:
        big.append({"header": "Sparse augmentation − full-density training (5 densities pooled)"})
        big += forest_rows(results["augmentation"][POOLED], lambda r: r["label"].split(":")[0])
    if "noise" in results:
        big.append({"header": "Noisy − clean training, tested on noisy scans (full density)"})
        big += forest_rows(results["noise"]["full"], lambda r: r["label"].split(":")[0])
    if "models" in results:
        small.append({"header": f"Model family vs {MODEL_LABELS[ref]} (5 densities pooled)"})
        small += forest_rows([r for r in results["models"][POOLED]
                              if ref in (r["a"].split("/")[1], r["b"].split("/")[1])])
    if "train_size" in results:
        small.append({"header": "Training rooms: largest − half (5 densities pooled)"})
        small += forest_rows(results["train_size"]["largest_vs_half"][POOLED], lambda r: r["label"].split(":")[0])
    subtitle = f"{n_dev} dev rooms; room bootstrap 95% CI; filled = significant after Holm correction"
    if big:
        plot_differences(big, out / "design_decisions.png", f"Training-data decisions: paired accuracy differences\n{subtitle}")
    if small:
        plot_differences(small, out / "model_comparison.png", f"Model family and training-set size\n{subtitle}")
    if "ablation" in results:
        for n in s3["ablation_models"]:
            plot_differences(forest_rows(results["ablation"][n][POOLED]), out / f"ablation_{n}.png",
                             f"Feature ablation, {MODEL_LABELS[n]}: change vs all 48 features\n"
                             f"{n_dev} dev rooms, 5 densities pooled; filled = significant after Holm correction")

    metrics = {
        "config": args.config, "base_config": str(s3["base_config"]), "stage3": s3,
        "code_version": code_version(), "stage2_code_version": stage2.get("code_version"),
        "evaluation_rooms": "dev (val seed range); final test set not used",
        "rooms": {k: len(v) for k, v in seeds.items()},
        "params": params, "main_regime": main_regime,
        "eval_sets": {s: int(len(sets[s]["y"])) for s in set_names},
        "training_objects": {"full_only": int(len(trval_full["y"])), "augmented": int(len(trval_aug["y"])),
                             "clean": int(len(trval_clean["y"]))},
        "results": results,
        "runtime_s": {**timings, "total": round(time.time() - t0, 1)},
    }
    with open(out / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2, default=float)
    print(json.dumps(metrics["runtime_s"], indent=2))
    return metrics


if __name__ == "__main__":
    main()
