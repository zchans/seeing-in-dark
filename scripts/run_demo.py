"""阶段 4 Demo：用不带真值的完整流程扫描几个房间，输出“类别、概率、相对扫描器的位置”。

- 模型：梯度提升，用训练 + 验证房间的稀疏增强特征训练（超参取自阶段 2）；保存在 data/models/（不提交）。
- 分组：RANSAC 去掉地面和墙 + DBSCAN（参数取自阶段 3，在验证房间上选出）。
- 房间：dev 的前 n 个房间（按固定规则选，不挑样本），完整密度和每 4 条线保留 1 条两种扫描。
- 输出（results/demo/）：分步图、各房间结果拼图、扫描动画（GIF，及 MP4）、detections.md、summary.json。
  图中的对错、漏检用真值事后标注；动画只显示机器人自己的输出。

用法：python scripts/run_demo.py --config configs/demo.json
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import joblib
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from src.config import apply_condition, data_seeds, load_config, repo_root  # noqa: E402
from src.dataset import cached_tables, code_version, data_digest, simulate  # noqa: E402
from src.demo import (demo_settings, detect_objects, format_detection, model_path, result_to_dict,  # noqa: E402
                      summarize, thin_full_scan)
from src.models import make_model  # noqa: E402
from src.visualize import animate_demo, plot_demo_grid, plot_demo_steps  # noqa: E402

MODEL_SEED = 0


def density_name(t):
    return "full" if tuple(t) == (1, 1) else (f"lines_1of{t[0]}" if t[1] == 1 else f"columns_1of{t[1]}")


def density_name_label(t):
    """与阶段 5 结果文件里的密度标签一致（full、1/4 lines 等）。"""
    from run_stage2 import density_label as dl
    return dl(tuple(t))


def density_label(t):
    return "full density" if tuple(t) == (1, 1) else (f"1/{t[0]} of the scan lines" if t[1] == 1 else f"1/{t[1]} of the columns")


def train_or_load(dcfg, cfg, params, cache, workers, path=None):
    """训练（或读取已训练的）稀疏增强梯度提升模型。文件记录代码与数据摘要，不匹配时重训。"""
    path = Path(path) if path else model_path(dcfg)
    stamp = {"model": dcfg["model"], "params": params, "data_digest": data_digest(),
             "data": {s: cfg["data"][s] for s in ("train", "val")}}
    if path.exists():
        saved = joblib.load(path)
        if saved.get("stamp") == stamp:
            return saved["model"], False
    thinnings = [tuple(t) for t in cfg["thinning"]]
    main = apply_condition(cfg, "main")
    tabs = [cached_tables(f"main_{s}", data_seeds(cfg, s), main, thinnings, cache, workers)[t]["table"]
            for s in ("train", "val") for t in thinnings]
    x = np.concatenate([t["x"] for t in tabs])
    y = np.concatenate([t["y"] for t in tabs])
    model = make_model(dcfg["model"], MODEL_SEED, params).fit(x, y)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "stamp": stamp, "code_version": code_version()}, path)
    return model, True


def train_or_load_improved(dcfg, cfg, params, cache, workers, path=None):
    """改进版：梯度提升（48 维 + 轮廓特征，训练 + 验证房间的稀疏增强）与按点数分档的温度。

    温度由只用训练房间训练的同款模型在验证房间上拟合（与阶段 5、最终测试相同的做法）。
    """
    from src.evaluate import bin_edges_from_config
    from src.ring_features import align_ring, cached_ring_tables
    from run_stage5 import _temperature
    path = Path(path) if path else model_path(dcfg).with_name(f"demo_{dcfg['model']}_improved.joblib")
    stamp = {"model": dcfg["model"], "params": params, "data_digest": data_digest(), "ring": True,
             "data": {s: cfg["data"][s] for s in ("train", "val")}}
    if path.exists():
        saved = joblib.load(path)
        if saved.get("stamp") == stamp:
            return saved["model"], saved["temps"], False
    thinnings = [tuple(t) for t in cfg["thinning"]]
    main_cfg = apply_condition(cfg, "main")
    parts = {}
    for s in ("train", "val"):
        seeds = data_seeds(cfg, s)
        tabs = cached_tables(f"main_{s}", seeds, main_cfg, thinnings, cache, workers)
        rings = cached_ring_tables(f"main_{s}", seeds, main_cfg, thinnings, cache, workers)
        parts[s] = (np.concatenate([np.hstack([tabs[t]["table"]["x"], align_ring(tabs[t]["table"], rings[t])]) for t in thinnings]),
                    np.concatenate([tabs[t]["table"]["y"] for t in thinnings]),
                    np.concatenate([tabs[t]["table"]["n_points"] for t in thinnings]))
    tr_only = make_model(dcfg["model"], MODEL_SEED, params).fit(parts["train"][0], parts["train"][1])
    p_val = tr_only.predict_proba(parts["val"][0])
    edges = bin_edges_from_config(cfg["eval"]["bin_edges"])
    idx = np.digitize(parts["val"][2], edges[1:-1])
    t_all = _temperature(p_val, parts["val"][1])
    temps = {b: (_temperature(p_val[idx == b], parts["val"][1][idx == b]) if (idx == b).sum() >= 50 else t_all)
             for b in range(len(edges) - 1)}
    model = make_model(dcfg["model"], MODEL_SEED, params).fit(np.concatenate([parts["train"][0], parts["val"][0]]),
                                                             np.concatenate([parts["train"][1], parts["val"][1]]))
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "temps": temps, "stamp": stamp, "code_version": code_version()}, path)
    return model, temps, True


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/demo.json")
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    ap.add_argument("--out", default=None, help="默认 results/demo")
    ap.add_argument("--cache", default=None, help="特征表缓存目录，默认 data/features")
    ap.add_argument("--model-path", default=None, help="默认 data/models/demo_<model>.joblib")
    ap.add_argument("--no-animation", action="store_true")
    ap.add_argument("--variant", choices=["original", "improved"], default="original",
                    help="improved：每密度最佳分组 + 轮廓特征 + 按点数分档的温度校准（阶段 5）；输出默认 results/demo_v2")
    args = ap.parse_args(argv)
    root = repo_root()
    dcfg = json.loads(Path(args.config if Path(args.config).is_absolute() else root / args.config).read_text())
    base = Path(dcfg["base_config"])
    cfg = load_config(base if base.is_absolute() else root / base)
    classes = cfg["objects"]["classes"]
    improved = args.variant == "improved"
    out = Path(args.out) if args.out else root / "results" / ("demo_v2" if improved else "demo")
    out.mkdir(parents=True, exist_ok=True)
    cache = Path(args.cache) if args.cache else root / "data" / "features"
    t0 = time.time()

    params, db = demo_settings(dcfg)
    temps = settings_g = None
    from src.evaluate import bin_edges_from_config
    edges = bin_edges_from_config(cfg["eval"]["bin_edges"])
    if improved:
        model, temps, trained = train_or_load_improved(dcfg, cfg, params, cache, args.workers, args.model_path)
        s5 = json.loads((root / dcfg["stage5_metrics"]).read_text(encoding="utf-8"))
        settings_g = s5["results"]["dbscan"]["tuning"]["G best method per density"]
    else:
        model, trained = train_or_load(dcfg, cfg, params, cache, args.workers, args.model_path)
    main_cfg = apply_condition(cfg, "main")
    r = dcfg["rooms"]
    seeds = np.arange(*cfg["seed_ranges"][r["range"]])[r["offset"]:r["offset"] + r["n"]]
    min_points = cfg["features"]["min_points"]

    results, lines, summary = {}, [], {}
    for t in [tuple(t) for t in dcfg["densities"]]:
        res, rooms = [], []
        for seed in seeds:
            room, scan = simulate(int(seed), main_cfg)
            scan_t = thin_full_scan(scan, *t)
            rr = detect_objects(scan_t, model, classes, int(seed), db["plane_dist"], db["eps"], db["min_samples"],
                                min_points, cfg["features"],
                                setting=settings_g[density_name_label(t)] if improved else None,
                                use_ring=improved, temps=temps, edges=edges)
            res.append(rr)
            rooms.append(room)
            if seed == seeds[0]:
                plot_demo_steps(scan_t, rr, classes, room.size, out / f"steps_room_{seed}_{density_name(t)}.png", room,
                                f"Room {seed}, {density_label(t)}: how the robot finds and names objects "
                                "(red = checked against ground truth afterwards)")
                if t == (1, 1) and not args.no_animation:
                    a = dcfg["animation"]
                    animate_demo(scan_t, rr, classes, room.size, out / f"scan_room_{seed}.gif",
                                 out / f"scan_room_{seed}.mp4", fps=a["fps"], sweep_frames=a["sweep_frames"],
                                 hold_frames=a["hold_frames"], title=f"Room {seed} · HDL-32E-style scan · noise 2 cm")
        plot_demo_grid(res, rooms, classes, out / f"rooms_{density_name(t)}.png",
                       title=f"Demo on the first {len(seeds)} dev rooms, {density_label(t)} "
                             "(probabilities are uncalibrated; red = wrong or missed)")
        results[density_name(t)] = [result_to_dict(x) for x in res]
        summary[density_name(t)] = summarize(res)
        lines.append(f"## {density_label(t)}\n")
        for x in res:
            lines.append(f"### Room {x.room_id}（扫描器位于 ({x.origin[0]:.1f}, {x.origin[1]:.1f}) m）\n")
            lines.append("| 机器人输出 | 点数 | 真值 | 对错 |\n|---|---|---|---|")
            for d in x.detections:
                verdict = "对" if d.correct else ("错" if d.matched_object >= 0 else "没有对应物体")
                lines.append(f"| `{format_detection(d)}` | {len(d.points)} | {d.true_label or '—'} | {verdict} |")
            for k, c, n in x.missed:
                lines.append(f"| （漏检） | {n} | {c} | 漏检 |")
            lines.append("")

    header = (f"# Demo 输出{'（改进版：每密度最佳分组 + 轮廓特征 + 按点数分档的温度校准）' if improved else ''}\n\n代码版本 `{code_version()}`。房间：dev 的前 {len(seeds)} 个（按固定规则选取）。"
              f"模型：{dcfg['model']}（稀疏增强训练{'，加逐扫描线轮廓特征' if improved else ''}）；"
              + (f"分组：RANSAC 去平面 {db['plane_dist']} m + 每个密度用阶段 5 选出的分组设置（见 summary.json）。"
                 if improved else f"分组：RANSAC 去平面 {db['plane_dist']} m + DBSCAN eps = {db['eps']} m、"
                                  f"min_samples = {db['min_samples']}。")
              + "位置为相对扫描器的水平坐标（房间坐标轴方向）；"
              + ("概率已按点数分档做温度校准（温度在验证房间上拟合）。\n\n" if improved else "概率未校准。\n\n"))
    (out / "detections.md").write_text(header + "\n".join(lines), encoding="utf-8")
    meta = {"config": args.config, "variant": args.variant, "code_version": code_version(), "model": dcfg["model"],
            "model_params": params, "grouping_by_density": settings_g, "temperatures": temps,
            "model_trained_this_run": trained, "dbscan": db, "rooms": [int(s) for s in seeds],
            "summary": summary, "results": results, "runtime_s": round(time.time() - t0, 1)}
    (out / "summary.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"summary": summary, "runtime_s": meta["runtime_s"]}, indent=2, ensure_ascii=False))
    return meta


if __name__ == "__main__":
    main()
