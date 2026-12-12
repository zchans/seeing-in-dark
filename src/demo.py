"""Demo：不用真值，告诉用户“房间里有几个物体、各在哪、各是什么形状”。

流程与阶段 3 的 DBSCAN 实验相同：RANSAC 去掉地面和墙 → DBSCAN 分组 → 点数 >= min_points 的组提取特征 →
梯度提升（稀疏增强训练）给出类别和概率。位置是该组点的质心，相对扫描器（机器人）的水平坐标，沿房间坐标轴。

真值只用于事后标注对错（matched_object、true_class、漏检的物体），不参与检测和分类。
概率是模型直接输出的类别概率，**没有校准**，展示时应注明。
"""
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from src.config import repo_root
from src.features import extract_features
from src.segment import dbscan_labels, match_clusters, remove_planes


@dataclass
class Detection:
    cluster: int
    points: np.ndarray        # 该组的点（世界坐标）
    centroid: np.ndarray      # (x, y) 世界坐标
    offset: np.ndarray        # (dx, dy) 相对扫描器
    distance: float           # 到扫描器的水平距离
    label: str                # 预测类别
    prob: float               # 预测类别的概率（未校准）
    probs: dict               # 全部类别的概率
    matched_object: int = -1  # 真值物体号（评估用）；-1 表示没有对应物体
    true_label: str = ""      # 真值类别（评估用）
    iou: float = 0.0

    @property
    def correct(self):
        return self.matched_object >= 0 and self.label == self.true_label


@dataclass
class DemoResult:
    room_id: int
    origin: np.ndarray
    keep: np.ndarray                  # 去平面后保留的点（相对完整扫描）
    cluster_ids: np.ndarray           # 保留点的簇号；-1 为噪声或点数不足的小簇
    detections: list
    missed: list = field(default_factory=list)   # [(object_id, 真值类别, 点数)]：点数够但没被找到
    gt_objects: int = 0                           # 点数 >= min_points 的真值物体数


def format_detection(d):
    """`cone, 87%, at (1.2 m, 0.5 m)`：位置相对扫描器。"""
    return f"{d.label}, {d.prob:.0%}, at ({d.offset[0]:.1f} m, {d.offset[1]:.1f} m)"


def detect_objects(scan, model, classes, room_id, plane_dist, eps, min_samples, min_points, fcfg,
                   iou_threshold=0.5, setting=None, use_ring=False, temps=None, edges=None):
    """对一次扫描运行完整的 Demo 流程。scan 需含墙和地面点（scan_room 的原始输出，可先抽稀）。

    改进版（阶段 5）可选：setting 为分组设置（见 pipeline.cluster_labels，如竖直压缩），
    use_ring 加入逐扫描线轮廓特征（模型须按同样的特征训练），temps / edges 为按点数分档的温度校准。
    """
    pts, oid = scan["points"], scan["object_id"]
    origin = np.asarray(scan["origin"], float)
    keep = remove_planes(pts, int(room_id), origin, dist=plane_dist)
    kept = pts[keep]
    if setting is None:
        labels = dbscan_labels(kept, eps, min_samples)
    else:
        from src.pipeline import cluster_labels
        labels = cluster_labels(kept, setting)
    if (labels >= 0).any():
        sizes = np.bincount(labels[labels >= 0])
        labels = np.where((labels >= 0) & (sizes[np.maximum(labels, 0)] >= min_points), labels, -1)
    ids, counts = np.unique(oid[oid >= 0], return_counts=True)
    gt = {int(k): int(n) for k, n in zip(ids, counts) if n >= min_points}
    found = match_clusters(labels, oid[keep], gt, iou_threshold)
    by_cluster = {c: (k, iou) for k, (c, iou) in found.items()}
    class_of = {}
    for k in gt:
        cls = scan["label"][oid == k]
        class_of[k] = classes[int(cls[0])]

    detections = []
    clusters = np.unique(labels[labels >= 0])
    if len(clusters):
        x = np.stack([extract_features(kept[labels == c], np.random.default_rng([int(room_id), 3, int(c)]),
                                       fcfg["d2_pairs"], fcfg["normal_knn"]) for c in clusters])
        if use_ring:
            from src.ring_features import extract_ring_features
            rings = scan["ring"][keep]
            x = np.hstack([x, np.stack([extract_ring_features(kept[labels == c], rings[labels == c]) for c in clusters])])
        proba = model.predict_proba(x)
        if temps is not None:
            n = np.array([(labels == c).sum() for c in clusters])
            idx = np.digitize(n, edges[1:-1])
            z = np.log(np.clip(proba, 1e-12, 1.0)) / np.array([temps[int(b)] for b in idx])[:, None]
            z -= z.max(1, keepdims=True)
            proba = np.exp(z) / np.exp(z).sum(1, keepdims=True)
        for c, p in zip(clusters, proba):
            cp = kept[labels == c]
            centroid = cp[:, :2].mean(0)
            j = int(np.argmax(p))
            k, iou = by_cluster.get(int(c), (-1, 0.0))
            detections.append(Detection(
                cluster=int(c), points=cp, centroid=centroid, offset=centroid - origin[:2],
                distance=float(np.linalg.norm(centroid - origin[:2])),
                label=classes[int(model.classes_[j])], prob=float(p[j]),
                probs={classes[int(cl)]: float(v) for cl, v in zip(model.classes_, p)},
                matched_object=k, true_label=class_of.get(k, ""), iou=iou))
    detections.sort(key=lambda d: d.distance)
    missed = [(k, class_of[k], gt[k]) for k in sorted(gt) if k not in found]
    return DemoResult(int(room_id), origin, keep, labels, detections, missed, len(gt))


def summarize(results):
    """多个房间的 Demo 汇总：真值物体、找到、分对、多余的组。"""
    gt = sum(r.gt_objects for r in results)
    found = sum(1 for r in results for d in r.detections if d.matched_object >= 0)
    correct = sum(1 for r in results for d in r.detections if d.correct)
    spurious = sum(1 for r in results for d in r.detections if d.matched_object < 0)
    return {"rooms": len(results), "gt_objects": gt, "found": found, "correct": correct,
            "spurious_groups": spurious, "missed": gt - found}


def result_to_dict(r):
    return {"room_id": r.room_id, "scanner": [round(float(v), 3) for v in r.origin],
            "gt_objects": r.gt_objects,
            "detections": [{"text": format_detection(d), "label": d.label, "prob": round(d.prob, 4),
                            "offset_m": [round(float(v), 3) for v in d.offset], "points": int(len(d.points)),
                            "true_label": d.true_label or None, "correct": d.correct, "iou": round(d.iou, 3)}
                           for d in r.detections],
            "missed": [{"object_id": k, "true_label": c, "points": n} for k, c, n in r.missed]}


def demo_settings(dcfg):
    """从阶段 2、3 的结果文件读出梯度提升超参和 DBSCAN 参数（都在验证房间上选出）。"""
    root = repo_root()
    s2 = json.loads((root / dcfg["stage2_metrics"]).read_text(encoding="utf-8"))
    s3 = json.loads((root / dcfg["stage3_metrics"]).read_text(encoding="utf-8"))
    model_params = s2["tuning"]["best"][dcfg["model"]]["params"]
    best = s3["results"]["dbscan"]["tuning"]["best"]
    return model_params, {"plane_dist": best["plane_dist"], "eps": best["eps"], "min_samples": best["min_samples"]}


def thin_full_scan(scan, line_step, col_step):
    """对含墙和地面的完整扫描做结构化抽稀（与 thin_mask 相同的规则）。"""
    from src.scan import thin_mask
    m = thin_mask(scan["ring"], scan["col"], line_step, col_step)
    out = dict(scan)
    for k in ("points", "object_id", "label", "ring", "col", "range"):
        out[k] = scan[k][m]
    return out


def model_path(dcfg):
    return Path(repo_root()) / "data" / "models" / f"demo_{dcfg['model']}.joblib"
