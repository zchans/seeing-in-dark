"""模拟 + 分组 + 特征表；测试集冻结文件的读写。

训练集、验证集由种子现场生成，只缓存特征表；测试集冻结为文件（只存物体上的点），
评估一律读冻结文件，避免代码改动后测试集在不知不觉中变化。
"""
import hashlib
import json
import multiprocessing as mp
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from src.config import repo_root
from src.features import extract_features, size_features
from src.scan import scan_room, thin_mask
from src.scene import generate_room
from src.segment import Cluster, ground_truth_groups


def simulate(seed, cfg, alone=False):
    """由种子生成房间并扫描。场景与扫描使用由同一种子派生的两个独立随机流。"""
    room = generate_room(int(seed), cfg)
    scan = scan_room(room, np.random.default_rng([int(seed), 1]), cfg, alone=alone)
    return room, scan


def code_version():
    """当前 git commit；工作区有未提交改动时加 -dirty。"""
    root = repo_root()
    try:
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True,
                              text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--", "src", "configs"], cwd=root,
                               capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return head + ("-dirty" if dirty else "")


ALONE_KEYS = ("alone_object_id", "alone_ring", "alone_col")


# ---- 冻结文件 ----------------------------------------------------------------

def save_frozen(path, room, scan, cfg):
    """只存物体上的点（float32）及重建所需的信息。"""
    keep = scan["object_id"] >= 0
    objs = room.objects
    alone = {k: scan[k] for k in ALONE_KEYS if k in scan}
    np.savez_compressed(
        path, room_id=room.room_id, origin=scan["origin"], n_lines=scan["n_lines"],
        points=scan["points"][keep], object_id=scan["object_id"][keep], ring=scan["ring"][keep],
        col=scan["col"][keep], **alone,
        obj_class=np.array([o.class_id for o in objs]), obj_scale=np.array([o.scale for o in objs]),
        obj_width=np.array([o.width for o in objs]), obj_height=np.array([o.height for o in objs]),
        obj_yaw=np.array([o.yaw for o in objs]), obj_center=np.array([o.center for o in objs]),
        code_version=code_version(), config=json.dumps(cfg, sort_keys=True),
    )


def load_frozen(path):
    with np.load(path) as d:
        return {k: d[k] for k in d.files}


def clusters_from_frozen(d):
    """与 ground_truth_groups 相同的分组，但数据来自冻结文件。"""
    clusters = []
    for k, cls in enumerate(d["obj_class"]):
        pts = d["points"][d["object_id"] == k]
        if len(pts) == 0:
            continue
        dist = float(np.linalg.norm(pts.mean(0)[:2] - d["origin"][:2]))
        clusters.append(Cluster(int(d["room_id"]), k, int(cls), pts, dist))
    return clusters


def frozen_path(out_dir, seed):
    return Path(out_dir) / f"room_{int(seed):06d}.npz"


def _freeze_one(args):
    seed, cfg, out_dir = args
    room, scan = simulate(seed, cfg, alone=True)
    save_frozen(frozen_path(out_dir, seed), room, scan, cfg)


def freeze_split(seeds, cfg, out_dir, workers=4):
    """把一组房间冻结为文件；已存在的文件不覆盖。"""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    todo = [(s, cfg, out_dir) for s in seeds if not frozen_path(out_dir, s).exists()]
    _map(_freeze_one, todo, workers)
    return out_dir


# ---- 特征表 ------------------------------------------------------------------

def _features_for_room(seed, room_objects, clusters, n_lines, fcfg):
    """一个房间的特征行；点数不足的物体只计数。"""
    rows, n_too_few = [], 0
    for c in clusters:
        if c.n_points < fcfg["min_points"]:
            n_too_few += 1
            continue
        rng = np.random.default_rng([int(seed), 2, c.object_id])
        rows.append({
            "room_id": int(seed), "object_id": c.object_id, "y": c.class_id, "n_points": c.n_points,
            "distance": c.distance, "n_lines": int(n_lines),
            "x": extract_features(c.points, rng, fcfg["d2_pairs"], fcfg["normal_knn"]),
            "x_size": size_features(c.points),
        })
    counts = {"objects": len(room_objects), "never_hit": len(room_objects) - len(clusters),
              "below_min_points": n_too_few, "classified": len(rows)}
    return rows, room_objects, counts


def _room_from_simulation(args):
    seed, cfg = args
    room, scan = simulate(seed, cfg)
    objs = [(o.class_id, o.scale) for o in room.objects]
    return _features_for_room(seed, objs, ground_truth_groups(scan, room), scan["n_lines"],
                              cfg["features"])


def _room_from_frozen(args):
    path, cfg = args
    d = load_frozen(path)
    objs = list(zip(d["obj_class"].tolist(), d["obj_scale"].tolist()))
    return _features_for_room(int(d["room_id"]), objs, clusters_from_frozen(d), d["n_lines"],
                              cfg["features"])


def _map(fn, items, workers):
    if workers <= 1 or len(items) < 2:
        return [fn(it) for it in items]
    # spawn：避免在 fork 出的子进程里继承 Open3D 的线程状态
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as ex:
        return list(ex.map(fn, items, chunksize=8))


def _assemble(results):
    rows = [r for rs, _, _ in results for r in rs]
    objects = np.array([o for _, os_, _ in results for o in os_], float)
    counts = {k: sum(c[k] for _, _, c in results) for k in results[0][2]}
    table = {k: np.array([r[k] for r in rows]) for k in rows[0]}
    return table, objects, counts


def build_table(seeds, cfg, workers=4):
    """现场模拟一组房间并提取特征。返回 (特征表, 物体 (class, scale) 数组, 计数)。"""
    return _assemble(_map(_room_from_simulation, [(s, cfg) for s in seeds], workers))


def build_table_from_frozen(seeds, cfg, frozen_dir, workers=4):
    """从冻结文件提取特征；文件缺失时报错，不会悄悄改用现场生成。"""
    paths = [frozen_path(frozen_dir, s) for s in seeds]
    missing = [p for p in paths if not p.exists()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} frozen rooms missing, e.g. {missing[0]}")
    return _assemble(_map(_room_from_frozen, [(p, cfg) for p in paths], workers))


def _source_digest():
    h = hashlib.sha1()
    for p in sorted((repo_root() / "src").glob("*.py")):
        h.update(p.read_bytes())
    return h.hexdigest()[:12]


def cached_table(name, seeds, cfg, cache_dir, workers=4):
    """带缓存的 build_table。缓存键包含种子、配置和 src/ 源码，任一变化都会重算。"""
    key = hashlib.sha1(json.dumps([list(map(int, seeds)), cfg], sort_keys=True).encode()
                       + _source_digest().encode()).hexdigest()[:12]
    path = Path(cache_dir) / f"{name}_{key}.npz"
    if path.exists():
        with np.load(path, allow_pickle=False) as d:
            table = {k[2:]: d[k] for k in d.files if k.startswith("t_")}
            return table, d["objects"], json.loads(str(d["counts"]))
    table, objects, counts = build_table(seeds, cfg, workers)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, objects=objects, counts=json.dumps(counts),
                        **{f"t_{k}": v for k, v in table.items()})
    return table, objects, counts


# ---- 多密度特征表（正式实验） --------------------------------------------------
#
# 一个房间只模拟一次；结构化抽稀是完整扫描的子集，所以同一个物体在各密度下成对出现。
# 每个密度 (line_step, col_step) 得到两张表：
#   table   —— 点数 >= min_points 的物体，一行一个，含特征
#   objects —— 房间里的全部物体（含完全打不到的），用于可见率统计

DATA_KEYS = ("room", "objects", "scanner", "sensors", "features")
DATA_MODULES = ("scene.py", "scan.py", "segment.py", "features.py", "dataset.py")
TABLE_COLUMNS = ("room_id", "object_id", "y", "n_points", "n_rings", "n_alone", "distance", "x", "x_size")
OBJECT_COLUMNS = ("room_id", "object_id", "y", "scale", "n_points", "n_alone")


def room_record(seed, cfg):
    """现场模拟一个房间，整理成与冻结文件相同的字段（只保留物体上的点）。"""
    room, scan = simulate(seed, cfg, alone=True)
    keep = scan["object_id"] >= 0
    rec = {"room_id": room.room_id, "origin": scan["origin"],
           "points": scan["points"][keep], "object_id": scan["object_id"][keep],
           "ring": scan["ring"][keep], "col": scan["col"][keep],
           "obj_class": np.array([o.class_id for o in room.objects]),
           "obj_scale": np.array([o.scale for o in room.objects])}
    rec.update({k: scan[k] for k in ALONE_KEYS})
    return rec


def tables_for_record(rec, thinnings, fcfg):
    """一个房间在各抽稀密度下的特征行与物体统计：{(line_step, col_step): (rows, objects)}。"""
    seed = int(rec["room_id"])
    out = {}
    for line_step, col_step in thinnings:
        kept = thin_mask(rec["ring"], rec["col"], line_step, col_step)
        kept_alone = thin_mask(rec["alone_ring"], rec["alone_col"], line_step, col_step)
        rows, objects = [], []
        for k, (cls, scale) in enumerate(zip(rec["obj_class"], rec["obj_scale"])):
            sel = kept & (rec["object_id"] == k)
            n = int(sel.sum())
            n_alone = int((kept_alone & (rec["alone_object_id"] == k)).sum())
            objects.append({"room_id": seed, "object_id": k, "y": int(cls), "scale": float(scale),
                            "n_points": n, "n_alone": n_alone})
            if n < fcfg["min_points"]:
                continue
            pts = rec["points"][sel]
            rng = np.random.default_rng([seed, 2, k])
            rows.append({
                "room_id": seed, "object_id": k, "y": int(cls), "n_points": n,
                "n_rings": len(np.unique(rec["ring"][sel])), "n_alone": n_alone,
                "distance": float(np.linalg.norm(pts.mean(0)[:2] - rec["origin"][:2])),
                "x": extract_features(pts, rng, fcfg["d2_pairs"], fcfg["normal_knn"]),
                "x_size": size_features(pts),
            })
        out[(int(line_step), int(col_step))] = (rows, objects)
    return out


def _tables_from_simulation(args):
    seed, cfg, thinnings = args
    return tables_for_record(room_record(seed, cfg), thinnings, cfg["features"])


def _tables_from_frozen(args):
    path, cfg, thinnings = args
    return tables_for_record(load_frozen(path), thinnings, cfg["features"])


def _stack(rows, columns):
    """行的列表 -> 列数组的字典；没有行时返回长度为 0 的数组。"""
    return {k: np.array([r[k] for r in rows]) for k in columns}


def _assemble_tables(results, thinnings):
    out = {}
    for key in [(int(a), int(b)) for a, b in thinnings]:
        rows = [r for res in results for r in res[key][0]]
        objects = [o for res in results for o in res[key][1]]
        out[key] = {"table": _stack(rows, TABLE_COLUMNS), "objects": _stack(objects, OBJECT_COLUMNS)}
    return out


def build_tables(seeds, cfg, thinnings=((1, 1),), workers=4):
    """现场模拟一组房间，返回 {(line_step, col_step): {"table": ..., "objects": ...}}。"""
    thinnings = [tuple(t) for t in thinnings]
    return _assemble_tables(_map(_tables_from_simulation, [(s, cfg, thinnings) for s in seeds], workers),
                            thinnings)


def build_tables_from_frozen(seeds, cfg, frozen_dir, thinnings=((1, 1),), workers=4):
    """与 build_tables 相同，但数据来自冻结文件；文件缺失时报错。"""
    thinnings = [tuple(t) for t in thinnings]
    paths = [frozen_path(frozen_dir, s) for s in seeds]
    missing = [p for p in paths if not p.exists()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} frozen rooms missing, e.g. {missing[0]}")
    return _assemble_tables(_map(_tables_from_frozen, [(p, cfg, thinnings) for p in paths], workers),
                            thinnings)


def data_digest():
    """影响数据的源码（场景、扫描、分组、特征）的摘要；评估和绘图代码的改动不会使缓存失效。"""
    h = hashlib.sha1()
    for name in DATA_MODULES:
        h.update((repo_root() / "src" / name).read_bytes())
    return h.hexdigest()[:12]


def cached_tables(name, seeds, cfg, thinnings, cache_dir, workers=4):
    """带缓存的 build_tables。缓存键含种子、影响数据的配置段、抽稀列表和数据相关源码。"""
    thinnings = [(int(a), int(b)) for a, b in thinnings]
    key = hashlib.sha1(json.dumps([list(map(int, seeds)), {k: cfg[k] for k in DATA_KEYS}, thinnings,
                                   data_digest()], sort_keys=True).encode()).hexdigest()[:12]
    path = Path(cache_dir) / f"{name}_{key}.npz"
    if path.exists():
        with np.load(path, allow_pickle=False) as d:
            return {t: {"table": {k: d[f"L{t[0]}C{t[1]}__table__{k}"] for k in TABLE_COLUMNS},
                        "objects": {k: d[f"L{t[0]}C{t[1]}__objects__{k}"] for k in OBJECT_COLUMNS}}
                    for t in thinnings}
    tables = build_tables(seeds, cfg, thinnings, workers)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **{f"L{t[0]}C{t[1]}__{part}__{k}": v
                                 for t, parts in tables.items() for part, cols in parts.items()
                                 for k, v in cols.items()})
    return tables


def visibility_counts(objects, min_points):
    """全部物体按可见情况分为四类，四类之和等于物体总数（不静默丢弃任何物体）。

    blind_spot：单独存在也没有射线打到（视场盲区）；occluded：单独存在能打到，在房间里一个点也没有；
    below_min_points：有点但少于 min_points；classified：参与分类。
    """
    n, n_alone = np.asarray(objects["n_points"]), np.asarray(objects["n_alone"])
    return {"objects": int(len(n)),
            "blind_spot": int((n_alone == 0).sum()),
            "occluded": int(((n_alone > 0) & (n == 0)).sum()),
            "below_min_points": int(((n > 0) & (n < min_points)).sum()),
            "classified": int((n >= min_points).sum())}
