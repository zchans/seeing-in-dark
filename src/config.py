"""配置读取与种子区间检查。房间 ID 即生成该房间的种子。"""
import copy
import json
from pathlib import Path

import numpy as np

SPLITS = ("train", "val", "test")


def load_config(path):
    with open(path) as f:
        cfg = json.load(f)
    check_seed_ranges(cfg)
    return cfg


def check_seed_ranges(cfg):
    """种子区间必须是合法的半开区间，且两两不重叠。"""
    ranges = cfg["seed_ranges"]
    items = sorted((lo, hi, name) for name, (lo, hi) in ranges.items())
    for lo, hi, name in items:
        if not 0 <= lo < hi:
            raise ValueError(f"seed range of {name!r} is invalid: [{lo}, {hi})")
    for (lo1, hi1, a), (lo2, hi2, b) in zip(items, items[1:]):
        if lo2 < hi1:
            raise ValueError(f"seed ranges {a!r} and {b!r} overlap")


def split_seeds(cfg, split, n, offset=0):
    """返回某个种子区间里从 offset 起的 n 个种子（即房间 ID）。"""
    lo, hi = cfg["seed_ranges"][split]
    if offset < 0 or offset + n > hi - lo:
        raise ValueError(f"split {split!r} has only {hi - lo} seeds, asked for [{offset}, {offset + n})")
    return np.arange(lo + offset, lo + offset + n)


def data_seeds(cfg, name):
    """配置 data 段里某个数据集（train / val / dev / test）的种子。

    每个数据集写成 {"range": 种子区间名, "offset": 起点, "n": 房间数}；
    dev 与 val 共用 val 区间，靠 offset 错开，check_disjoint 负责确认互不相交。
    """
    d = cfg["data"][name]
    return split_seeds(cfg, d["range"], d["n"], d.get("offset", 0))


def apply_condition(cfg, name):
    """返回套用了 conditions[name] 覆盖项的配置副本（逐段浅合并），不修改原配置。"""
    out = copy.deepcopy(cfg)
    for section, overrides in cfg["conditions"][name].items():
        unknown = set(overrides) - set(out[section])
        if unknown:
            raise KeyError(f"condition {name!r} overrides unknown keys in {section!r}: {sorted(unknown)}")
        out[section].update(overrides)
    return out


def check_disjoint(**room_ids):
    """各集合的房间 ID 必须两两无交集，否则抛出 ValueError。"""
    names = list(room_ids)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            common = np.intersect1d(room_ids[a], room_ids[b])
            if common.size:
                raise ValueError(f"rooms shared by {a!r} and {b!r}: {common[:10]}")


def repo_root():
    return Path(__file__).resolve().parent.parent
