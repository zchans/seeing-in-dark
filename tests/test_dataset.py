import copy
import json

import numpy as np
import pytest

from src.dataset import (build_table, build_table_from_frozen, cached_table, clusters_from_frozen,
                         freeze_split, frozen_path, load_frozen, simulate)
from src.segment import ground_truth_groups


@pytest.fixture(scope="module")
def cfg2(cfg):
    c = copy.deepcopy(cfg)
    c["scanner"]["line_choices"] = [32, 16, 8]
    return c


def test_frozen_file_holds_only_object_points(cfg2, tmp_path):
    freeze_split([200000], cfg2, tmp_path, workers=1)
    d = load_frozen(frozen_path(tmp_path, 200000))
    _, scan = simulate(200000, cfg2)
    assert (d["object_id"] >= 0).all()
    assert len(d["points"]) == int((scan["object_id"] >= 0).sum())
    assert d["points"].dtype == np.float32
    assert json.loads(str(d["config"])) == cfg2
    assert str(d["code_version"])


def test_frozen_and_simulated_give_identical_features(cfg2, tmp_path):
    """冻结文件读出的点与现场生成的点，得到的特征必须完全相同。"""
    seeds = list(range(200000, 200008))
    freeze_split(seeds, cfg2, tmp_path, workers=1)
    a, objs_a, counts_a = build_table(seeds, cfg2, workers=1)
    b, objs_b, counts_b = build_table_from_frozen(seeds, cfg2, tmp_path, workers=1)
    assert counts_a == counts_b
    assert np.array_equal(objs_a, objs_b)
    for k in a:
        assert np.array_equal(a[k], b[k]), k


def test_frozen_clusters_match_ground_truth_groups(cfg2, tmp_path):
    freeze_split([200001], cfg2, tmp_path, workers=1)
    room, scan = simulate(200001, cfg2)
    gt = ground_truth_groups(scan, room)
    fr = clusters_from_frozen(load_frozen(frozen_path(tmp_path, 200001)))
    assert [(c.object_id, c.class_id, c.n_points) for c in gt] == [(c.object_id, c.class_id, c.n_points) for c in fr]


def test_missing_frozen_file_is_an_error(cfg2, tmp_path):
    with pytest.raises(FileNotFoundError):
        build_table_from_frozen([299999], cfg2, tmp_path, workers=1)


def test_parallel_matches_serial(cfg2):
    seeds = list(range(5))
    a, _, _ = build_table(seeds, cfg2, workers=1)
    b, _, _ = build_table(seeds, cfg2, workers=2)
    for k in a:
        assert np.array_equal(a[k], b[k]), k


def test_counts_add_up(cfg2):
    _, objs, c = build_table(range(10), cfg2, workers=1)
    assert c["objects"] == len(objs) == c["never_hit"] + c["below_min_points"] + c["classified"]


def test_cached_table_roundtrip(cfg2, tmp_path):
    seeds = list(range(3))
    a = cached_table("t", seeds, cfg2, tmp_path, workers=1)
    b = cached_table("t", seeds, cfg2, tmp_path, workers=1)  # 第二次读缓存
    assert len(list(tmp_path.glob("t_*.npz"))) == 1
    assert a[2] == b[2] and np.array_equal(a[1], b[1])
    for k in a[0]:
        assert np.array_equal(a[0][k], b[0][k]), k
