"""挑战测试集：布置是否符合设计、互不重叠、可复现，且种子与 train / val / test 不相交。"""
import json
from collections import Counter

import numpy as np
import pytest

from src.challenge import (CATEGORIES, _occlusion_fraction, category_of, challenge_seeds,
                           generate_challenge_room)
from src.config import load_config, repo_root
from src.scan import scan_room


@pytest.fixture(scope="module")
def setup():
    s3 = json.loads((repo_root() / "configs" / "stage3.json").read_text(encoding="utf-8"))
    cfg = load_config(repo_root() / s3["base_config"])
    ccfg = s3["challenge"]
    rooms = {int(s): generate_challenge_room(int(s), cfg, ccfg) for s in challenge_seeds(ccfg)}
    return cfg, ccfg, rooms


def test_seed_range_disjoint_from_splits(setup):
    cfg, ccfg, rooms = setup
    seeds = challenge_seeds(ccfg)
    assert len(seeds) == 5 * ccfg["rooms_per_category"] == len(rooms)
    for lo, hi in cfg["seed_ranges"].values():
        assert not np.any((seeds >= lo) & (seeds < hi))


def test_categories_evenly_assigned(setup):
    _, ccfg, rooms = setup
    counts = Counter(ch.category for ch in rooms.values())
    assert counts == {c: ccfg["rooms_per_category"] for c in CATEGORIES}
    assert all(category_of(s, ccfg) == ch.category for s, ch in rooms.items())


def test_objects_inside_room_and_not_overlapping(setup):
    cfg, ccfg, rooms = setup
    wall = cfg["room"]["wall_clearance"]
    for ch in rooms.values():
        objs = ch.room.objects
        margin = ccfg["crowded"]["gap"] if ch.category == "crowded" else cfg["room"]["margin"]
        for i, a in enumerate(objs):
            c, r = a.center[:2], a.footprint_radius
            assert np.all(c - r >= wall - 1e-9) and np.all(c + r <= ch.room.size[:2] - wall + 1e-9)
            for b in objs[i + 1:]:
                assert np.linalg.norm(c - b.center[:2]) >= r + b.footprint_radius + margin - 1e-6
        for o in objs:
            assert np.linalg.norm(ch.origin[:2] - o.center[:2]) >= o.footprint_radius + cfg["scanner"]["clearance"]
        assert [o.object_id for o in objs] == list(range(len(objs)))
        assert len(ch.roles) == len(ch.kinds) == len(objs)


def test_category_specific_design(setup):
    cfg, ccfg, rooms = setup
    lo_s, hi_s = cfg["objects"]["scale"]
    lo_a, hi_a = cfg["objects"]["aspect"]
    for ch in rooms.values():
        objs = ch.room.objects
        if ch.category == "occlusion":
            assert ch.roles.count("target") == ch.roles.count("occluder") == ccfg["occlusion"]["pairs_per_room"]
            lo_o, hi_o = ccfg["occlusion"]["target_occlusion"]
            for k, role in enumerate(ch.roles):
                if role == "target":
                    assert lo_o <= _occlusion_fraction(ch.room, ch.origin, k, cfg) <= hi_o
        elif ch.category == "far":
            for o in objs:
                assert np.linalg.norm(o.center[:2] - ch.origin[:2]) >= ccfg["far"]["min_distance"]
        elif ch.category == "small":
            assert all(ccfg["small"]["scale"][0] <= o.scale <= ccfg["small"]["scale"][1] for o in objs)
            assert all(o.scale < lo_s for o in objs)
        elif ch.category == "out_of_range":
            for o, kind in zip(objs, ch.kinds):
                aspect = o.height / o.width
                if kind == "large":
                    assert o.scale > hi_s
                else:
                    assert lo_s <= o.scale <= hi_s and (aspect < lo_a or aspect > hi_a)
                    assert kind == ("flat" if aspect < 1 else "tall")


def test_target_classes_roughly_balanced(setup):
    _, _, rooms = setup
    for cat in CATEGORIES:
        counts = Counter(o.shape for ch in rooms.values() if ch.category == cat
                         for o, role in zip(ch.room.objects, ch.roles) if role == "target")
        if cat == "out_of_range":
            # 高宽比超出范围的房间只能用高宽比可变的类别，所以只要求每类都出现
            assert len(counts) == 5
        else:
            assert len(counts) == 5 and max(counts.values()) - min(counts.values()) <= 1


def test_reproducible(setup):
    cfg, ccfg, rooms = setup
    for seed in challenge_seeds(ccfg)[::7]:
        again = generate_challenge_room(int(seed), cfg, ccfg)
        for a, b in zip(again.room.objects, rooms[int(seed)].room.objects):
            assert a.shape == b.shape and np.allclose(a.center, b.center) and a.yaw == b.yaw
        assert np.allclose(again.origin, rooms[int(seed)].origin)


def test_scan_uses_given_origin_and_labels(setup):
    cfg, ccfg, rooms = setup
    seed = int(challenge_seeds(ccfg)[0])
    ch = rooms[seed]
    scan = scan_room(ch.room, np.random.default_rng([seed, 1]), cfg, origin=ch.origin)
    assert np.allclose(scan["origin"], ch.origin)
    classes = np.array([o.class_id for o in ch.room.objects])
    m = scan["object_id"] >= 0
    assert np.all(scan["label"][m] == classes[scan["object_id"][m]])
