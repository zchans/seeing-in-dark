import copy

import numpy as np
import pytest

from src.config import SPLITS, check_disjoint, check_seed_ranges, split_seeds


def test_config_seed_ranges_disjoint(cfg):
    check_seed_ranges(cfg)
    seeds = {s: np.arange(*cfg["seed_ranges"][s]) for s in SPLITS}
    check_disjoint(**seeds)


def test_overlapping_ranges_rejected(cfg):
    bad = copy.deepcopy(cfg)
    bad["seed_ranges"]["test"] = [50000, 150000]
    with pytest.raises(ValueError):
        check_seed_ranges(bad)


def test_pilot_train_and_test_room_ids_disjoint(cfg):
    train = split_seeds(cfg, "train", cfg["pilot"]["n_train"])
    test = split_seeds(cfg, "test", cfg["pilot"]["n_test"])
    assert len(np.intersect1d(train, test)) == 0
    lo, hi = cfg["seed_ranges"]["test"]
    assert ((test >= lo) & (test < hi)).all()


def test_check_disjoint_detects_shared_room():
    with pytest.raises(ValueError):
        check_disjoint(train=np.array([1, 2, 3]), test=np.array([3, 4]))


def test_main_data_seed_splits():
    from src.config import data_seeds, load_config, repo_root

    main = load_config(repo_root() / 'configs' / 'main.json')
    seeds = {name: data_seeds(main, name) for name in ('train', 'val', 'dev', 'test')}
    check_disjoint(**seeds)
    for name in ('val', 'dev'):
        assert main['data'][name]['range'] == 'val'
        lo, hi = main['seed_ranges']['val']
        assert ((lo <= seeds[name]) & (seeds[name] < hi)).all()
    assert np.array_equal(seeds['test'], np.arange(201000, 202000))
    assert not np.intersect1d(seeds['test'], np.arange(200000, 201000)).size


def test_split_seeds_rejects_offset_beyond_range(cfg):
    lo, hi = cfg['seed_ranges']['train']
    with pytest.raises(ValueError):
        split_seeds(cfg, 'train', 1, offset=hi - lo + 1)


def test_apply_condition_preserves_config_and_rejects_unknown_key():
    from src.config import apply_condition, load_config, repo_root

    main = load_config(repo_root() / 'configs' / 'main.json')
    original = copy.deepcopy(main)
    vlp = apply_condition(main, 'vlp16')
    assert vlp['scanner']['sensor'] == 'vlp16'
    assert vlp['scanner']['noise_std'] == 0.03
    assert main == original
    vlp['scanner']['height'][0] = 99
    assert main == original
    main['conditions']['bad'] = {'scanner': {'unknown': 1}}
    with pytest.raises(KeyError, match='unknown'):
        apply_condition(main, 'bad')
