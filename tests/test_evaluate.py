import math

import matplotlib
import numpy as np
import pytest

from src.evaluate import accuracy_by_bin, bin_edges_from_config, plot_accuracy_vs_points, wilson_ci


def test_wilson_known_value():
    lo, hi = wilson_ci(50, 100)
    assert lo == pytest.approx(0.4038, abs=1e-4) and hi == pytest.approx(0.5962, abs=1e-4)


def test_wilson_empty():
    assert all(math.isnan(v) for v in wilson_ci(0, 0))


def test_accuracy_by_bin_counts():
    edges = bin_edges_from_config([5, 10, 20, None])
    y = np.array([0, 0, 1, 1, 2, 2])
    pred = np.array([0, 1, 1, 1, 2, 0])
    n_pts = np.array([5, 9, 10, 19, 20, 1000])
    rows = accuracy_by_bin(y, pred, n_pts, edges)
    assert [r["n"] for r in rows] == [2, 2, 2]
    assert [r["correct"] for r in rows] == [1, 2, 1]
    assert np.isinf(rows[-1]["hi"])


def test_points_below_first_edge_not_counted():
    rows = accuracy_by_bin([0], [0], [3], bin_edges_from_config([5, None]))
    assert rows[0]["n"] == 0 and math.isnan(rows[0]["acc"])


def test_plot_accuracy_vs_points(tmp_path):
    rows = accuracy_by_bin([0, 1, 1], [0, 1, 0], [6, 30, 300], bin_edges_from_config([5, 10, 50, None]))
    path = tmp_path / "acc.png"
    plot_accuracy_vs_points({"A": rows, "B": rows}, path, "test", {"target": (50, np.inf, 0.9)})
    assert path.stat().st_size > 0


def test_accuracy_by_bin_class_metrics_and_bootstrap():
    rows = accuracy_by_bin([0, 0, 0, 1, 1, 2], [0, 0, 1, 0, 1, 2],
                           [10, 11, 12, 13, 20, 21], [10, 20, 30, 40],
                           room_id=[1, 1, 2, 2, 3, 3], n_boot=200)
    assert [r['majority_baseline'] for r in rows[:2]] == [0.75, 0.5]
    assert rows[0]['balanced_acc'] == pytest.approx(1 / 3)
    assert rows[1]['balanced_acc'] == 1.0
    for row in rows[:2]:
        assert 0 <= row['boot_lo'] <= row['acc'] <= row['boot_hi'] <= 1
    for key in ('majority_baseline', 'balanced_acc', 'boot_lo', 'boot_hi'):
        assert math.isnan(rows[2][key])


def test_room_bootstrap_ci():
    from src.evaluate import room_bootstrap_ci

    correct = np.repeat([0, 1, 0, 1, 0, 1, 0, 1], 20)
    rooms = np.repeat(np.arange(8), 20)
    a = room_bootstrap_ci(correct, rooms, n_boot=1000, seed=42)
    assert a == room_bootstrap_ci(correct, rooms, n_boot=1000, seed=42)
    assert a[0] < correct.mean() < a[1]
    lo, hi = wilson_ci(correct.sum(), len(correct))
    assert a[1] - a[0] > hi - lo
    assert room_bootstrap_ci(np.ones(160), rooms) == (1.0, 1.0)
    assert all(math.isnan(v) for v in room_bootstrap_ci([], []))


def test_plot_four_series_with_bootstrap(tmp_path, monkeypatch):
    import matplotlib.pyplot as plt
    from src.evaluate import TEXT

    captured = []
    close = plt.close
    monkeypatch.setattr(plt, 'close', lambda fig: (captured.append(fig), close(fig)))
    series = {}
    for i, name in enumerate(('KNN', 'Random forest', 'Gradient boosting', 'MLP')):
        series[name] = [dict(lo=lo, hi=hi, n=n, acc=acc, boot_lo=acc - 0.04,
                             boot_hi=min(1, acc + 0.04))
                        for lo, hi, n, acc in [(0, 1, 0, 0.0), (1, 2, 20, 0.6),
                                              (10, 20, 100, 0.8), (200, np.inf, 200, 0.97 + i * 0.005)]]
    series['MLP'][1]['acc'] = np.nan
    path = tmp_path / 'four.png'
    plot_accuracy_vs_points(series, path, 'Four models', xlabel='Scan lines hitting the object',
                            ci_keys=('boot_lo', 'boot_hi'))
    assert path.stat().st_size > 0
    fig = captured[-1]
    ax = fig.axes[0]
    assert [t.get_text().split('\n')[0] for t in ax.get_xticklabels()] == ['1', '10–19', '200+']
    assert ax.get_xlabel() == 'Scan lines hitting the object'
    assert len({c.lines[0].get_marker() for c in ax.containers}) == 4
    # 多个系列时不逐点写数值（数值见 metrics.json），身份靠图例 + 标记形状
    assert len(ax.texts) == 0
    assert [t.get_text() for t in ax.get_legend().get_texts()] == list(series)
    assert all(matplotlib.colors.to_hex(t.get_color()) == TEXT for t in ax.get_legend().get_texts())


def test_plot_accuracy_by_condition(tmp_path, monkeypatch):
    import matplotlib.pyplot as plt
    from src.evaluate import plot_accuracy_by_condition

    captured = []
    close = plt.close
    monkeypatch.setattr(plt, 'close', lambda fig: (captured.append(fig), close(fig)))
    series = {name: [dict(label=label, n=100, acc=0.9 + i * 0.01, ci_lo=0.86, ci_hi=0.98)
                     for label in ('clean → clean', 'clean → noisy', 'noisy → noisy')]
              for i, name in enumerate(('KNN', 'Random forest', 'Gradient boosting', 'MLP'))}
    path = tmp_path / 'conditions.png'
    plot_accuracy_by_condition(series, path, 'Noise transfer', 'Training scans → test scans')
    assert path.stat().st_size > 0
    fig = captured[-1]
    ax = fig.axes[0]
    assert ax.get_ylim() == pytest.approx((0.8, 1.0))
    assert not ax.texts
    assert len(ax.containers) == 4
    assert all(c.lines[0].get_linestyle() == 'None' for c in ax.containers)
    assert [t.get_text() for t in ax.get_xticklabels()] == [f'{r["label"]}\nn=100' for r in series['KNN']]


# ---- 显著性检验 ----------------------------------------------------------------

from src.evaluate import holm, mcnemar_exact, paired_room_bootstrap  # noqa: E402


def test_mcnemar_counts_and_known_p():
    # A 对 B 错 8 个，A 错 B 对 2 个：双侧精确 p = 2 * P(X <= 2 | n=10, 1/2) = 112/1024
    a = np.array([1] * 8 + [0] * 2 + [1] * 5, bool)
    b = np.array([0] * 8 + [1] * 2 + [1] * 5, bool)
    r = mcnemar_exact(a, b)
    assert (r["a_only"], r["b_only"]) == (8, 2)
    assert r["p"] == pytest.approx(112 / 1024)


def test_mcnemar_identical_models():
    a = np.array([1, 0, 1], bool)
    assert mcnemar_exact(a, a)["p"] == 1.0


def test_paired_bootstrap_identical_is_zero_and_not_significant():
    rng = np.random.default_rng(0)
    c = rng.random(300) < 0.8
    rooms = np.repeat(np.arange(60), 5)
    r = paired_room_bootstrap(c, c, rooms, n_boot=200)
    assert r["diff"] == 0 and r["ci_lo"] == 0 and r["ci_hi"] == 0 and r["p"] == 1.0
    assert r["n_rooms"] == 60


def test_paired_bootstrap_detects_clear_difference():
    rng = np.random.default_rng(1)
    rooms = np.repeat(np.arange(100), 5)
    a = rng.random(500) < 0.95
    b = a & (rng.random(500) < 0.7)   # B 只会在 A 对的基础上再错
    r = paired_room_bootstrap(a, b, rooms, n_boot=500)
    assert r["diff"] > 0.2 and r["ci_lo"] > 0 and r["p"] < 0.01


def test_paired_bootstrap_resamples_rooms_not_objects():
    # 每个房间内的物体全对或全错：按房间重采样的区间应比按物体的 Wilson 区间宽
    rooms = np.repeat(np.arange(20), 10)
    a = np.repeat(np.arange(20) % 2 == 0, 10)
    b = np.zeros(200, bool)
    r = paired_room_bootstrap(a, b, rooms, n_boot=1000)
    lo, hi = wilson_ci(100, 200)
    assert (r["ci_hi"] - r["ci_lo"]) > (hi - lo)


def test_holm_known_values():
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert holm([0.5]) == [0.5]
    assert holm([0.2, 0.9]) == pytest.approx([0.4, 0.9])


from src.evaluate import standardized_difference  # noqa: E402


def test_standardized_difference_removes_confounding():
    # 准确率只取决于层（点数），与是否暴露无关；暴露组集中在难的层，所以粗差为负、标准化差约为 0
    rng = np.random.default_rng(0)
    n = 6000
    strata = rng.integers(0, 2, n)
    exposed = rng.random(n) < np.where(strata == 0, 0.6, 0.1)
    correct = rng.random(n) < np.where(strata == 0, 0.6, 0.95)
    rooms = np.arange(n) // 6
    r = standardized_difference(correct, exposed, strata, rooms, n_boot=300)
    assert r["crude_diff"] < -0.15
    assert abs(r["diff"]) < 0.03 and r["ci_lo"] < 0 < r["ci_hi"]


def test_standardized_difference_detects_within_stratum_effect():
    rng = np.random.default_rng(1)
    n = 6000
    strata = rng.integers(0, 3, n)
    exposed = rng.random(n) < 0.3
    correct = rng.random(n) < np.where(exposed, 0.7, 0.9)
    r = standardized_difference(correct, exposed, strata, np.arange(n) // 6, n_boot=300)
    assert r["diff"] == pytest.approx(-0.2, abs=0.04) and r["ci_hi"] < 0 and r["p"] < 0.01
    assert sum(s["exposed_n"] + s["unexposed_n"] for s in r["by_stratum"]) == n


def test_standardized_difference_drops_strata_without_controls():
    # 第 1 层只有暴露组：该层不参与比较，结果只由第 0 层决定
    correct = np.array([1, 0, 1, 1, 0, 0], float)
    exposed = np.array([1, 1, 0, 0, 1, 1], bool)
    strata = np.array([0, 0, 0, 0, 1, 1])
    r = standardized_difference(correct, exposed, strata, np.arange(6), n_boot=50)
    assert r["diff"] == pytest.approx(0.5 - 1.0)


from src.evaluate import expected_calibration_error, multiclass_brier  # noqa: E402


def test_ece_zero_for_perfectly_calibrated_and_large_for_overconfident():
    rng = np.random.default_rng(0)
    n = 20000
    conf = rng.uniform(0.4, 1.0, n)
    y = np.zeros(n, int)
    pred = np.where(rng.random(n) < conf, 0, 1)          # 置信度 = 实际正确的概率
    proba = np.zeros((n, 2))
    proba[np.arange(n), pred] = conf
    proba[np.arange(n), 1 - pred] = 1 - conf
    ece, rows = expected_calibration_error(proba, y)
    assert ece < 0.02 and sum(r["n"] for r in rows) == n
    over = np.zeros((n, 2))
    over[np.arange(n), pred] = 0.99
    over[np.arange(n), 1 - pred] = 0.01
    assert expected_calibration_error(over, y)[0] > 0.15


def test_brier_known_values():
    assert multiclass_brier([[1.0, 0.0]], [0]) == 0.0
    assert multiclass_brier([[0.5, 0.5]], [0]) == pytest.approx(0.5)
