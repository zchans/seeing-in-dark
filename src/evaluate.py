"""指标、按点数分箱的准确率曲线、混淆矩阵、显著性检验（McNemar、按房间配对 bootstrap、Holm 校正）。"""
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from scipy.stats import binom  # noqa: E402
from sklearn.metrics import confusion_matrix  # noqa: E402

TEXT = "#0b0b0b"
TEXT_MUTED = "#52514e"
GRID = "#e4e3df"
SERIES = "#2a78d6"   # 单系列：参考调色板第 1 槽（蓝）
SERIES_COLORS = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100")  # 多系列按调色板固定顺序取色
SERIES_MARKERS = ("o", "s", "^", "D")
SEQ_CMAP = ["#ffffff", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]


def wilson_ci(k, n, z=1.96):
    """二项比例的 Wilson 置信区间；n = 0 时返回 (nan, nan)。"""
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    denom = 1 + z ** 2 / n
    center = (p + z ** 2 / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / denom
    return center - half, center + half


def bin_edges_from_config(edges):
    """配置中最后一个边界写 null，表示正无穷。"""
    return [np.inf if e is None else float(e) for e in edges]


def _subset_stats(y_true, y_pred):
    """一个子集上的 n、准确率、Wilson 区间、多数类基线、按类平均的召回率。

    多数类基线：全部预测为该子集里最常见的真实类别所得的准确率。
    按类平均的召回率只对子集里出现过的类别取平均。两者用于比较类别构成不同的子集。
    """
    n = len(y_true)
    k = int((y_true == y_pred).sum())
    lo_ci, hi_ci = wilson_ci(k, n)
    if n == 0:
        nan = float("nan")
        return {"n": 0, "correct": 0, "acc": nan, "ci_lo": nan, "ci_hi": nan,
                "majority_baseline": nan, "balanced_acc": nan}
    classes, counts = np.unique(y_true, return_counts=True)
    recalls = [float((y_pred[y_true == c] == c).mean()) for c in classes]
    return {"n": n, "correct": k, "acc": k / n, "ci_lo": lo_ci, "ci_hi": hi_ci,
            "majority_baseline": float(counts.max() / n), "balanced_acc": float(np.mean(recalls))}


def accuracy_by_bin(y_true, y_pred, values, edges, room_id=None, n_boot=1000, seed=0):
    """按数值（如每个物体的点数）分箱：[edges[i], edges[i+1])。返回每箱的统计。

    给出 room_id 时，每箱另加按房间 bootstrap 的置信区间 boot_lo / boot_hi。
    """
    y_true, y_pred, values = map(np.asarray, (y_true, y_pred, values))
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (values >= lo) & (values < hi)
        row = {"lo": lo, "hi": hi, **_subset_stats(y_true[m], y_pred[m])}
        if room_id is not None:
            row["boot_lo"], row["boot_hi"] = room_bootstrap_ci(y_true[m] == y_pred[m],
                                                               np.asarray(room_id)[m], n_boot, seed)
        rows.append(row)
    return rows


def room_bootstrap_ci(correct, room_id, n_boot=1000, seed=0, level=0.95):
    """按房间重采样的准确率置信区间（百分位法）。

    同一房间的物体不独立（同一个扫描器位置、互相遮挡），所以重采样单位是房间而不是物体。
    correct：每个物体是否分类正确（0/1）；room_id：每个物体所属的房间。
    """
    correct, room_id = np.asarray(correct, float), np.asarray(room_id)
    if len(correct) == 0:
        return float("nan"), float("nan")
    _, inv = np.unique(room_id, return_inverse=True)
    k = np.bincount(inv, weights=correct)
    n = np.bincount(inv).astype(float)
    idx = np.random.default_rng(seed).integers(0, len(k), (n_boot, len(k)))
    acc = k[idx].sum(1) / n[idx].sum(1)
    lo, hi = np.quantile(acc, [(1 - level) / 2, (1 + level) / 2])
    return float(lo), float(hi)


def mcnemar_exact(correct_a, correct_b):
    """精确 McNemar 检验（双侧）：只看两个模型意见不一致的物体。

    b = A 对、B 错的个数，c = A 错、B 对的个数；在“两模型一样好”的原假设下 b ~ Binomial(b + c, 1/2)。
    假设各物体独立；同一房间的物体并不独立，所以结论以 paired_room_bootstrap 为准，本检验作为补充。
    """
    a, b_ = np.asarray(correct_a, bool), np.asarray(correct_b, bool)
    b, c = int((a & ~b_).sum()), int((~a & b_).sum())
    p = 1.0 if b + c == 0 else min(1.0, 2.0 * float(binom.cdf(min(b, c), b + c, 0.5)))
    return {"a_only": b, "b_only": c, "p": p}


def paired_room_bootstrap(correct_a, correct_b, room_id, n_boot=1000, seed=0, level=0.95):
    """两个模型在同一批物体上的准确率差 acc_A - acc_B：按房间重采样的置信区间和双侧 p 值。

    两个模型使用同一组重采样的房间（配对）。p 值 = 2 * min(P(差 <= 0), P(差 >= 0))，取自 bootstrap 分布；
    分辨率为 1 / n_boot，报告时写作“p < 0.001”而不是 0。
    """
    a, b = np.asarray(correct_a, float), np.asarray(correct_b, float)
    room_id = np.asarray(room_id)
    if len(a) == 0:
        nan = float("nan")
        return {"diff": nan, "ci_lo": nan, "ci_hi": nan, "p": nan, "n": 0, "n_rooms": 0}
    _, inv = np.unique(room_id, return_inverse=True)
    ka, kb = np.bincount(inv, weights=a), np.bincount(inv, weights=b)
    n = np.bincount(inv).astype(float)
    idx = np.random.default_rng(seed).integers(0, len(n), (n_boot, len(n)))
    tot = n[idx].sum(1)
    diff = (ka[idx].sum(1) - kb[idx].sum(1)) / tot
    lo, hi = np.quantile(diff, [(1 - level) / 2, (1 + level) / 2])
    p = min(1.0, 2.0 * min(float((diff <= 0).mean()), float((diff >= 0).mean())))
    return {"diff": float(a.mean() - b.mean()), "ci_lo": float(lo), "ci_hi": float(hi), "p": p,
            "n": int(len(a)), "n_rooms": int(len(n))}


def holm(pvalues):
    """Holm–Bonferroni 校正后的 p 值（与输入顺序相同）。用于同一族内的多次比较。"""
    p = np.asarray(pvalues, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        adj[i] = running
    return adj.tolist()


def _bin_label(row):
    lo, hi = int(row["lo"]), row["hi"]
    if np.isinf(hi):
        return f"{lo}+"
    return str(lo) if hi - lo == 1 else f"{lo}–{int(hi) - 1}"


def _style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT_MUTED, labelsize=9)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_accuracy_vs_points(series, path, title, targets=None, xlabel="Points per object",
                            ci_keys=("ci_lo", "ci_hi")):
    """准确率 vs 每个物体点数：点 + ci_keys 指定的 95% 区间，横轴标签含样本量。

    series：{模型名: accuracy_by_bin 的结果}，各模型须使用同一组分箱与同一批测试物体。
    """
    names = list(series)
    keep = [i for i, r in enumerate(series[names[0]]) if r["n"] > 0]
    rows = [series[names[0]][i] for i in keep]
    x = np.arange(len(rows))
    fig, ax = plt.subplots(figsize=(7.4, 4.4), dpi=150)
    _style(ax)
    offsets = np.linspace(-0.18, 0.18, len(names)) if len(names) > 1 else [0.0]
    endpoints = []
    for name, color, marker, dx in zip(names, SERIES_COLORS, SERIES_MARKERS, offsets):
        rs = [series[name][i] for i in keep]
        acc = np.array([r["acc"] for r in rs])
        err = np.array([[r["acc"] - r[ci_keys[0]] for r in rs],
                        [r[ci_keys[1]] - r["acc"] for r in rs]]).reshape(2, -1)
        ax.errorbar(x + dx, acc, yerr=np.maximum(err, 0), color=color, linewidth=2, marker=marker, markersize=7,
                    capsize=4, elinewidth=1.5, label=name)
        if len(acc) and np.isfinite(acc[-1]):
            endpoints.append((acc[-1], x[-1] + dx))
    # 只有一个系列时直接标注末点数值；多个系列的末点通常挤在一起，数值见 metrics.json，身份由图例和标记形状区分
    if len(names) == 1 and endpoints:
        value, px = endpoints[0]
        ax.annotate(f"{value:.0%}", (px, value), xytext=(10, 0), textcoords="offset points",
                    ha="left", va="center", fontsize=8, color=TEXT)
    ax.set_xlim(-0.6, max(len(rows) - 1, 0) + 0.6)
    if len(names) > 1:
        ax.legend(frameon=False, fontsize=9, labelcolor=TEXT, loc="lower right")
    for label, (lo, hi, value) in (targets or {}).items():
        xs = [i for i, r in enumerate(rows) if r["lo"] >= lo and r["hi"] <= hi]
        if xs:
            ax.hlines(value, min(xs) - 0.3, max(xs) + 0.3, colors=TEXT_MUTED, linestyles="--", linewidth=1)
            # 文字靠虚线右端，放在远离该处曲线的一侧，避免压在线或误差棒上
            nearby = [series[name][keep[max(xs)]]["acc"] for name in names]
            finite = [v for v in nearby if np.isfinite(v)]
            below = bool(finite) and np.median(finite) >= value
            ax.annotate(label, (max(xs) + 0.3, value), xytext=(0, -4 if below else 4),
                        textcoords="offset points", ha="right", va="top" if below else "bottom",
                        fontsize=8, color=TEXT_MUTED)
    ax.set_xticks(x, [f"{_bin_label(r)}\nn={r['n']}" for r in rows])
    ax.set_ylim(0, 1.05)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_xlabel(xlabel, color=TEXT, fontsize=10)
    ax.set_ylabel("Accuracy", color=TEXT, fontsize=10)
    ax.set_title(title, color=TEXT, fontsize=11, loc="left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_accuracy_by_condition(series, path, title, xlabel):
    """无序条件的准确率与 95% 区间：模型并排错开，各条件之间不连线。

    各模型共享相同顺序的 label；横轴样本量取自第一个模型。
    """
    names = list(series)
    rows = series[names[0]]
    x = np.arange(len(rows))
    fig, ax = plt.subplots(figsize=(8.4, 4.4), dpi=150)
    _style(ax)
    offsets = np.linspace(-0.27, 0.27, len(names)) if len(names) > 1 else [0.0]
    lower = []
    for name, color, marker, dx in zip(names, SERIES_COLORS, SERIES_MARKERS, offsets):
        rs = series[name]
        acc = np.array([r["acc"] for r in rs])
        lo = np.array([r["ci_lo"] for r in rs])
        hi = np.array([r["ci_hi"] for r in rs])
        lower.extend(lo[np.isfinite(lo)])
        ax.errorbar(x + dx, acc, yerr=np.maximum([acc - lo, hi - acc], 0),
                    color=color, marker=marker, linestyle="none", markersize=7,
                    capsize=4, elinewidth=1.5, label=name)
    # 向下取整到十分位，完整正确时也保留一个十分位的可视范围。
    floor = min(0.9, np.floor(min(lower) * 10) / 10) if lower else 0.0
    ax.set_ylim(max(0.0, floor), 1.0)
    ax.set_xlim(-0.6, max(len(rows) - 1, 0) + 0.6)
    ax.set_xticks(x, [f"{r['label']}\nn={r['n']}" for r in rows])
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_xlabel(xlabel, color=TEXT, fontsize=10)
    ax.set_ylabel("Accuracy", color=TEXT, fontsize=10)
    ax.set_title(title, color=TEXT, fontsize=11, loc="left")
    ax.legend(frameon=False, fontsize=9, labelcolor=TEXT, loc="lower left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_knn_tuning(results, path, title):
    """验证集准确率 vs k；results 为 [{"k", "weights", "val_acc"}]，每种 weights 一条线。"""
    fig, ax = plt.subplots(figsize=(6.4, 3.8), dpi=150)
    _style(ax)
    for weights, color in zip(sorted({r["weights"] for r in results}), SERIES_COLORS):
        rs = sorted((r for r in results if r["weights"] == weights), key=lambda r: r["k"])
        ax.plot([r["k"] for r in rs], [r["val_acc"] for r in rs], color=color, linewidth=2,
                marker="o", markersize=8, label=f"weights = {weights}")
    best = max(results, key=lambda r: r["val_acc"])
    ax.scatter([best["k"]], [best["val_acc"]], s=220, facecolors="none", edgecolors=TEXT, linewidths=1.2)
    ax.text(0.02, 0.04, f"best (ringed): k = {best['k']}, weights = {best['weights']}, {best['val_acc']:.1%}",
            transform=ax.transAxes, fontsize=8, color=TEXT)
    ax.set_xscale("log")
    ks = sorted({r["k"] for r in results})
    ax.set_xticks(ks, [str(k) for k in ks])
    ax.minorticks_off()
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=1))
    ax.set_xlabel("k (number of neighbours)", color=TEXT, fontsize=10)
    ax.set_ylabel("Validation accuracy", color=TEXT, fontsize=10)
    ax.set_title(title, color=TEXT, fontsize=11, loc="left")
    ax.legend(frameon=False, fontsize=9, labelcolor=TEXT)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def accuracy_by_group(y_true, y_pred, groups):
    """按离散分组（如线数）统计准确率与 Wilson 置信区间。"""
    y_true, y_pred, groups = map(np.asarray, (y_true, y_pred, groups))
    out = {}
    for g in sorted(np.unique(groups).tolist(), reverse=True):
        m = groups == g
        k, n = int((y_true[m] == y_pred[m]).sum()), int(m.sum())
        lo, hi = wilson_ci(k, n)
        out[str(g)] = {"n": n, "acc": k / n, "ci_lo": lo, "ci_hi": hi}
    return out


def plot_confusion_matrix(y_true, y_pred, class_names, path, title):
    """行归一化的混淆矩阵；格内同时写比例和计数。"""
    labels = list(range(len(class_names)))
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    frac = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("seq_blue", SEQ_CMAP)
    fig, ax = plt.subplots(figsize=(5.6, 4.8), dpi=150)
    im = ax.imshow(frac, cmap=cmap, vmin=0, vmax=1)
    for i in labels:
        for j in labels:
            ax.text(j, i, f"{frac[i, j]:.0%}\n({cm[i, j]})", ha="center", va="center", fontsize=8,
                    color="#ffffff" if frac[i, j] > 0.55 else TEXT)
    ax.set_xticks(labels, class_names, rotation=30, ha="right")
    ax.set_yticks(labels, class_names)
    ax.tick_params(colors=TEXT_MUTED, labelsize=9, length=0)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.set_xlabel("Predicted", color=TEXT, fontsize=10)
    ax.set_ylabel("True", color=TEXT, fontsize=10)
    ax.set_title(title, color=TEXT, fontsize=11, loc="left")
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, format=matplotlib.ticker.PercentFormatter(1.0))
    cb.outline.set_visible(False)
    cb.ax.tick_params(colors=TEXT_MUTED, labelsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return cm


def plot_differences(rows, path, title, xlabel="Accuracy difference (percentage points)", alpha=0.05):
    """森林图：每行一个配对比较的准确率差与按房间 bootstrap 的 95% 区间。

    rows：[{"label", "diff", "ci_lo", "ci_hi", "p_holm"}]，可夹 {"header": 文本} 作为分组标题。
    Holm 校正后 p < alpha 的比较用实心蓝点，不显著的用空心灰点；右侧写出差值和校正后的 p。
    """
    n = len(rows)
    fig, ax = plt.subplots(figsize=(8.6, 0.34 * n + 1.3), dpi=150)
    _style(ax)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    labels, ys = [], np.arange(n)[::-1]
    finite = [v for r in rows if "header" not in r for v in (r["ci_lo"], r["ci_hi"]) if np.isfinite(v)]
    span = max([abs(v) for v in finite] + [0.01]) * 100
    for y, r in zip(ys, rows):
        if "header" in r:
            labels.append(r["header"])
            continue
        labels.append(r["label"])
        sig = r["p_holm"] < alpha
        d, lo, hi = 100 * r["diff"], 100 * r["ci_lo"], 100 * r["ci_hi"]
        color = SERIES if sig else TEXT_MUTED
        ax.errorbar([d], [y], xerr=[[max(d - lo, 0)], [max(hi - d, 0)]], color=color, marker="o", markersize=6,
                    markerfacecolor=color if sig else "white", capsize=3, elinewidth=1.4, linestyle="none")
        p_txt = "p < 0.001" if r["p_holm"] < 0.001 else f"p = {r['p_holm']:.3f}"
        ax.annotate(f"{d:+.1f}  ({p_txt})", (span * 1.12, y), ha="left", va="center", fontsize=8,
                    color=TEXT if sig else TEXT_MUTED, annotation_clip=False)
    ax.axvline(0, color=TEXT_MUTED, linewidth=1)
    ax.set_xlim(-span * 1.1, span * 1.1)
    ax.set_yticks(ys, labels)
    for tick, r in zip(ax.get_yticklabels(), rows):
        tick.set_color(TEXT if "header" not in r else TEXT_MUTED)
        if "header" in r:
            tick.set_fontweight("bold")
    ax.set_xlabel(xlabel, color=TEXT, fontsize=10)
    ax.set_title(title, color=TEXT, fontsize=11, loc="left")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_learning_curve(series, path, title, xlabel="Training rooms", ylabel="Accuracy"):
    """准确率 vs 训练房间数（对数横轴）。series：{名称: [{"x", "acc", "ci_lo", "ci_hi"}]}。"""
    fig, ax = plt.subplots(figsize=(7.6, 4.2), dpi=150)
    _style(ax)
    xs = sorted({r["x"] for rs in series.values() for r in rs})
    for (name, rs), color, marker in zip(series.items(), SERIES_COLORS, SERIES_MARKERS):
        rs = sorted(rs, key=lambda r: r["x"])
        acc = np.array([r["acc"] for r in rs])
        err = np.maximum([acc - [r["ci_lo"] for r in rs], [r["ci_hi"] for r in rs] - acc], 0)
        ax.errorbar([r["x"] for r in rs], acc, yerr=err, color=color, marker=marker, linewidth=2, markersize=6,
                    capsize=3, elinewidth=1.2, label=name)
    ax.set_xscale("log")
    ax.set_xticks(xs, [str(x) for x in xs])
    ax.minorticks_off()
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_xlabel(xlabel, color=TEXT, fontsize=10)
    ax.set_ylabel(ylabel, color=TEXT, fontsize=10)
    ax.set_title(title, color=TEXT, fontsize=11, loc="left")
    ax.legend(frameon=False, fontsize=9, labelcolor=TEXT, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def standardized_difference(correct, exposed, strata, room_id, n_boot=1000, seed=0):
    """“暴露组”与“对照组”在相同分层构成下的准确率差（直接标准化），按房间 bootstrap。

    用于回答“点数相同时，遮挡本身让准确率降低多少”：exposed 为被遮挡，strata 为点数箱。
    对照组各层的准确率按暴露组的分层构成加权：diff = acc(暴露) − Σ_s w_s · acc_s(对照)，w_s 为暴露组落在第 s 层的比例。
    对照组没有样本的层同时从两组里去掉（每个 bootstrap 重复各自判断）。
    返回 diff、95% 区间、双侧 p 值、粗差（不分层）、各层计数。
    """
    correct, exposed = np.asarray(correct, float), np.asarray(exposed, bool)
    strata, room_id = np.asarray(strata), np.asarray(room_id)
    levels = np.unique(strata)
    _, room = np.unique(room_id, return_inverse=True)
    n_rooms = room.max() + 1 if len(room) else 0
    s_idx = np.searchsorted(levels, strata)
    shape = (n_rooms, len(levels))
    sums = {}
    for name, g in (("e", exposed), ("u", ~exposed)):
        k, n = np.zeros(shape), np.zeros(shape)
        np.add.at(k, (room[g], s_idx[g]), correct[g])
        np.add.at(n, (room[g], s_idx[g]), 1.0)
        sums[name] = (k, n)

    def estimate(rows):
        ke, ne = sums["e"][0][rows].sum(0), sums["e"][1][rows].sum(0)
        ku, nu = sums["u"][0][rows].sum(0), sums["u"][1][rows].sum(0)
        ok = (nu > 0) & (ne > 0)
        if not ok.any():
            return float("nan")
        w = ne[ok] / ne[ok].sum()
        return float(ke[ok].sum() / ne[ok].sum() - np.sum(w * ku[ok] / nu[ok]))

    point = estimate(np.arange(n_rooms))
    idx = np.random.default_rng(seed).integers(0, n_rooms, (n_boot, n_rooms))
    boots = np.array([estimate(r) for r in idx])
    boots = boots[np.isfinite(boots)]
    lo, hi = np.quantile(boots, [0.025, 0.975]) if len(boots) else (float("nan"),) * 2
    p = min(1.0, 2.0 * min(float((boots <= 0).mean()), float((boots >= 0).mean()))) if len(boots) else float("nan")
    crude = float(correct[exposed].mean() - correct[~exposed].mean()) if exposed.any() and (~exposed).any() else float("nan")
    by_stratum = [{"stratum": lv.item() if hasattr(lv, "item") else lv,
                   "exposed_n": int((exposed & (strata == lv)).sum()),
                   "exposed_acc": float(correct[exposed & (strata == lv)].mean()) if (exposed & (strata == lv)).any() else float("nan"),
                   "unexposed_n": int((~exposed & (strata == lv)).sum()),
                   "unexposed_acc": float(correct[~exposed & (strata == lv)].mean()) if (~exposed & (strata == lv)).any() else float("nan")}
                  for lv in levels]
    return {"diff": point, "ci_lo": float(lo), "ci_hi": float(hi), "p": p, "crude_diff": crude,
            "n_exposed": int(exposed.sum()), "n_unexposed": int((~exposed).sum()), "by_stratum": by_stratum}


# ---- 概率校准 -----------------------------------------------------------------

def expected_calibration_error(proba, y, n_bins=15):
    """最高类别概率的 ECE（等宽分箱）：Σ_b (n_b / n) · |acc_b − conf_b|。

    proba：(n, k) 各类概率，列顺序与类别 0..k-1 一致；y：(n,) 真实类别。
    返回 (ECE, 每箱 [{lo, hi, n, conf, acc}])。
    """
    proba, y = np.asarray(proba, float), np.asarray(y)
    conf = proba.max(1)
    correct = proba.argmax(1) == y
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(conf, edges[1:-1]), 0, n_bins - 1)
    rows, ece = [], 0.0
    for b in range(n_bins):
        m = idx == b
        if not m.any():
            rows.append({"lo": edges[b], "hi": edges[b + 1], "n": 0, "conf": float("nan"), "acc": float("nan")})
            continue
        c, a = float(conf[m].mean()), float(correct[m].mean())
        ece += m.mean() * abs(a - c)
        rows.append({"lo": edges[b], "hi": edges[b + 1], "n": int(m.sum()), "conf": c, "acc": a})
    return float(ece), rows


def multiclass_brier(proba, y):
    """多类 Brier 分数：Σ_k (p_k − 1[y = k])² 的平均。"""
    proba = np.asarray(proba, float)
    onehot = np.eye(proba.shape[1])[np.asarray(y)]
    return float(((proba - onehot) ** 2).sum(1).mean())


def plot_reliability(series, path, title):
    """可靠性图：横轴为预测置信度（最高类别概率），纵轴为该箱的实际准确率；对角线为完美校准。

    series：{名称: (ECE, expected_calibration_error 的分箱结果)}；点的面积与样本量成正比。
    """
    fig, ax = plt.subplots(figsize=(6.4, 5.6), dpi=150)
    _style(ax)
    ax.plot([0, 1], [0, 1], color=TEXT_MUTED, linestyle="--", linewidth=1)
    total = max(sum(r["n"] for r in next(iter(series.values()))[1]), 1)
    for (name, (ece, rows)), color, marker in zip(series.items(), SERIES_COLORS, SERIES_MARKERS):
        rs = [r for r in rows if r["n"] > 0]
        ax.plot([r["conf"] for r in rs], [r["acc"] for r in rs], color=color, linewidth=1.5, alpha=0.8)
        ax.scatter([r["conf"] for r in rs], [r["acc"] for r in rs], s=[12 + 300 * r["n"] / total for r in rs],
                   color=color, marker=marker, label=f"{name} (ECE {ece:.1%})", zorder=3)
    ax.set_xlim(0.2, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_xlabel("Predicted confidence (highest class probability)", color=TEXT, fontsize=10)
    ax.set_ylabel("Actual accuracy", color=TEXT, fontsize=10)
    ax.set_title(title, color=TEXT, fontsize=11, loc="left")
    ax.legend(frameon=False, fontsize=9, labelcolor=TEXT, loc="upper left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
