"""点云可视化：黑色背景，物体点按类别着色，墙和地面用暗灰色。

5 类颜色取参考调色板暗色模式的前 5 个槽位（固定顺序）。5 种颜色无法在散点图中
两两都可区分，所以每个物体旁边都直接标注类别名，类别不只靠颜色识别。
"""
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

CLASS_COLORS = ("#3987e5", "#d95926", "#199e70", "#c98500", "#d55181")
BACKGROUND = "#000000"
STRUCTURE = "#3a3a38"
TEXT = "#f0efec"
TEXT_MUTED = "#c3c2b7"
MAX_STRUCTURE_POINTS = 15000


def _split_points(scan, rng):
    is_obj = scan["object_id"] >= 0
    struct = scan["points"][~is_obj]
    if len(struct) > MAX_STRUCTURE_POINTS:
        struct = struct[rng.choice(len(struct), MAX_STRUCTURE_POINTS, replace=False)]
    return is_obj, struct


def _draw(ax, scan, room, class_names, top_view, label_objects=True):
    rng = np.random.default_rng(0)
    is_obj, struct = _split_points(scan, rng)
    xyz = (0, 1) if top_view else (0, 1, 2)
    ax.scatter(*struct[:, xyz].T, s=0.3, c=STRUCTURE, linewidths=0)
    for obj in room.objects:
        pts = scan["points"][scan["object_id"] == obj.object_id]
        if len(pts):
            ax.scatter(*pts[:, xyz].T, s=2.5 if top_view else 1.5, c=CLASS_COLORS[obj.class_id], linewidths=0)
        if label_objects:
            anchor = obj.center + np.array([0, 0, obj.height + 0.15])
            ax.text(*anchor[list(xyz)], f"{class_names[obj.class_id]} ({len(pts)})",
                    color=TEXT, fontsize=6, ha="center")
    o = scan["origin"]
    ax.scatter(*o[list(xyz)], s=40, c=TEXT, marker="x", linewidths=1.5)


def _dark_axes(ax):
    ax.set_facecolor(BACKGROUND)
    ax.tick_params(colors=TEXT_MUTED, labelsize=7)
    for spine in getattr(ax, "spines", {}).values():
        spine.set_color(STRUCTURE)


def _legend(fig, class_names):
    handles = [plt.Line2D([], [], marker="o", linestyle="", color=c, label=n, markersize=6)
               for n, c in zip(class_names, CLASS_COLORS)]
    handles.append(plt.Line2D([], [], marker="x", linestyle="", color=TEXT, label="scanner", markersize=6))
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False,
               labelcolor=TEXT, fontsize=8)


def plot_room_scan(scan, room, class_names, path):
    """单个房间：左为 3D 视角，右为俯视图。"""
    fig = plt.figure(figsize=(11, 5.2), dpi=150, facecolor=BACKGROUND)
    ax3 = fig.add_subplot(1, 2, 1, projection="3d")
    ax3.set_facecolor(BACKGROUND)
    ax3.xaxis.set_pane_color((0, 0, 0, 1))
    ax3.yaxis.set_pane_color((0, 0, 0, 1))
    ax3.zaxis.set_pane_color((0, 0, 0, 1))
    _draw(ax3, scan, room, class_names, top_view=False)
    ax3.set_box_aspect(tuple(room.size))  # 传副本：set_box_aspect 会原地修改传入的数组
    ax3.set_xlim(0, room.size[0])
    ax3.set_ylim(0, room.size[1])
    ax3.set_zlim(0, room.size[2])
    ax3.view_init(elev=30, azim=-60)
    ax3.tick_params(colors=TEXT_MUTED, labelsize=6)
    ax2 = fig.add_subplot(1, 2, 2)
    _dark_axes(ax2)
    _draw(ax2, scan, room, class_names, top_view=True)
    ax2.set_aspect("equal")
    ax2.set_xlim(0, room.size[0])
    ax2.set_ylim(0, room.size[1])
    n_obj = int((scan["object_id"] >= 0).sum())
    fig.suptitle(f"Room {room.room_id}: {len(scan['points'])} points, {n_obj} on objects",
                 color=TEXT, fontsize=10, x=0.02, ha="left")
    _legend(fig, class_names)
    fig.savefig(path, facecolor=BACKGROUND)
    plt.close(fig)


def plot_room_grid(scans, rooms, class_names, path, ncols=5):
    """多个房间的俯视图拼图。"""
    nrows = int(np.ceil(len(rooms) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.2 * ncols, 3.4 * nrows + 0.4), dpi=130,
                             facecolor=BACKGROUND)
    for ax in np.ravel(axes):
        ax.set_visible(False)
    for ax, scan, room in zip(np.ravel(axes), scans, rooms):
        ax.set_visible(True)
        _dark_axes(ax)
        _draw(ax, scan, room, class_names, top_view=True)
        ax.set_aspect("equal")
        ax.set_xlim(0, room.size[0])
        ax.set_ylim(0, room.size[1])
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(f"room {room.room_id}", color=TEXT_MUTED, fontsize=8)
    _legend(fig, class_names)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.95, bottom=0.06, wspace=0.05, hspace=0.15)
    fig.savefig(path, facecolor=BACKGROUND)
    plt.close(fig)


# ---- Demo：分步图、多房间拼图、扫描动画 ---------------------------------------------------

CLUSTER_COLORS = ("#8fb8de", "#e0a96d", "#9fd3a8", "#d6a2c8", "#c9c27a", "#88cfd0", "#e39a9a", "#b3a6e6")
RAW_POINT = "#d8d6cf"
WRONG = "#ff8a80"


def _top_axes(ax, room_size):
    _dark_axes(ax)
    ax.set_aspect("equal")
    ax.set_xlim(0, room_size[0])
    ax.set_ylim(0, room_size[1])
    ax.set_xticks(range(int(room_size[0]) + 1))
    ax.set_yticks(range(int(room_size[1]) + 1))


def _class_color(label, class_names):
    return CLASS_COLORS[list(class_names).index(label)]


def _draw_detections(ax, result, class_names, room=None, fontsize=7, show_truth=True):
    """预测结果：每组点按预测类别着色，旁边写“类别 概率 / 相对扫描器的位置”；分错的组另写真值。"""
    for d in result.detections:
        ax.scatter(*d.points[:, :2].T, s=3, c=_class_color(d.label, class_names), linewidths=0)
        lines = [f"{d.label} {d.prob:.0%}", f"({d.offset[0]:+.1f}, {d.offset[1]:+.1f}) m"]
        color = TEXT
        if show_truth and d.matched_object >= 0 and not d.correct:
            lines.append(f"wrong: is {d.true_label}")
            color = WRONG
        elif show_truth and d.matched_object < 0:
            lines.append("no object here")
            color = WRONG
        top = d.points[:, 1].max()
        ax.text(d.centroid[0], top + 0.12, "\n".join(lines), color=color, fontsize=fontsize, ha="center", va="bottom",
                linespacing=1.15)
    if show_truth and room is not None:
        for k, label, n in result.missed:
            obj = room.objects[k]
            ax.add_patch(plt.Circle(obj.center[:2], obj.footprint_radius, fill=False, ls="--", lw=0.8, ec=WRONG))
            ax.text(obj.center[0], obj.center[1] - obj.footprint_radius - 0.1, f"missed {label} ({n} pts)",
                    color=WRONG, fontsize=fontsize, ha="center", va="top")
    ax.scatter(*result.origin[:2], s=50, c=TEXT, marker="x", linewidths=1.6)


def plot_demo_steps(scan, result, class_names, room_size, path=None, room=None, title=None):
    """四步：原始扫描 → 去掉地面和墙 → DBSCAN 分组 → 分类。返回 Figure（path 为 None 时不保存）。"""
    fig, axes = plt.subplots(1, 4, figsize=(17, 5.0), dpi=150, facecolor=BACKGROUND)
    rng = np.random.default_rng(0)
    pts = scan["points"]
    idx = rng.choice(len(pts), min(len(pts), 25000), replace=False)
    kept = pts[result.keep]
    n_groups = len(np.unique(result.cluster_ids[result.cluster_ids >= 0]))
    titles = [f"1. Raw scan: {len(pts):,} returns",
              f"2. Remove floor and walls: {len(kept):,} left",
              f"3. Group points (DBSCAN): {n_groups} groups",
              f"4. Classify each group: {len(result.detections)} objects"]
    for ax, t in zip(axes, titles):
        _top_axes(ax, room_size)
        ax.set_title(t, color=TEXT, fontsize=10, loc="left")
    axes[0].scatter(*pts[idx, :2].T, s=0.4, c=RAW_POINT, linewidths=0)
    axes[1].scatter(*kept[:, :2].T, s=1.2, c=RAW_POINT, linewidths=0)
    noise = result.cluster_ids < 0
    axes[2].scatter(*kept[noise, :2].T, s=0.8, c=STRUCTURE, linewidths=0)
    for i, c in enumerate(np.unique(result.cluster_ids[~noise])):
        axes[2].scatter(*kept[result.cluster_ids == c, :2].T, s=2.5, c=CLUSTER_COLORS[i % len(CLUSTER_COLORS)],
                        linewidths=0)
    _draw_detections(axes[3], result, class_names, room)
    for ax in axes[:3]:
        ax.scatter(*result.origin[:2], s=50, c=TEXT, marker="x", linewidths=1.6)
    _legend(fig, class_names)
    if title:
        fig.suptitle(title, color=TEXT, fontsize=11, x=0.01, ha="left")
    fig.subplots_adjust(left=0.02, right=0.99, top=0.86, bottom=0.12, wspace=0.12)
    if path is not None:
        fig.savefig(path, facecolor=BACKGROUND)
        plt.close(fig)
    return fig


def plot_demo_grid(results, rooms, class_names, path, ncols=3, title=None):
    """多个房间的最终结果（俯视），每格标出找到、分对、漏检的个数。"""
    nrows = int(np.ceil(len(results) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.6 * ncols, 5.6 * nrows + 0.6), dpi=130, facecolor=BACKGROUND)
    for ax in np.ravel(axes):
        ax.set_visible(False)
    for ax, r, room in zip(np.ravel(axes), results, rooms):
        ax.set_visible(True)
        _top_axes(ax, room.size)
        _draw_detections(ax, r, class_names, room, fontsize=6.5)
        ok = sum(d.correct for d in r.detections)
        ax.set_title(f"room {r.room_id}: {ok} of {r.gt_objects} objects correct, {len(r.missed)} missed",
                     color=TEXT_MUTED, fontsize=9, loc="left")
    _legend(fig, class_names)
    if title:
        fig.suptitle(title, color=TEXT, fontsize=11, x=0.01, ha="left")
    fig.subplots_adjust(left=0.02, right=0.99, top=0.93, bottom=0.06, wspace=0.08, hspace=0.18)
    fig.savefig(path, facecolor=BACKGROUND)
    plt.close(fig)


def animate_demo(scan, result, class_names, room_size, path_gif, path_mp4=None, fps=12, sweep_frames=48,
                 hold_frames=24, title=None):
    """扫描动画（俯视）：扫描线旋转一周、点逐渐出现 → 地面和墙淡出 → 分组 → 逐个标出类别。

    写 GIF；给出 path_mp4 且系统有 ffmpeg 时另写 MP4（便于剪辑视频）。返回帧数。
    """
    from matplotlib import animation

    rng = np.random.default_rng(0)
    pts, origin = scan["points"], result.origin
    kept_idx = np.flatnonzero(result.keep)
    removed_idx = np.flatnonzero(~result.keep)
    removed_idx = rng.choice(removed_idx, min(len(removed_idx), 15000), replace=False) if len(removed_idx) else removed_idx
    az = np.mod(np.arctan2(pts[:, 1] - origin[1], pts[:, 0] - origin[0]), 2 * np.pi)
    kept = pts[kept_idx]
    groups = np.unique(result.cluster_ids[result.cluster_ids >= 0])
    fade_frames, group_frames, per_label = 8, 8, 6
    n_labels = len(result.detections)
    total = sweep_frames + fade_frames + group_frames + per_label * n_labels + hold_frames
    reach = float(np.hypot(*room_size[:2]))

    fig, ax = plt.subplots(figsize=(6.4, 6.9), dpi=110, facecolor=BACKGROUND)
    fig.subplots_adjust(left=0.08, right=0.97, top=0.88, bottom=0.06)

    def draw(f):
        ax.clear()
        _top_axes(ax, room_size)
        ax.scatter(*origin[:2], s=60, c=TEXT, marker="x", linewidths=1.8, zorder=5)
        if f < sweep_frames:
            theta = 2 * np.pi * (f + 1) / sweep_frames
            for idx in (removed_idx, kept_idx):
                m = az[idx] <= theta
                ax.scatter(*pts[idx[m], :2].T, s=0.6, c=RAW_POINT, linewidths=0)
            ax.plot([origin[0], origin[0] + reach * np.cos(theta)], [origin[1], origin[1] + reach * np.sin(theta)],
                    color=TEXT, lw=0.8, alpha=0.6)
            caption = "1. Scanning: 32 laser lines sweep 360°"
        elif f < sweep_frames + fade_frames:
            a = 1 - (f - sweep_frames + 1) / fade_frames
            ax.scatter(*pts[removed_idx, :2].T, s=0.6, c=RAW_POINT, linewidths=0, alpha=max(a, 0))
            ax.scatter(*kept[:, :2].T, s=1.2, c=RAW_POINT, linewidths=0)
            caption = "2. Removing floor and walls (RANSAC planes)"
        elif f < sweep_frames + fade_frames + group_frames:
            noise = result.cluster_ids < 0
            ax.scatter(*kept[noise, :2].T, s=0.8, c=STRUCTURE, linewidths=0)
            for i, c in enumerate(groups):
                ax.scatter(*kept[result.cluster_ids == c, :2].T, s=2.5, c=CLUSTER_COLORS[i % len(CLUSTER_COLORS)],
                           linewidths=0)
            caption = f"3. Grouping nearby points: {len(groups)} groups"
        else:
            shown = min(n_labels, (f - sweep_frames - fade_frames - group_frames) // per_label + 1)
            partial = type(result)(result.room_id, origin, result.keep, result.cluster_ids,
                                   result.detections[:shown], result.missed if shown == n_labels else [],
                                   result.gt_objects)
            noise = result.cluster_ids < 0
            ax.scatter(*kept[noise, :2].T, s=0.8, c=STRUCTURE, linewidths=0)
            _draw_detections(ax, partial, class_names, None, fontsize=7.5, show_truth=False)
            caption = f"4. Shape of each group: {shown} of {n_labels}"
        ax.set_title(caption, color=TEXT, fontsize=11, loc="left")
        if title:
            fig.suptitle(title, color=TEXT_MUTED, fontsize=9, x=0.08, ha="left")
        return []

    anim = animation.FuncAnimation(fig, draw, frames=total, interval=1000 / fps, blit=False)
    anim.save(path_gif, writer=animation.PillowWriter(fps=fps), savefig_kwargs={"facecolor": BACKGROUND})
    if path_mp4 is not None and animation.FFMpegWriter.isAvailable():
        anim.save(path_mp4, writer=animation.FFMpegWriter(fps=fps, bitrate=2400), savefig_kwargs={"facecolor": BACKGROUND})
    plt.close(fig)
    return total
