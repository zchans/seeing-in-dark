"""模拟 LiDAR：射线生成与求交，输出点、object_id、label。

传感器参数取自真实传感器预设，依据见 docs/lidar_simulation_basis.md。
"""
import numpy as np
import open3d as o3d

# 墙、地面、天花板的 object_id（负数）；物体的 object_id 从 0 开始
STRUCTURE_IDS = {"floor": -1, "ceiling": -2, "wall_x0": -3, "wall_x1": -3,
                 "wall_y0": -3, "wall_y1": -3}
BACKGROUND_LABEL = -1


def make_ray_directions(n_lines, vfov_deg, n_cols, azimuth_offset=0.0):
    """返回单位方向 (n_lines * n_cols, 3) 和每条射线所属的线号 ring。

    仰角在 vfov 内均匀分布（HDL-32E、VLP-16 的线间隔均为均匀），方位角均匀覆盖 360°。
    """
    elevation = np.deg2rad(np.linspace(vfov_deg[0], vfov_deg[1], n_lines))
    azimuth = azimuth_offset + np.arange(n_cols) * (2.0 * np.pi / n_cols)
    el, az = np.meshgrid(elevation, azimuth, indexing="ij")
    dirs = np.stack([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)], -1)
    ring = np.repeat(np.arange(n_lines), n_cols)
    return dirs.reshape(-1, 3), ring


def build_raycasting_scene(meshes):
    """把 trimesh 网格列表加入 RaycastingScene，返回 scene 与各网格的 geometry id。"""
    scene = o3d.t.geometry.RaycastingScene()
    ids = [scene.add_triangles(np.asarray(m.vertices, np.float32),
                               np.asarray(m.faces, np.uint32)) for m in meshes]
    return scene, np.asarray(ids)


def cast_rays(scene, origin, directions):
    """返回命中距离 t_hit（未命中为 inf）与命中的 geometry id。"""
    rays = np.hstack([np.broadcast_to(origin, directions.shape), directions]).astype(np.float32)
    result = scene.cast_rays(o3d.core.Tensor(rays))
    return result["t_hit"].numpy(), result["geometry_ids"].numpy()


def sample_scanner_origin(room, rng, cfg):
    """扫描器位置：离墙至少 clearance，且不在任何物体的外接圆（加 clearance）内。"""
    sc = cfg["scanner"]
    lx, ly = room.size[:2]
    c = sc["clearance"]
    while True:
        xy = rng.uniform((c, c), (lx - c, ly - c))
        if all(np.linalg.norm(xy - o.center[:2]) >= o.footprint_radius + c for o in room.objects):
            return np.array([xy[0], xy[1], rng.uniform(*sc["height"])])


def thin_mask(ring, col, line_step=1, col_step=1):
    """结构化抽稀：每 line_step 条线、每 col_step 列保留一条（从第 0 条起）。

    抽稀后的点是完整扫描的子集（同一扫描器位置、同一次噪声），所以同一个物体在各密度下成对出现。
    """
    return (np.asarray(ring) % line_step == 0) & (np.asarray(col) % col_step == 0)


def hits_alone(room, origin, dirs, r_min):
    """每个物体单独存在（没有其他物体遮挡）时，被哪些射线打到。

    返回 (n_objects, n_rays) 的布尔数组。用来区分“视场盲区”（单独存在也打不到）
    和“被遮挡”（单独存在能打到、在房间里却打不到），以及计算遮挡比例。
    """
    out = np.zeros((len(room.objects), len(dirs)), bool)
    for k, mesh in enumerate(room.object_meshes):
        scene, _ = build_raycasting_scene([mesh])
        t, _ = cast_rays(scene, origin, dirs)
        out[k] = np.isfinite(t) & (t >= r_min)
    return out


def scan_room(room, rng, cfg, alone=False, origin=None):
    """扫描一个房间。返回 dict：points, object_id, label, ring, col, range, origin, n_lines。

    origin 为 None 时随机采样扫描器位置；挑战测试集手工指定位置（此时不为位置消耗随机数）。

    alone=True 时另外返回 alone_object_id / alone_ring / alone_col：
    每个物体单独存在时命中的射线（不消耗随机数，不改变其余输出）。
    """
    sc = cfg["scanner"]
    sensor = cfg["sensors"][sc["sensor"]]
    origin = sample_scanner_origin(room, rng, cfg) if origin is None else np.asarray(origin, float)
    # 旧方案阶段 2 的稀疏度：每个房间随机选线数（未配置 line_choices 时不消耗随机数）。
    # 新实验改用 thin_mask 的结构化抽稀，line_choices 只为复现旧结果保留
    n_lines = int(rng.choice(sc["line_choices"])) if sc.get("line_choices") else sensor["n_lines"]
    dirs, ring = make_ray_directions(n_lines, sensor["vfov"], sensor["n_cols"],
                                     rng.uniform(0.0, 2.0 * np.pi / sensor["n_cols"]))
    col = np.tile(np.arange(sensor["n_cols"]), n_lines)

    names = list(room.structure_meshes)
    meshes = list(room.structure_meshes.values()) + list(room.object_meshes)
    scene, geom_ids = build_raycasting_scene(meshes)
    # geometry id -> object_id
    object_of_geom = np.empty(geom_ids.max() + 1, np.int32)
    object_of_geom[geom_ids] = [STRUCTURE_IDS[n] for n in names] + [o.object_id for o in room.objects]

    t, gid = cast_rays(scene, origin, dirs)
    # 随机丢点按射线抽取一次，同一个掩码既用于实际命中，也用于“单独存在”的命中
    survives = rng.random(t.shape) >= sc["dropout"] if sc["dropout"] > 0 else np.ones(t.shape, bool)
    keep = np.isfinite(t) & (t >= sc["r_min"]) & survives
    extra = {}
    if alone:
        obj_idx, ray_idx = np.nonzero(hits_alone(room, origin, dirs, sc["r_min"]) & survives)
        extra = {"alone_object_id": obj_idx.astype(np.int32), "alone_ring": ring[ray_idx].astype(np.int16),
                 "alone_col": col[ray_idx].astype(np.int16)}
    t, gid, dirs, ring, col = t[keep], gid[keep], dirs[keep], ring[keep], col[keep]
    if sc["noise_std"] > 0:
        t = t + rng.normal(0.0, sc["noise_std"], t.shape)

    object_id = object_of_geom[gid]
    classes = np.array([o.class_id for o in room.objects], np.int8)
    label = np.full(object_id.shape, BACKGROUND_LABEL, np.int8)
    is_obj = object_id >= 0
    label[is_obj] = classes[object_id[is_obj]]
    return {
        "points": (origin + dirs * t[:, None]).astype(np.float32),
        "object_id": object_id,
        "label": label,
        "ring": ring.astype(np.int16),
        "col": col.astype(np.int16),
        "range": t.astype(np.float32),
        "origin": origin,
        "n_lines": n_lines,
        **extra,
    }
