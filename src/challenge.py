"""挑战测试集：手工设计的困难房间，只用于评估，不参与训练、调参或特征选择。

五类，每类若干个房间，房间 ID 取自独立的种子区间（与 train / val / test 互不重叠）：
- occlusion      严重遮挡：大物体挡在扫描器与目标之间，只保留目标被遮 50%–90% 的布置
- crowded        物体很近：6 个物体挤成一团，外接圆间隔 2 cm（训练时 15 cm）
- far            很远：扫描器在一角，目标在对角，水平距离 ≥ 5.5 m
- small          很小：整体尺度 0.15–0.3 m（训练下限 0.3 m）
- out_of_range   超出范围：整体尺度 1.0–1.4 m；或高宽比 0.4–0.6 / 1.5–2.0（只对高宽比可变的类别）

每个物体带 role：occlusion 类的 "target" / "occluder"，其余类全部是 "target"；
out_of_range 类另带 kind："large" / "flat" / "tall"。形状按房间序号轮换，使各类别的目标数接近均衡。
布置由房间 ID 派生的随机流确定，可复现；扫描使用与普通房间相同的随机流 [room_id, 1]。
"""
from dataclasses import dataclass

import numpy as np

from src.scan import build_raycasting_scene, cast_rays, make_ray_directions, scan_room
from src.scene import (CLASSES, VARIABLE_ASPECT, ObjectSpec, Room, footprint_radius, make_shape_mesh,
                       make_structure_meshes)

CATEGORIES = ("occlusion", "crowded", "far", "small", "out_of_range")


@dataclass
class ChallengeRoom:
    room: Room
    origin: np.ndarray          # 扫描器位置（手工指定）
    category: str
    roles: list                 # 每个物体："target" / "occluder"
    kinds: list                 # 每个物体：out_of_range 的子类，其余为 ""


def challenge_seeds(ccfg):
    lo, hi = ccfg["seed_range"]
    n = ccfg["rooms_per_category"] * len(CATEGORIES)
    if n > hi - lo:
        raise ValueError(f"challenge seed range [{lo}, {hi}) too small for {n} rooms")
    return np.arange(lo, lo + n)


def category_of(seed, ccfg):
    return CATEGORIES[(int(seed) - ccfg["seed_range"][0]) // ccfg["rooms_per_category"]]


def _dims(shape, scale, aspect):
    """与 scene.sample_dims 相同的约定：scale 为包围盒最大边长，aspect = h / w。"""
    if shape not in VARIABLE_ASPECT:
        aspect = 1.0
    return (scale, scale / aspect, scale) if aspect >= 1.0 else (scale, scale, scale * aspect)


def _obj(k, shape, scale, aspect, yaw, center):
    s, w, h = _dims(shape, scale, aspect)
    return ObjectSpec(k, shape, CLASSES.index(shape), s, w, h, yaw, np.array([center[0], center[1], 0.0]),
                      footprint_radius(shape, w))


def _fits(obj, placed, size, margin, wall):
    c, r = obj.center[:2], obj.footprint_radius
    if np.any(c - r < wall) or np.any(c + r > size[:2] - wall):
        return False
    return all(np.linalg.norm(c - o.center[:2]) >= r + o.footprint_radius + margin for o in placed)


def _origin_clear(origin, objs, clearance):
    return all(np.linalg.norm(origin[:2] - o.center[:2]) >= o.footprint_radius + clearance for o in objs)


def _room(seed, objs, size):
    meshes = [make_shape_mesh(o.shape, o.width, o.height, o.yaw, o.center[:2]) for o in objs]
    return Room(int(seed), size, objs, meshes, make_structure_meshes(size))


def _occlusion_fraction(room, origin, target, cfg):
    """目标在房间里与单独存在时被完整扫描打到的射线数之比 -> 遮挡比例（不加噪声、不丢点）。"""
    sensor = cfg["sensors"][cfg["scanner"]["sensor"]]
    dirs, _ = make_ray_directions(sensor["n_lines"], sensor["vfov"], sensor["n_cols"])
    scene, ids = build_raycasting_scene(room.object_meshes)
    t, gid = cast_rays(scene, origin, dirs)
    hit = np.isfinite(t) & (t >= cfg["scanner"]["r_min"])
    n_scene = int((hit & (gid == ids[target])).sum())
    alone, _ = build_raycasting_scene([room.object_meshes[target]])
    ta, _ = cast_rays(alone, origin, dirs)
    n_alone = int((np.isfinite(ta) & (ta >= cfg["scanner"]["r_min"])).sum())
    return 1.0 - n_scene / n_alone if n_alone else float("nan")


def _scale(rng, cfg):
    return rng.uniform(*cfg["objects"]["scale"])


def _aspect(rng, cfg):
    return rng.uniform(*cfg["objects"]["aspect"])


def build_occlusion(seed, rng, cfg, ccfg, index):
    """扫描器在房间中部；每个房间 ccfg 指定数量的“目标 + 遮挡物”对，各在不同方位角上。"""
    p = ccfg["occlusion"]
    size = np.asarray(cfg["room"]["size"], float)
    wall = cfg["room"]["wall_clearance"]
    lo_o, hi_o = p["target_occlusion"]
    for _ in range(500):
        origin = np.array([*rng.uniform(2.6, 3.4, 2), rng.uniform(*cfg["scanner"]["height"])])
        objs, roles = [], []
        az0 = rng.uniform(0, 2 * np.pi)
        ok = True
        for j in range(p["pairs_per_room"]):
            shape = CLASSES[(index * p["pairs_per_room"] + j) % len(CLASSES)]
            az = az0 + 2 * np.pi * j / p["pairs_per_room"]
            u = np.array([np.cos(az), np.sin(az)])
            v = np.array([-u[1], u[0]])
            for _ in range(200):
                tgt = _obj(len(objs), shape, _scale(rng, cfg), _aspect(rng, cfg), rng.uniform(0, 2 * np.pi),
                           origin[:2] + u * rng.uniform(*p["target_distance"]))
                occ_shape = p["occluder_shapes"][rng.integers(len(p["occluder_shapes"]))]
                occ_scale = rng.uniform(*p["occluder_scale"])
                d_occ = rng.uniform(*p["occluder_distance"])
                lateral = rng.uniform(-1, 1) * tgt.footprint_radius
                occ = _obj(len(objs) + 1, occ_shape, occ_scale, 1.0, rng.uniform(0, 2 * np.pi),
                           origin[:2] + u * d_occ + v * lateral)
                margin = cfg["room"]["margin"]
                if not (_fits(tgt, objs, size, margin, wall) and _fits(occ, objs + [tgt], size, margin, wall)
                        and _origin_clear(origin, [tgt, occ], cfg["scanner"]["clearance"])):
                    continue
                o = _occlusion_fraction(_room(seed, objs + [tgt, occ], size), origin, len(objs), cfg)
                if lo_o <= o <= hi_o:
                    objs += [tgt, occ]
                    roles += ["target", "occluder"]
                    break
            else:
                ok = False
                break
        if ok:
            return objs, origin, roles, [""] * len(objs)
    raise RuntimeError(f"could not build occlusion room {seed}")


def build_crowded(seed, rng, cfg, ccfg, index):
    """物体从一个中心向外逐个贴放，外接圆间隔 = gap；扫描器在团外 1.5–2.5 m。"""
    p = ccfg["crowded"]
    size = np.asarray(cfg["room"]["size"], float)
    wall = cfg["room"]["wall_clearance"]
    for _ in range(500):
        center = rng.uniform(2.2, 3.8, 2)
        objs = []
        for j in range(p["objects_per_room"]):
            shape = CLASSES[(index * p["objects_per_room"] + j) % len(CLASSES)]
            for _ in range(400):
                o = _obj(j, shape, _scale(rng, cfg), _aspect(rng, cfg), rng.uniform(0, 2 * np.pi), center)
                if objs:
                    anchor = objs[rng.integers(len(objs))]
                    ang = rng.uniform(0, 2 * np.pi)
                    dist = anchor.footprint_radius + o.footprint_radius + p["gap"] + 1e-6
                    o.center = np.array([*(anchor.center[:2] + dist * np.array([np.cos(ang), np.sin(ang)])), 0.0])
                if _fits(o, objs, size, p["gap"], wall):
                    objs.append(o)
                    break
            else:
                break
        if len(objs) < p["objects_per_room"]:
            continue
        cluster = np.mean([o.center[:2] for o in objs], 0)
        for _ in range(200):
            ang = rng.uniform(0, 2 * np.pi)
            xy = cluster + rng.uniform(*p["scanner_distance"]) * np.array([np.cos(ang), np.sin(ang)])
            origin = np.array([*xy, rng.uniform(*cfg["scanner"]["height"])])
            c = cfg["scanner"]["clearance"]
            if np.all(xy >= c) and np.all(xy <= size[:2] - c) and _origin_clear(origin, objs, c):
                return objs, origin, ["target"] * len(objs), [""] * len(objs)
    raise RuntimeError(f"could not build crowded room {seed}")


def build_far(seed, rng, cfg, ccfg, index):
    """扫描器在一角；目标只放在离扫描器水平距离 >= min_distance 的位置。"""
    p = ccfg["far"]
    size = np.asarray(cfg["room"]["size"], float)
    wall = cfg["room"]["wall_clearance"]
    corner = index % 4
    flip = np.array([corner & 1, corner >> 1], bool)
    for _ in range(500):
        xy = rng.uniform(0.3, 0.6, 2)
        xy = np.where(flip, size[:2] - xy, xy)
        origin = np.array([*xy, rng.uniform(*cfg["scanner"]["height"])])
        objs = []
        for j in range(p["objects_per_room"]):
            shape = CLASSES[(index * p["objects_per_room"] + j) % len(CLASSES)]
            for _ in range(400):
                c = rng.uniform(wall, size[:2] - wall)
                o = _obj(j, shape, _scale(rng, cfg), _aspect(rng, cfg), rng.uniform(0, 2 * np.pi), c)
                if (np.linalg.norm(c - xy) >= p["min_distance"]
                        and _fits(o, objs, size, cfg["room"]["margin"], wall)):
                    objs.append(o)
                    break
            else:
                break
        if len(objs) == p["objects_per_room"]:
            return objs, origin, ["target"] * len(objs), [""] * len(objs)
    raise RuntimeError(f"could not build far room {seed}")


def _random_layout(seed, rng, cfg, specs):
    """specs：[(shape, scale, aspect, kind)]；随机位置（普通间隔），扫描器随机位置。"""
    size = np.asarray(cfg["room"]["size"], float)
    wall = cfg["room"]["wall_clearance"]
    for _ in range(500):
        objs = []
        for j, (shape, scale, aspect, _) in enumerate(specs):
            for _ in range(400):
                o = _obj(j, shape, scale, aspect, rng.uniform(0, 2 * np.pi), rng.uniform(wall, size[:2] - wall))
                if _fits(o, objs, size, cfg["room"]["margin"], wall):
                    objs.append(o)
                    break
            else:
                break
        if len(objs) < len(specs):
            continue
        c = cfg["scanner"]["clearance"]
        for _ in range(400):
            origin = np.array([*rng.uniform(c, size[:2] - c), rng.uniform(*cfg["scanner"]["height"])])
            if _origin_clear(origin, objs, c):
                return objs, origin, ["target"] * len(objs), [k for *_, k in specs]
    raise RuntimeError(f"could not build room {seed}")


def build_small(seed, rng, cfg, ccfg, index):
    p = ccfg["small"]
    specs = [(CLASSES[(index * p["objects_per_room"] + j) % len(CLASSES)], rng.uniform(*p["scale"]),
              _aspect(rng, cfg), "") for j in range(p["objects_per_room"])]
    return _random_layout(seed, rng, cfg, specs)


def build_out_of_range(seed, rng, cfg, ccfg, index):
    """偶数号房间：整体尺度超出上限（全部类别）；奇数号房间：高宽比超出范围（只用高宽比可变的类别）。"""
    p = ccfg["out_of_range"]
    n = p["objects_per_room"]
    if index % 2 == 0:
        specs = [(CLASSES[(index * n + j) % len(CLASSES)], rng.uniform(*p["large_scale"]), _aspect(rng, cfg),
                  "large") for j in range(n)]
    else:
        specs = []
        for j in range(n):
            shape = VARIABLE_ASPECT[(index * n + j) % len(VARIABLE_ASPECT)]
            kind = "flat" if j % 2 == 0 else "tall"
            aspect = rng.uniform(*p["flat_aspect"] if kind == "flat" else p["tall_aspect"])
            specs.append((shape, _scale(rng, cfg), aspect, kind))
    return _random_layout(seed, rng, cfg, specs)


BUILDERS = {"occlusion": build_occlusion, "crowded": build_crowded, "far": build_far,
            "small": build_small, "out_of_range": build_out_of_range}


def generate_challenge_room(seed, cfg, ccfg):
    """由房间 ID 确定性地生成一个挑战房间。"""
    category = category_of(seed, ccfg)
    index = (int(seed) - ccfg["seed_range"][0]) % ccfg["rooms_per_category"]
    rng = np.random.default_rng([int(seed), 0])
    objs, origin, roles, kinds = BUILDERS[category](seed, rng, cfg, ccfg, index)
    for k, o in enumerate(objs):
        o.object_id = k
    size = np.asarray(cfg["room"]["size"], float)
    return ChallengeRoom(_room(seed, objs, size), origin, category, roles, kinds)


def simulate_challenge(seed, cfg, ccfg, alone=True):
    """生成并扫描一个挑战房间；扫描随机流与普通房间相同（[room_id, 1]），扫描器位置为手工指定。"""
    ch = generate_challenge_room(seed, cfg, ccfg)
    scan = scan_room(ch.room, np.random.default_rng([int(seed), 1]), cfg, alone=alone, origin=ch.origin)
    return ch, scan
