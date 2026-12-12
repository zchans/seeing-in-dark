"""房间与物体生成。

每个物体的整体尺度 s（包围盒最大边长）与类别无关地采样；
物体底面贴地、不堆叠，因此俯视外接圆互不相交即保证三维不重叠。
"""
from dataclasses import dataclass, field

import numpy as np
import trimesh

CLASSES = ("sphere", "cube", "cylinder", "cone", "pyramid")
# 高宽比可变的类别；cube、sphere 的高宽比固定为 1
VARIABLE_ASPECT = ("cylinder", "cone", "pyramid")


@dataclass
class ObjectSpec:
    object_id: int
    shape: str
    class_id: int
    scale: float        # 包围盒最大边长 s，与类别无关地采样
    width: float        # 水平尺寸（直径 / 边长）
    height: float
    yaw: float
    center: np.ndarray  # 底面中心 (x, y, 0)
    footprint_radius: float


@dataclass
class Room:
    room_id: int
    size: np.ndarray
    objects: list
    object_meshes: list
    structure_meshes: dict = field(default_factory=dict)


def sample_dims(shape, rng, cfg):
    """返回 (scale, width, height)。scale 的分布与类别无关。"""
    s = rng.uniform(*cfg["objects"]["scale"])
    aspect = rng.uniform(*cfg["objects"]["aspect"]) if shape in VARIABLE_ASPECT else 1.0
    if aspect >= 1.0:
        return s, s / aspect, s
    return s, s, s * aspect


def footprint_radius(shape, width):
    """俯视外接圆半径。立方体与四棱锥取底面半对角线。"""
    if shape in ("cube", "pyramid"):
        return width / np.sqrt(2.0)
    return width / 2.0


def make_shape_mesh(shape, width, height, yaw=0.0, center=(0.0, 0.0)):
    """生成水密网格：绕 z 轴旋转 yaw，底面贴地 z = 0，底面中心位于 center。"""
    if shape == "sphere":
        mesh = trimesh.creation.icosphere(subdivisions=4, radius=width / 2.0)
    elif shape == "cube":
        mesh = trimesh.creation.box(extents=(width, width, height))
    elif shape == "cylinder":
        mesh = trimesh.creation.cylinder(radius=width / 2.0, height=height, sections=64)
    elif shape == "cone":
        mesh = trimesh.creation.cone(radius=width / 2.0, height=height, sections=64)
    elif shape == "pyramid":
        # 4 边的圆锥即正四棱锥：外接圆半径为边长的 1/sqrt(2)
        mesh = trimesh.creation.cone(radius=width / np.sqrt(2.0), height=height, sections=4)
        mesh.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 4, (0, 0, 1)))
    else:
        raise ValueError(f"unknown shape {shape!r}")
    mesh.apply_transform(trimesh.transformations.rotation_matrix(yaw, (0, 0, 1)))
    mesh.apply_translation((center[0], center[1], -mesh.bounds[0][2]))
    return mesh


def make_structure_meshes(size):
    """地面、天花板、四面墙，各为一个矩形（两个三角形）。"""
    lx, ly, lz = size
    quads = {
        "floor": [(0, 0, 0), (lx, 0, 0), (lx, ly, 0), (0, ly, 0)],
        "ceiling": [(0, 0, lz), (lx, 0, lz), (lx, ly, lz), (0, ly, lz)],
        "wall_x0": [(0, 0, 0), (0, ly, 0), (0, ly, lz), (0, 0, lz)],
        "wall_x1": [(lx, 0, 0), (lx, ly, 0), (lx, ly, lz), (lx, 0, lz)],
        "wall_y0": [(0, 0, 0), (lx, 0, 0), (lx, 0, lz), (0, 0, lz)],
        "wall_y1": [(0, ly, 0), (lx, ly, 0), (lx, ly, lz), (0, ly, lz)],
    }
    faces = np.array([[0, 1, 2], [0, 2, 3]])
    return {name: trimesh.Trimesh(np.array(v, float), faces, process=False)
            for name, v in quads.items()}


def place_objects(radii, room_size, rng, margin, wall_clearance, max_tries=2000):
    """拒绝采样物体中心，使俯视外接圆两两间距 >= margin。失败返回 None。"""
    lx, ly = room_size[:2]
    centers = []
    for r in radii:
        lo = wall_clearance + r
        if lo > min(lx, ly) / 2:
            return None
        for _ in range(max_tries):
            c = rng.uniform((lo, lo), (lx - lo, ly - lo))
            if all(np.linalg.norm(c - c2) >= r + r2 + margin for c2, r2 in zip(centers, radii)):
                centers.append(c)
                break
        else:
            return None
    return centers


def generate_room(seed, cfg):
    """由种子确定性地生成一个房间。房间 ID = seed。"""
    rng = np.random.default_rng([seed, 0])
    size = np.asarray(cfg["room"]["size"], float)
    lo_n, hi_n = cfg["room"]["n_objects"]
    classes = cfg["objects"]["classes"]
    while True:
        n = int(rng.integers(lo_n, hi_n + 1))
        shapes = [classes[i] for i in rng.integers(0, len(classes), n)]
        dims = [sample_dims(sh, rng, cfg) for sh in shapes]
        radii = [footprint_radius(sh, w) for sh, (_, w, _) in zip(shapes, dims)]
        centers = place_objects(radii, size, rng, cfg["room"]["margin"],
                                cfg["room"]["wall_clearance"])
        if centers is not None:
            break

    objects, meshes = [], []
    for k, (sh, (s, w, h), r, c) in enumerate(zip(shapes, dims, radii, centers)):
        yaw = rng.uniform(0.0, 2.0 * np.pi)
        objects.append(ObjectSpec(k, sh, classes.index(sh), s, w, h, yaw,
                                  np.array([c[0], c[1], 0.0]), r))
        meshes.append(make_shape_mesh(sh, w, h, yaw, c))
    return Room(seed, size, objects, meshes, make_structure_meshes(size))
