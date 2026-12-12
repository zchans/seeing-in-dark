import numpy as np

from src.scan import scan_room
from src.scene import generate_room
from src.visualize import plot_room_grid, plot_room_scan


def test_room_plots_written(cfg, tmp_path):
    room = generate_room(0, cfg)
    scan = scan_room(room, np.random.default_rng([0, 1]), cfg)
    classes = cfg["objects"]["classes"]
    plot_room_scan(scan, room, classes, tmp_path / "room.png")
    plot_room_grid([scan, scan], [room, room], classes, tmp_path / "grid.png")
    assert np.allclose(room.size, cfg["room"]["size"])  # 绘图不能修改房间数据
    assert (tmp_path / "room.png").stat().st_size > 0
    assert (tmp_path / "grid.png").stat().st_size > 0
