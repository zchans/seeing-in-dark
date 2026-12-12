"""生成并冻结挑战测试集（手工设计的困难房间，只用于评估）。

每个房间存一个 .npz（与最终测试集相同的格式：只存物体上的点）和一行清单（类别、每个物体的 role / kind）。
已存在的文件不覆盖。另画每类第一个房间的扫描图，供肉眼检查。

用法：python scripts/generate_challenge.py --config configs/stage3.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.challenge import CATEGORIES, challenge_seeds, simulate_challenge  # noqa: E402
from src.config import check_disjoint, load_config, repo_root  # noqa: E402
from src.dataset import _map, frozen_path, save_frozen  # noqa: E402
from src.visualize import plot_room_scan  # noqa: E402

MANIFEST = "manifest.json"


def _freeze_one(args):
    seed, cfg, ccfg, out_dir = args
    ch, scan = simulate_challenge(seed, cfg, ccfg)
    path = frozen_path(out_dir, seed)
    if not path.exists():
        save_frozen(path, ch.room, scan, cfg)
    return {"room_id": int(seed), "category": ch.category, "roles": ch.roles, "kinds": ch.kinds}


def freeze_challenge(cfg, ccfg, out_dir, workers=4):
    """冻结全部挑战房间并写清单；返回清单（按房间 ID 排序）。"""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    seeds = challenge_seeds(ccfg)
    check_disjoint(challenge=seeds, **{k: np.arange(*v) for k, v in cfg["seed_ranges"].items()})
    manifest = _map(_freeze_one, [(s, cfg, ccfg, out_dir) for s in seeds], workers)
    (out_dir / MANIFEST).write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    return manifest


def load_manifest(out_dir):
    return json.loads((Path(out_dir) / MANIFEST).read_text(encoding="utf-8"))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/stage3.json")
    ap.add_argument("--out", default=None, help="默认 data/challenge_frozen")
    ap.add_argument("--figures", default=None, help="默认 results/stage3/challenge_rooms")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args(argv)
    root = repo_root()
    s3 = json.loads(Path(args.config if Path(args.config).is_absolute() else root / args.config).read_text())
    base = Path(s3["base_config"])
    cfg = load_config(base if base.is_absolute() else root / base)
    ccfg = s3["challenge"]
    out = Path(args.out) if args.out else root / "data" / "challenge_frozen"
    manifest = freeze_challenge(cfg, ccfg, out, args.workers)
    figs = Path(args.figures) if args.figures else root / "results" / "stage3" / "challenge_rooms"
    figs.mkdir(parents=True, exist_ok=True)
    for cat in CATEGORIES:
        seed = next(m["room_id"] for m in manifest if m["category"] == cat)
        ch, scan = simulate_challenge(seed, cfg, ccfg, alone=False)
        plot_room_scan(scan, ch.room, cfg["objects"]["classes"], figs / f"{cat}_room_{seed}.png")
    print(f"froze {len(manifest)} challenge rooms in {out}")


if __name__ == "__main__":
    main()
