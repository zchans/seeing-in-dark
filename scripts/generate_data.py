"""按种子生成房间并冻结保存（只存物体上的点），用于测试集。

训练、验证、dev 房间不需要事先生成：运行实验时由种子现场生成并缓存特征表。

正式配置的最终测试集只在最终评估时冻结一次，必须显式加 --final：
    python scripts/generate_data.py --config configs/main.json --split test --final
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import data_seeds, load_config, repo_root, split_seeds  # noqa: E402
from src.dataset import freeze_split  # noqa: E402


def seeds_for(cfg, split, n, final):
    """正式配置按 data 段取种子；旧配置（data 段只有房间数）按 --n 取区间前缀。"""
    entry = cfg.get("data", {}).get(split)
    if isinstance(entry, dict):
        if split == "test" and not final:
            raise SystemExit("最终测试集只在最终评估时生成一次：确认后加 --final 再运行")
        return data_seeds(cfg, split)
    if n is None:
        raise SystemExit("这个配置没有写明该数据集的房间范围，需要 --n")
    return split_seeds(cfg, split, n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/main.json")
    ap.add_argument("--split", choices=["train", "val", "dev", "test"], default="test")
    ap.add_argument("--n", type=int, default=None, help="只用于没有 data 段房间范围的旧配置")
    ap.add_argument("--final", action="store_true", help="确认这是最终评估，允许冻结最终测试集")
    ap.add_argument("--out", default=None, help="默认 data/<split>_frozen")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    cfg = load_config(args.config)
    seeds = seeds_for(cfg, args.split, args.n, args.final)
    out = Path(args.out) if args.out else repo_root() / "data" / f"{args.split}_frozen"
    freeze_split(seeds, cfg, out, args.workers)
    print(f"froze {len(seeds)} {args.split} rooms ({seeds[0]}–{seeds[-1]}) in {out}")


if __name__ == "__main__":
    main()
