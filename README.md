# Seeing in the Dark

Recognizing object shapes from sparse LiDAR scans in simulated rooms.
CS 441 (Fall 2026) final project by Haowei Zhang.

## Overview

A simulated 32-line LiDAR scans procedurally generated rooms. Each room holds 3–6 objects drawn from five shapes: sphere, cube, cylinder, cone and square pyramid. The program finds where the objects are and identifies the shape of each one.

## Method

1. **Segmentation:** RANSAC removes the floor, walls and ceiling, and DBSCAN groups the remaining points into objects.
2. **Features:** 48 position- and scale-invariant geometric features are computed for each object.
3. **Classification:** KNN, random forest, gradient boosting (the proposed approach) and a small MLP are compared, with a non-learning geometric fitting baseline for reference.

## Usage

Requires Python 3.12; runs on CPU only. From the project root:

```bash
bash scripts/setup_env.sh                                       # install dependencies into .venv
.venv/bin/python scripts/run_demo.py --out results/demo_local   # run the demo
.venv/bin/python -m pytest                                      # unit tests
```

- No data files are stored in the repository. Rooms are generated from random seeds, and the first demo run trains the model.
- Keep `--out` when running the demo, or the existing results in `results/demo/` will be overwritten.
- `scripts/run_final_test.py` cannot be rerun: the test set is used only once.

## Layout

| Folder | Contents |
|---|---|
| `src/` | Scene generation, scanning, segmentation, features, models and evaluation |
| `scripts/` | Experiment and demo scripts |
| `configs/` | Experiment configurations |
| `tests/` | Unit tests |
| `results/` | Experiment results |
| `docs/` | Data card and LiDAR simulation parameters |

## Acknowledgments

Coding was assisted by Claude Code (Anthropic).
