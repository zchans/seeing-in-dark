#!/usr/bin/env bash
# 建立项目环境：Open3D 需要的系统库 + Python 3.12 虚拟环境（.venv/）
set -euo pipefail
cd "$(dirname "$0")/.."

# Open3D 在无显示器的环境中仍需 libEGL / libGL
if ! ldconfig -p | grep -q libEGL.so.1; then
    if command -v apt-get >/dev/null; then
        SUDO=""; [ "$(id -u)" -ne 0 ] && SUDO="sudo"
        $SUDO apt-get update -q
        $SUDO apt-get install -y -q libegl1 libgl1 libgomp1
    else
        echo "缺少 libEGL，请手动安装 Open3D 的系统依赖" >&2
    fi
fi

# Open3D 没有 Python 3.13 的安装包，固定使用 3.12
if command -v uv >/dev/null; then
    uv venv -q -p 3.12 .venv
    uv pip install -q -p .venv/bin/python -r requirements.txt
else
    python3.12 -m venv .venv
    .venv/bin/pip install -q -r requirements.txt
fi

.venv/bin/python -c "import open3d, sklearn, trimesh; print('open3d', open3d.__version__, '- 环境就绪')"
