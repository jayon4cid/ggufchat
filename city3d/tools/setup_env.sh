#!/usr/bin/env bash
# One-time setup on Linux (tested target: Linux Mint 22 / Ubuntu 24.04).
# Creates city3d/.venv with Python 3.13 + Blender-as-a-module (bpy), shapely, Pillow.
set -euo pipefail
cd "$(dirname "$0")/.."
if ! command -v uv >/dev/null 2>&1; then
    echo "uv not found. Install it first:  curl -LsSf https://astral.sh/uv/install.sh | sh" >&2
    exit 1
fi
uv venv -p 3.13 .venv
VIRTUAL_ENV="$PWD/.venv" uv pip install -r generator/requirements.txt
.venv/bin/python -c "import bpy, shapely, PIL; print('bpy', bpy.app.version_string, '| shapely', shapely.__version__)"
echo "Ready. Build the city with:  .venv/bin/python generator/build_city.py --out out --render"
