#!/usr/bin/env bash
# LoRA Studio 启动脚本（macOS / Linux）
#   ./start.sh                 # 默认端口 8790
#   ./start.sh --port 8791 --no-browser
cd "$(dirname "$0")" || exit 1
if [ -x ".venv/bin/python" ]; then
  PY=".venv/bin/python"
else
  PY="$(command -v python3)"
fi
exec "$PY" app.py "$@"
