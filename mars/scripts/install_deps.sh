#!/usr/bin/env bash
# install_deps.sh — raft-mars 依赖安装（离线感知）
# 口径：真卡机 pip install --no-index --find-links <wheelhouse>（mars/DEPS.md 为清单事实源）。
# 用法：WHEELHOUSE=<wheel 目录> bash mars/scripts/install_deps.sh [venv-python]
set -euo pipefail

PY="${1:-$HOME/venv-raft/bin/python}"
WHEELHOUSE="${WHEELHOUSE:-$HOME/wheelhouse}"
PIP="$PY -m pip"

echo "[deps] python: $PY"
echo "[deps] wheelhouse: $WHEELHOUSE"

# 隔离 venv 自检（严禁污染其他 venv）
if ! "$PY" -c "import sys; assert sys.prefix != sys.base_prefix, 'not a venv'" 2>/dev/null; then
  echo "[deps] WARN: $PY 不是 venv——请先 python3.12 -m venv 并以此 venv 的 python 为参数" >&2
fi

# 1) 构建/运行工具（离线轮子）
"$PIP" install --no-index --find-links "$WHEELHOUSE" \
  "cython>=3.0" "numpy>=2.0,<3.0" "pytest" || {
  echo "[deps] 工具轮子缺失——检查 wheelhouse（cython/numpy/pytest）" >&2; exit 1; }

# 2) rmm-mars（硬依赖：头 + librmm + cuda.bindings 替身层）
RMM_WHL=$(ls "$WHEELHOUSE"/rmm-26.12.00+rmm*_cp312-cp312-linux_x86_64.whl 2>/dev/null | head -1 || true)
if [ -n "$RMM_WHL" ]; then
  "$PIP" install --no-index --find-links "$WHEELHOUSE" --no-deps "$RMM_WHL"
  echo "[deps] rmm: $RMM_WHL"
else
  echo "[deps] WARN: wheelhouse 无 rmm wheel——raft 构建/运行需 rmm-mars 26.12.00" >&2
fi

# 3) cupy-mars（测试依赖：verify/pytest 的 GPU 数组与稀疏接口）
CUPY_WHL=$(ls "$WHEELHOUSE"/cupy-14.3.0+cupy*_cp312-cp312-linux_x86_64.whl 2>/dev/null | head -1 || true)
if [ -n "$CUPY_WHL" ]; then
  "$PIP" install --no-index --find-links "$WHEELHOUSE" --no-deps "$CUPY_WHL" || \
    echo "[deps] WARN: cupy 安装失败（测试面受影响；构建面不受累）" >&2
  echo "[deps] cupy: $CUPY_WHL"
else
  echo "[deps] INFO: wheelhouse 无 cupy wheel——跳过（仅测试面需要）"
fi

# 4) raft wheel 本体（若已在 dist/——安装放到构建后步骤）
echo "[deps] done. raft wheel 安装（构建后）："
echo "       $PY -m pip install --no-index --no-deps dist/raft-26.12.00+*.whl"
