#!/bin/bash
# 借用本机已有的 cupy 环境运行；正式发布前换成标准安装说明
V=${FIELDSIM_VENV:?请先设置 FIELDSIM_VENV 为装有 cupy 的虚拟环境}
SP=$(ls -d "$V"/lib/python3*/site-packages)
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 PYTHONPATH="$(cd "$(dirname "$0")" && pwd)"
export CUPY_CACHE_DIR=${CUPY_CACHE_DIR:-$PYTHONPATH/work/cupycache} LD_LIBRARY_PATH="$SP/nvidia/cu13/lib"
exec "$V/bin/python" "$@"
