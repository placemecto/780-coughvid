#!/usr/bin/env bash
set -euo pipefail

project_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
venv=${VIRTUAL_ENV:-"$project_dir/.venv"}

if [[ ! -x "$venv/bin/python" ]]; then
  echo "Virtual environment not found at $venv. Run 'uv sync' first." >&2
  exit 1
fi

site_packages=$(
  "$venv/bin/python" -c 'import site; print(site.getsitepackages()[0])'
)
tensorflow_dir="$site_packages/tensorflow"

shopt -s nullglob
cuda_libraries=("$site_packages"/nvidia/*/lib/*.so*)
if (( ${#cuda_libraries[@]} == 0 )); then
  echo "No packaged CUDA libraries found. Install tensorflow[and-cuda]." >&2
  exit 1
fi

ln -sf "${cuda_libraries[@]}" "$tensorflow_dir/"

# TensorFlow 2.21's wheel does not include the packaged cuSolver directory in
# every runtime search path. Make cuSolver visible from a directory it does scan.
cuda_runtime_dir="$site_packages/nvidia/cuda_runtime/lib"
cusolver_libraries=("$site_packages"/nvidia/cusolver/lib/libcusolver.so*)
if (( ${#cusolver_libraries[@]} == 0 )); then
  echo "Could not find the packaged cuSolver libraries." >&2
  exit 1
fi
ln -sf "${cusolver_libraries[@]}" "$cuda_runtime_dir/"

ptxas=$(find "$site_packages/nvidia/cuda_nvcc" -type f -name ptxas -print -quit)
if [[ -z "$ptxas" ]]; then
  echo "Could not find the packaged ptxas executable." >&2
  exit 1
fi
ln -sf "$ptxas" "$venv/bin/ptxas"

"$venv/bin/python" -c \
  'import tensorflow as tf; print("TensorFlow GPUs:", tf.config.list_physical_devices("GPU"))'
