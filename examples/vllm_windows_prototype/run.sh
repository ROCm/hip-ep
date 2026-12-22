#!/usr/bin/env bash
#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
# Run Qwen3-0.6B in vLLM on hip-ep on Windows (Git Bash). See README.md.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd -W)
: "${PYTHON:?Python with ROCm PyTorch and torch-mlir}"
: "${VLLM_SOURCE:?checkout of vLLM v0.35.0}"
: "${VLLM_SITE:?directory with the Python dependencies of vLLM}"
: "${MODEL:?local directory of Qwen/Qwen3-0.6B}"
: "${PYTORCH_HIP_LIBRARY:?hipep_pytorch.dll, with its kernel DLL beside it}"
export PYTHONPATH="$here/shims;$here/../../python;$VLLM_SITE;$VLLM_SOURCE"
export VLLM_PLUGINS=hipep_windows VLLM_ENABLE_V1_MULTIPROCESSING=0
export VLLM_HOST_IP=127.0.0.1 HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
export PYTORCH_HIP_LIBRARY PYTHONDONTWRITEBYTECODE=1
exec "$PYTHON" "$here/run_qwen.py" "$MODEL"
