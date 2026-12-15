<!--
Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
Licensed under the MIT License.
-->
# DFlash on HIP EP

## Scope and assumptions

This integration assumes:

1. The DFlash draft model runs on the GPU through ROCm PyTorch when
   `torch.cuda.is_available()`, otherwise on the CPU; `--draft-device`
   overrides the choice.
2. The target model runs through OGA with HIP EP on the AMD GPU.
3. The speculative-decoding controller and acceptance loop run in Python/PyTorch.

The target supports two accepted-prefix recovery methods:

- **Windowed-state crop:** the required path for supported hybrid models. After
partial acceptance, the controller crops the KV/position state and promotes
the accepted recurrent-state window slot without replaying the accepted
prefix. A hybrid target without the windowed export, the crop API, or enough
window slots for the verification block fails with an error instead of
falling back to replay.
- `replay_append`**:** the compatibility path for non-hybrid models. It rewinds
the target and appends the accepted prefix again. Hybrid models use this path
only with an explicit `--force-replay`, for diagnostic comparisons.

## 0. Prerequisites

### Default: reproduce the packaged runtime bundle

Use this path for the DFlash setup. It reproduces the combined runtime layout
used by the validated runs without overwriting an existing HIP EP install,
Conda environment, or model directory. `RUNTIME_ROOT` must be a new path:
never reuse a populated runtime root for this flow.

Set the paths once:

```bash
export RUNTIME_ROOT="$PWD/dflash_runtime_gfx1151_stage3"
export CONDA_ENV=dflash_hipep_state_window_repro
export CONDA="$(type -P conda)"
test -n "$CONDA" || {
  echo "Conda executable was not found on PATH; activate/load Miniforge first." >&2
  exit 1
}
export HIP_EP_REPO_ROOT="$PWD"
test ! -e "$RUNTIME_ROOT" || {
  echo "RUNTIME_ROOT already exists; choose a fresh path instead of reusing it." >&2
  exit 1
}
mkdir -p "$RUNTIME_ROOT"
```

### 1. Build the shared ONNX Runtime dependency

Build ONNX Runtime v1.31.0 first. Both HIP EP and OGA use this exact
installation; keeping one ORT version prevents library mismatches:

```bash
git clone --branch v1.31.0 --depth 1 --recurse-submodules \
  https://github.com/microsoft/onnxruntime.git \
  "$RUNTIME_ROOT/source-onnxruntime"
```

Create the fresh Conda environment used for every build and test command:

```bash
"$CONDA" create -n "$CONDA_ENV" python=3.14 pip -y
"$CONDA" run -n "$CONDA_ENV" python -m pip install --upgrade pip
"$CONDA" run -n "$CONDA_ENV" python -m pip install \
  ninja numpy packaging setuptools wheel cmake lit filelock pyyaml
```

Continue building ORT inside that environment:

```bash
cd "$RUNTIME_ROOT/source-onnxruntime"
"$CONDA" run -n "$CONDA_ENV" ./build.sh \
  --config Release \
  --build_shared_lib \
  --parallel \
  --compile_no_warning_as_error \
  --skip_submodule_sync \
  --build_dir "$RUNTIME_ROOT/build-onnxruntime" \
  --skip_tests \
  --cmake_generator Ninja \
  --build_wheel \
  --cmake_extra_defines onnxruntime_BUILD_UNIT_TESTS=OFF

cmake --install "$RUNTIME_ROOT/build-onnxruntime/Release" \
  --prefix "$RUNTIME_ROOT/ort-install"
mkdir -p "$RUNTIME_ROOT/ort-install/wheels"
ORT_WHEEL=$(find "$RUNTIME_ROOT/build-onnxruntime" \
  -name 'onnxruntime-*.whl' -type f -print -quit)
test -n "$ORT_WHEEL"
cp "$ORT_WHEEL" "$RUNTIME_ROOT/ort-install/wheels/"
```

### 2. Build HIP EP from the reconciliation commit

Now build HIP EP from the eventual published provider reconciliation commit.
Set `HIP_EP_STATE_WINDOW_REF` to that immutable commit SHA after it lands on
current HIP EP `main`. The placeholder is deliberately not a branch name and
must not be replaced with the stale November state-window branch.

```bash
export HIP_EP_STATE_WINDOW_REF=SET_TO_PUBLISHED_HIP_EP_STATE_WINDOW_SHA
test "$HIP_EP_STATE_WINDOW_REF" != SET_TO_PUBLISHED_HIP_EP_STATE_WINDOW_SHA || {
  echo "Set HIP_EP_STATE_WINDOW_REF to the published provider reconciliation SHA." >&2
  exit 1
}

git clone https://github.com/ROCm/hip-ep.git "$RUNTIME_ROOT/hip-ep"
cd "$RUNTIME_ROOT/hip-ep"
git fetch origin "$HIP_EP_STATE_WINDOW_REF"
git checkout --detach "$HIP_EP_STATE_WINDOW_REF"
test "$(git rev-parse HEAD)" = "$HIP_EP_STATE_WINDOW_REF"

"$CONDA" run -n "$CONDA_ENV" --no-capture-output python3 build.py \
  --config Release \
  --build_dir "$RUNTIME_ROOT/build-hip-ep" \
  --install_dir "$RUNTIME_ROOT/hip-install" \
  --cmake_generator Ninja \
  --cmake_prefix_path "$RUNTIME_ROOT/ort-install" \
  --hip_arch gfx1151 \
  --skip_submodule_sync \
  --skip_tests \
  -j 8
```

This follows current HIP EP `main`: `build.py` and `cmake/deps.cmake`
auto-resolve the pinned TheRock SDK into the build tree. If a reviewed local
TheRock distribution is intentionally reused, pass its root with
`--therock_dist`; do not assume a system `/opt/rocm` layout.

The DFlash scripts must load the same ROCm libraries that HIP EP was built
against. Point `ROCM_ROOT` at that SDK; otherwise the scripts fall back to
`/opt/rocm`:

```bash
export ROCM_ROOT="$RUNTIME_ROOT/build-hip-ep/_therock"
test -d "$ROCM_ROOT/lib" || {
  echo "TheRock SDK not found at $ROCM_ROOT" >&2
  exit 1
}
```

If you passed `--therock_dist`, set `ROCM_ROOT` to that directory instead.

### 3. Build the pinned OGA source

Build OGA v0.20.0, the version current HIP EP CI uses, without any upstream PR
patches:

```bash
git clone --branch v0.20.0 \
  https://github.com/microsoft/onnxruntime-genai.git \
  "$RUNTIME_ROOT/onnxruntime-genai"
cd "$RUNTIME_ROOT/onnxruntime-genai"
test "$(git rev-parse HEAD)" = 68745efd083d0cb03b94e7c3f175a918abf428f6
git submodule update --init --recursive
```

Apply only the three DFlash patches. Core crop, multimodal forwarding,
recurrent-window, snapshot, and rewind support are already present in v0.20.0:

```bash
cd "$RUNTIME_ROOT/onnxruntime-genai"
git apply --whitespace=nowarn \
  "$HIP_EP_REPO_ROOT/tools/dflash-hipep/patches/oga-v0.20-crop-python-binding.patch"
git apply --whitespace=nowarn \
  "$HIP_EP_REPO_ROOT/tools/dflash-hipep/patches/oga-v0.20-amdgpu-batched-state-slot-copy.patch"
git apply --whitespace=nowarn \
  "$HIP_EP_REPO_ROOT/tools/dflash-hipep/patches/oga-v0.20-amdgpu-dynamic-embedding-output.patch"

mkdir -p "$RUNTIME_ROOT/oga-ort-home/include" "$RUNTIME_ROOT/oga-ort-home/lib"
cp -r "$RUNTIME_ROOT/ort-install/include/onnxruntime/." \
  "$RUNTIME_ROOT/oga-ort-home/include/"
cp -a "$RUNTIME_ROOT"/ort-install/lib/libonnxruntime.so* \
  "$RUNTIME_ROOT/oga-ort-home/lib/"

"$CONDA" run -n "$CONDA_ENV" python -m pip install -r requirements-dev.txt
"$CONDA" run -n "$CONDA_ENV" python -m pip install ninja
"$CONDA" run -n "$CONDA_ENV" python build.py \
  --config Release \
  --cmake_generator Ninja \
  --no_telemetry \
  --ort_home "$RUNTIME_ROOT/oga-ort-home" \
  --skip_tests \
  --skip_examples \
  --parallel \
  --build_dir "$RUNTIME_ROOT/build-oga" \
  --cmake_extra_defines ENABLE_TESTS=OFF

```

### 4. Assemble the packaged runtime directory

The ORT, HIP EP, and OGA builds now exist in separate build/install
directories. The commands below assemble their required outputs into one
portable directory containing `bin/`, `lib/`, `etc/`, and `wheels/`. This is
file packaging only; no additional compilation happens here:

```bash
export HIPEP_ROOT="$RUNTIME_ROOT/linux-gpu-test-package"
test ! -e "$HIPEP_ROOT"
mkdir -p "$HIPEP_ROOT"
cp -a "$RUNTIME_ROOT/hip-install"/. "$HIPEP_ROOT"/
mkdir -p "$HIPEP_ROOT/bin" "$HIPEP_ROOT/lib" "$HIPEP_ROOT/etc" "$HIPEP_ROOT/wheels"

cp "$RUNTIME_ROOT/build-oga/Release/benchmark/c/model_benchmark" \
  "$HIPEP_ROOT/bin/"
cp -a "$RUNTIME_ROOT"/build-oga/Release/libonnxruntime-genai.so* \
  "$HIPEP_ROOT/lib/"
cp -a "$RUNTIME_ROOT"/ort-install/lib/libonnxruntime.so* \
  "$HIPEP_ROOT/lib/"
cp "$HIPEP_ROOT/lib/libhipgpu.so" "$HIPEP_ROOT/lib/libamdgpu-ep.so"
cp "$RUNTIME_ROOT/hip-ep/etc/morphizen_config.json" "$HIPEP_ROOT/etc/"
cp "$RUNTIME_ROOT"/ort-install/wheels/onnxruntime-*.whl \
  "$HIPEP_ROOT/wheels/"
cp "$RUNTIME_ROOT"/build-oga/Release/wheel/onnxruntime_genai-*.whl \
  "$HIPEP_ROOT/wheels/"
chmod +x "$HIPEP_ROOT/bin"/*
```

The resulting `HIPEP_ROOT` should contain `bin/`, `lib/`, `etc/`, and
`wheels/`. Install its two wheels into the fresh Conda environment:

```bash
"$CONDA" run -n "$CONDA_ENV" python -m pip install \
  "$HIPEP_ROOT"/wheels/onnxruntime-*.whl \
  "$HIPEP_ROOT"/wheels/onnxruntime_genai-*.whl \
  onnx
"$CONDA" run -n "$CONDA_ENV" python -m pip check

eval "$("$CONDA" shell.bash hook)"
conda activate "$CONDA_ENV"
```

## 1. Install DFlash dependencies

Section 0 creates the required isolated Conda environment, builds the matching
ORT/HIP EP/OGA bundle, installs its wheels, and activates the environment. The
commands below assume that setup has completed successfully; do not substitute
an unrelated HIP EP package or OGA wheel.

### Install DFlash Dependencies from Upstream DFlash Repo

Install the DFlash checkout. The DFlash draft runs on the GPU through ROCm
PyTorch by default; the target model runs through OGA/HIP EP.
This flow pins the original DFlash code at `94e4abc5e0c31b67bc1a9d30f1cc34ece28a8756`,
before the upstream DFlash2 generation path was added.

```bash
git clone https://github.com/z-lab/dflash.git dflash-upstream
cd dflash-upstream
git checkout 94e4abc5e0c31b67bc1a9d30f1cc34ece28a8756
python -m pip install -e .
```

Install ROCm PyTorch so the draft model can run on the GPU:

```bash
python -m pip install --index-url https://download.pytorch.org/whl/rocm10.0 \
  --extra-index-url https://pypi.org/simple "torch==2.15.0+rocm10.0"
```

The profiler loads the HIP EP target before PyTorch, so both use the HIP
runtime HIP EP was built against. It also imports Triton, which ROCm PyTorch
installs, before the target, keeping Triton's bundled LLVM separate from the
LLVM that the HIP runtime loads. To draft on the CPU instead, pass
`--draft-device cpu`, or install the CPU wheel from
`https://download.pytorch.org/whl/cpu`.

Install the remaining Python dependencies used by the benchmark and profiling
scripts:

```bash
python -m pip install "transformers==5.15.0" accelerate typing-extensions datasets tqdm
```

## 2. Build the Modified OGA Target for DFlash

The target adapter selects its execution path from `text.onnx`:

- A hybrid model with `state_window` attributes on its supported recurrent
operators uses KV/position cropping and recurrent-state slot promotion after
partial acceptance. It does not replay the accepted prefix.
- A hybrid model without `state_window` is rejected unless `--force-replay` is
passed, which selects rewind/replay as a diagnostic.
- A model without recurrent-state operators uses rewind/replay.

The no-replay windowed path requires a state-window export with matching
past/present state names, an OGA runtime containing
`Generator.crop_to_accepted()`, and a `state_window` larger than the
verification block size. The adapter fails with an error if any of these is
missing.
The HIP EP package must be built from the corresponding state-window HIP EP
change; this DFlash directory does not contain the HIP EP compiler or kernel
implementation.

To produce the original windowed OGA source package from the non-windowed
Qwen3.6-27B export, follow
[OGA_WINDOWED_STATE_EXPORT.md](OGA_WINDOWED_STATE_EXPORT.md).

The first DFlash-specific step is to derive an OGA target model that exposes the hidden-state taps and full-block logits needed by the Python DFlash loop. The
source OGA model is left unchanged.

```bash
export SOURCE_MODEL=/absolute/path/to/Qwen3.6-27B_gpuep_1.0_gpu_128
export WINDOWED_SOURCE_MODEL=/absolute/path/to/Qwen3.6-27B_gpuep_1.0_gpu_128_state_window8_hipep
export DERIVED_MODEL_ROOT="$RUNTIME_ROOT/derived-models"
export DENSE_TARGET="$DERIVED_MODEL_ROOT/Qwen3.6-27B-hidden"
export WINDOWED_TARGET="$DERIVED_MODEL_ROOT/Qwen3.6-27B-hidden-windowed"

: "${HIPEP_ROOT:?Set HIPEP_ROOT to the packaged HIP EP distribution}"
: "${RUNTIME_ROOT:?Set RUNTIME_ROOT to the fresh refresh workspace}"
: "${ROCM_ROOT:?Set ROCM_ROOT to the TheRock SDK used by the HIP EP build}"
require_path() {
  test -e "$1" || {
    echo "Missing required path: $1" >&2
    return 1
  }
}
require_path "$HIPEP_ROOT" &&
require_path "$ROCM_ROOT/lib" &&
require_path "$SOURCE_MODEL/text.onnx" &&
require_path "$SOURCE_MODEL/genai_config.json" &&
require_path "$WINDOWED_SOURCE_MODEL/text.onnx" &&
require_path "$WINDOWED_SOURCE_MODEL/genai_config.json" &&
echo "Model, HIP EP, and ROCm paths: PASS"
unset -f require_path
test ! -e "$DENSE_TARGET" && test ! -e "$WINDOWED_TARGET" || {
  echo "Refusing to overwrite an existing derived target." >&2
  exit 1
}

python tools/dflash-hipep/build_onnx_target.py \
  --source "$SOURCE_MODEL" \
  --output "$DENSE_TARGET" \
  --target-layer-spec z-lab/Qwen3.6-27B-DFlash

```

The command above derives the target from the ordinary, non-windowed Qwen
export. Derive the windowed target separately from the matching windowed OGA
export; do not reuse the non-windowed derived directory:

```bash
python tools/dflash-hipep/build_onnx_target.py \
  --source "$WINDOWED_SOURCE_MODEL" \
  --output "$WINDOWED_TARGET" \
  --target-layer-spec z-lab/Qwen3.6-27B-DFlash
```

### Test the Modified OGA Model

Run the fast adapter contract tests first. These do not load the full model.

```bash
python -m unittest \
  tools/dflash-hipep/tests/test_oga_target_contract.py \
  tools/dflash-hipep/tests/test_build_onnx_target_paths.py
```

The adapter contract tests cover the rewind/replay path, the windowed
crop/no-replay path, and the checks that reject hybrid targets without a usable
state window, without loading the full model. The builder tests check that
`--force` never deletes a source model that overlaps the output directory.

```bash
python tools/dflash-hipep/tests/probe_oga_native_snapshot_restore.py \
  --model "$DENSE_TARGET" \
  --hipep-root "$HIPEP_ROOT"
```

Run the derived-target integration check for a windowed model. This validates
that the target loads through HIP EP, exposes the required hidden-state taps
and logits, and performs one crop with zero replay appends after partial
acceptance.

```bash
python tools/dflash-hipep/tests/validate_oga_target_integration.py \
  --model "$WINDOWED_TARGET" \
  --hipep-root "$HIPEP_ROOT" \
  --expect-mode window-crop
```

Run the integration check for the ordinary non-windowed target as well.
`--expect-mode rewind-replay` explicitly forces the rewind/replay path, which a
hybrid target without `state_window` requires:

```bash
python tools/dflash-hipep/tests/validate_oga_target_integration.py \
  --model "$DENSE_TARGET" \
  --hipep-root "$HIPEP_ROOT" \
  --expect-mode rewind-replay
```

For the Qwen3.6-27B windowed export, verify the actual slot promotion across
all exposed recurrent and convolution state tensors:

```bash
python tools/dflash-hipep/tests/probe_oga_window_crop_slots.py \
  --model "$WINDOWED_TARGET" \
  --hipep-root "$HIPEP_ROOT"
```

The probe should report exact promotion for every destination tensor and no
changes to non-destination slots.

The tests above verify that the integration is wired correctly: the target
loads, the required hidden-state taps are exposed, the intended rollback mode
is selected, snapshots restore exactly, and window slots are promoted
bit-for-bit.

## 3. Run Saved Wall-Profile Benchmarks and Accuracy Checks

We compare vanilla OGA target-only throughput (vanilla decoding), adapter block-size-1 throughput, and DFlash at the requested block sizes. It also saves a JSON summary with wall-time breakdowns, acceptance statistics, token parity, and boxed-answer parity. This is wall profiling from Python timers, not a `rocprof` trace.

```bash
RESULTS="$RUNTIME_ROOT/results/patched_oga_27b_gsm8k_20x512"
test ! -e "$RESULTS" || {
  echo "Refusing to overwrite existing results: $RESULTS" >&2
  exit 1
}
mkdir -p "$RESULTS"

python tools/dflash-hipep/profile_oga_dflash.py \
  --target "$DENSE_TARGET" \
  --draft-model z-lab/Qwen3.6-27B-DFlash \
  --tokenizer "$SOURCE_MODEL" \
  --max-samples 20 \
  --max-new-tokens 512 \
  --block-sizes 4 5 7 16 \
  --output "$RESULTS/profile_27b_gsm8k_20x512_b4_b5_b7_b16.json" \
  --hipep-root "$HIPEP_ROOT" \
  --force-replay \
  2>&1 | tee "$RESULTS/profile_27b_gsm8k_20x512_b4_b5_b7_b16.log"
```

Results that show using unwindowed path, bs7 has highest relative speedup. We then use bs7 for analyzing further improvement from windowed path down below. This block-size sweep is from the original November 2026 run and was not re-measured on the refreshed stack.


| **Block size** | **Speedup vs clean OGA** | **Dflash boxed answer vs bs1 boxed answer** |
| -------------- | ------------------------ | ------------------------------------------- |
| 4              | 1.62×                    | 17/17                                       |
| 5              | 1.69×                    | 17/17                                       |
| 7              | 1.93×                    | 17/17                                       |
| 16             | 1.02×                    | 17/17                                       |


For the final Qwen3.6-27B GSM8K comparison, run 100 samples for the windowed
no-replay path and the original non-windowed rewind/replay path, which requires
`--force-replay`. Use separate output directories so the results cannot be
mixed:

```bash
export FINAL_RESULTS="$RUNTIME_ROOT/results/qwen36_27b_gsm8k_100"
test ! -e "$FINAL_RESULTS" || {
  echo "Refusing to overwrite existing results: $FINAL_RESULTS" >&2
  exit 1
}
mkdir -p "$FINAL_RESULTS/windowed" "$FINAL_RESULTS/unwindowed"

python tools/dflash-hipep/profile_oga_dflash.py \
  --target "$WINDOWED_TARGET" \
  --draft-model z-lab/Qwen3.6-27B-DFlash \
  --tokenizer "$SOURCE_MODEL" \
  --max-samples 100 --max-new-tokens 512 --block-sizes 7 \
  --output "$FINAL_RESULTS/windowed/profile.json" \
  --hipep-root "$HIPEP_ROOT"

python tools/dflash-hipep/profile_oga_dflash.py \
  --target "$DENSE_TARGET" \
  --draft-model z-lab/Qwen3.6-27B-DFlash \
  --tokenizer "$SOURCE_MODEL" \
  --max-samples 100 --max-new-tokens 512 --block-sizes 7 \
  --output "$FINAL_RESULTS/unwindowed/profile.json" \
  --hipep-root "$HIPEP_ROOT" \
  --force-replay

python tools/dflash-hipep/gsm8k_eval.py \
  --results-file "$FINAL_RESULTS/windowed/profile.json" \
  --output-file "$FINAL_RESULTS/windowed/accuracy.json" \
  --block-size 7

python tools/dflash-hipep/gsm8k_eval.py \
  --results-file "$FINAL_RESULTS/unwindowed/profile.json" \
  --output-file "$FINAL_RESULTS/unwindowed/accuracy.json" \
  --block-size 7
```

Token divergence is not inherent to DFlash: the original PyTorch implementation preserves token parity between block-size-1 and wide speculative decoding when the model is loaded in FP32. In this exported OGA/HIP EP path, however, wide (`M > 1`) and sequential (`M = 1`) execution can use different provider kernels and floating-point reduction orders at the model's configured precision. The resulting small logit differences can eventually select a different token near a decision boundary. The windowed path additionally retains recurrent state from the wide verification pass, whereas rewind/replay regenerates accepted state sequentially. Because divergence has been observed with both rollback modes, it is not by itself evidence of an incorrect crop implementation. Use the GSM8K evaluation below for the end-to-end comparison, with boxed-answer correctness as the accuracy criterion.

These should be the results seen:


| **Metric**                       | **Windowed crop/no-replay** | **Non-windowed replay** |
| -------------------------------- | --------------------------- | ----------------------- |
| Clean OGA                        | 12.84 tok/s                 | 13.75 tok/s             |
| DFlash B7, GPU draft             | 42.39 tok/s                 | 33.27 tok/s             |
| Speedup vs clean                 | 3.30×                       | 2.42×                   |
| Clean OGA ground-truth GSM8K     | 77/100                      | 77/100                  |
| DFlash ground-truth GSM8K        | 76/100                      | 76/100                  |
| DFlash vs clean OGA boxed parity | 81/81                       | 80/80                   |

Drafting on the GPU instead of the CPU:

| **Rollback mode**       | **Draft device** | **Clean OGA** | **DFlash B7** | **Speedup vs clean** |
| ----------------------- | ---------------- | ------------- | ------------- | -------------------- |
| Windowed crop/no-replay | CPU              | 12.83 tok/s   | 32.75 tok/s   | 2.55×                |
| Windowed crop/no-replay | GPU              | 12.84 tok/s   | 42.39 tok/s   | 3.30×                |
| Non-windowed replay     | CPU              | 13.75 tok/s   | 26.96 tok/s   | 1.96×                |
| Non-windowed replay     | GPU              | 13.75 tok/s   | 33.27 tok/s   | 2.42×                |

These numbers were measured once per mode on gfx1151, with each mode in its
own process and the machine cooled to 45°C or below before each run. Running
all three modes back to back in one process, as the commands above do, can
thermally throttle the later modes. To reproduce these numbers, run each mode
separately with `--modes clean_oga`, `--modes adapter_baseline`, or
`--modes dflash`, and let the machine cool between runs. Add
`--draft-device cpu` to reproduce the CPU-draft rows. The CPU-draft and
non-windowed clean OGA numbers were measured on OGA v0.19; rerunning windowed
clean OGA on the current stack reproduced its earlier result (12.83 tok/s)
with identical output. The original November 2026 measurement on the previous
runtime stack, with the draft on the CPU, was 2.56× windowed and 1.99×
non-windowed.
