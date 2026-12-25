---
title: Run models from Python
description: Install the four wheels bundled with HIP EP %VERSION%, select AMDGPU in an existing model directory, and run the Python text or vision-language benchmark.
---

The **{{ site.hip_ep_version }}** Windows Python archive includes four wheels
for running HIP EP with ONNX Runtime and ONNX Runtime GenAI. It also includes
text and vision-language benchmark scripts.

Before starting, obtain an OGA-ready ONNX model directory. It must contain
`genai_config.json` and the model and tokenizer files referenced by that
configuration. A base-model repository by itself is not enough. The
[Model Matrix]({{ '/docs/models/' | relative_url }}) identifies validated model
names and configurations and links to available downloads.

## 1. Prerequisites

| Item | Requirement |
|---|---|
| OS | Windows (amd64) |
| Shell | Windows PowerShell |
| GPU | A compatible AMD GPU with a current graphics driver that provides `amdhip64_7.dll` |
| Python | 3.14 (`cp314`), matching the wheel ABI tag |
| Model | An existing OGA-ready ONNX directory containing `genai_config.json` and the files it references |
| Network | Required to download the package and model. Pip also needs access to its configured package index unless the wheels' Python dependencies and the benchmark helpers are already cached |

## 2. Download the Python package

Download
[`{{ site.release_assets.windows_python }}`]({{ site.repo_url }}/releases/download/{{ site.hip_ep_version }}/{{ site.release_assets.windows_python }}).
The archive contains four wheels, the benchmark scripts and a metrics module.
Download the model files separately.

The four wheels have distinct roles:

| Wheel | Role |
|---|---|
| `onnxruntime_directml-*.whl` | ONNX Runtime with Plugin EP support |
| `onnxruntime_ep_amdgpu-*.whl` | AMDGPU umbrella EP used by OGA to load the selected backend |
| `onnxruntime_ep_hip-*.whl` | HIP EP plugin, compiler, custom kernels, hipBLASLt data, and packaged JIT/CRT support; its native payload shares the AMDGPU package directory |
| `onnxruntime_genai_directml-*.whl` | OGA's tokenizer, KV-cache, and generation runtime |

Use a model directory you already have. Its only required edit is the
`genai_config.json` change in section 4.

## 3. Install

Extract the archive and install the bundled wheels in a fresh Python 3.14
environment. Install the AMDGPU wheel before the HIP EP wheel because the
two packages place their native files in the same directory.

```powershell
Expand-Archive -Path .\{{ site.release_assets.windows_python }} -DestinationPath .\hipep-wheels

py -3.14 -m venv .venv
$python = '.\.venv\Scripts\python.exe'
$wheels = '.\hipep-wheels\wheels'

& $python -m pip install `
  (Get-Item "$wheels\onnxruntime_directml-*.whl").FullName `
  (Get-Item "$wheels\onnxruntime_genai_directml-*.whl").FullName
& $python -m pip install (Get-Item "$wheels\onnxruntime_ep_amdgpu-*.whl").FullName
& $python -m pip install (Get-Item "$wheels\onnxruntime_ep_hip-*.whl").FullName
```

## 4. Set the EP in `genai_config.json`

Put the existing model directory beside `hipep-wheels`. Text models use
`benchmark_e2e.py`; vision-language models use `vlm_benchmark.py` and require a
local image. Both run through `run_onnx.py --benchmark`.

Before the first run, open `<model-directory>\genai_config.json`. Under `model`
→ `decoder` → `session_options`, replace the existing `provider_options` block
with:

```json
"provider_options": [
  {
    "AMDGPU": {
      "profile": "hip"
    }
  }
]
```

Leave the rest of the file unchanged. OGA treats the model directory as the
runtime configuration, so both benchmark scripts read the provider from this
file rather than from a separate HIP EP command-line flag.

## 5. Run

Run the following examples from the working directory after configuring AMDGPU.
Set the model path to your local directory.

```powershell
$modelPath = '.\model-directory'
```

### LLM benchmark

Install the Python modules used by the text benchmark, then run it through the
environment-preparing launcher:

```powershell
& $python -m pip install numpy psutil pandas tqdm

& $python .\hipep-wheels\run_onnx.py --benchmark .\hipep-wheels\benchmark_e2e.py `
  -i $modelPath -l 128 -g 128 -r 5 -w 1 --use_random_tokens
```

| Flag | Purpose |
|---|---|
| `--benchmark <script>` | Run a benchmark script after preparing the package environment |
| `-i <dir>` | OGA-ready model directory |
| `-l <n>` | Prompt length |
| `-g <n>` | Tokens to generate |
| `-r <n>` | Benchmark repetitions |
| `-w <n>` | Warm-up runs |
| `--use_random_tokens` | Generate a synthetic prompt of the specified length |

The benchmark reports prompt processing and token generation throughput and
writes the results to `genai_e2e.json`.

### VLM benchmark

`vlm_benchmark.py` reports image-preprocessing time, time to first token, and
token-generation rate. Set `$imagePath` to your local image.

```powershell
& $python -m pip install psutil pillow numpy
$imagePath = '.\image.jpg'

& $python .\hipep-wheels\run_onnx.py --benchmark .\hipep-wheels\vlm_benchmark.py `
  --model_path $modelPath --image_path $imagePath `
  --max_tokens 128 --max_length 4096 `
  --num_iterations 5 --warmup_iterations 1 `
  --output_json vlm-results.json --verbose
```

| Flag | Purpose |
|---|---|
| `--benchmark <script>` | Run a benchmark script after preparing the package environment |
| `--model_path <dir>` | OGA-ready model directory |
| `--image_path <path>` | Input image |
| `--max_tokens <n>` | Maximum tokens to generate |
| `--max_length <n>` | Maximum sequence length |
| `--num_iterations <n>` | Benchmark runs |
| `--warmup_iterations <n>` | Warm-up runs |
| `--output_json <path>` | Results file |
| `--verbose` | Verbose output |

Check for `Device: AMDGPU` in the benchmark output to confirm that the AMDGPU
provider is active.

## 6. Troubleshooting

`run_onnx.py --benchmark` imports the AMDGPU package, which adds its native DLL
directory to `PATH`; the wrapper also sets `AMDGPU_EP_PATH` and points `LIB` at
that directory before starting the selected benchmark script. Use the wrapper
instead of launching either benchmark script directly.

| Symptom | Cause / Fix |
|---|---|
| `... is not a supported wheel on this platform` | Python is not 3.14. Recreate the venv with `py -3.14 -m venv .venv` |
| `lld-link: could not open 'amdhip64.lib'` | Use `run_onnx.py --benchmark`, not the benchmark script directly. If the wrapper still reports this error after all four bundled wheels were installed in the order above, the package is missing an import library required by that compilation path; record the wheel filenames and report the package issue |
| `lld-link: could not open 'msvcrt.lib'` | Use `run_onnx.py --benchmark`, which points `LIB` at the directory containing the packaged CRT import libraries. If it still fails, reinstall the wheels in a fresh environment in the order above |
| `Failed to load ... amdhip64_7.dll` | Install or update the AMD graphics driver. This DLL comes from the driver rather than from a separate ROCm wheel in the archive |
| EP not selected (falls back to CPU) | Confirm that `genai_config.json` contains `[{"AMDGPU":{"profile":"hip"}}]` and run through the wrapper. `Device: AMDGPU` is the direct confirmation in the VLM output; the text benchmark output does not expose an equivalent device line |
