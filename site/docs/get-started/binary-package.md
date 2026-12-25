---
title: Run models with the binary package
description: Download the HIP EP %VERSION% Windows binary package, select AMDGPU in an existing model directory, and run its text or vision-language benchmark.
---

The **{{ site.hip_ep_version }}** Windows binary package is a portable HIP EP distribution. It
includes ONNX Runtime, ONNX Runtime GenAI, the user-mode ROCm runtime, and the
MSVC and UCRT import libraries. Extract the archive on a system with a compatible
AMD graphics driver installed.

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
| GPU | A compatible AMD GPU with a current graphics driver |
| Python | 3.14 (`cp314`) for the VLM benchmark only. The wheels in `wheels/` use this ABI; `model_benchmark.exe` does not use Python |
| Model | An existing OGA-ready ONNX directory containing `genai_config.json` and the files it references |
| Network | Required to download the package and model. The VLM dependency install also uses pip's configured package index unless those packages are already cached |

## 2. Download and extract the binary package

Download
[`{{ site.release_assets.windows }}`]({{ site.repo_url }}/releases/download/{{ site.hip_ep_version }}/{{ site.release_assets.windows }}).
The archive contains the portable `bin/`, `lib/`, and `wheels/` directories.
Models are distributed separately.

`tar` on Windows 10 and later extracts `.zip` files:

```powershell
mkdir gpu-test-package
tar -xf {{ site.release_assets.windows }} -C gpu-test-package
```

Use an existing model directory and edit only its `genai_config.json` before
running. Text models use `model_benchmark.exe`. Vision-language models use
`vlm_benchmark.py` and also require a local image.

```text
<working-directory>\
  {{ site.release_assets.windows }}
  gpu-test-package\
    bin\
    lib\
    wheels\
  <model-directory>\
    genai_config.json
  <image>
```

## 3. Set the EP in `genai_config.json`

OGA reads execution-provider settings from each model directory. Before the
first run, open `<model-directory>\genai_config.json`. Under `model` → `decoder`
→ `session_options`, replace the existing `provider_options` block with:

```json
"provider_options": [
  {
    "AMDGPU": {
      "profile": "hip"
    }
  }
]
```

Leave the rest of the file unchanged. Both `model_benchmark.exe` and
`vlm_benchmark.py` read this block. This model-level setting is an OGA contract:
the benchmark command does not independently override the model's provider.

## 4. Run

Run the examples from the working directory after configuring AMDGPU. Set the
model path to your local directory.

```powershell
$modelPath = '.\model-directory'
```

### LLM benchmark

Run `model_benchmark.exe` by its full path so it remains next to the DLLs in
`bin`.

```powershell
.\gpu-test-package\bin\model_benchmark.exe -i $modelPath -l 128 -g 128 -r 5 -w 1 -b 1 -v
```

| Flag | Purpose |
|---|---|
| `-i <dir>` | OGA-ready model directory |
| `-l <n>` | Prompt length |
| `-g <n>` | Tokens to generate |
| `-r <n>` | Benchmark repetitions |
| `-w <n>` | Warm-up runs |
| `-b <n>` | Batch size |
| `-v` | Verbose output |

Example output:

```text
Running warmup iterations (1)...
[PROMPT BEGIN]
[OUTPUT BEGIN]
Running iterations (5)...
Batch size: 1, prompt tokens: 128, tokens to generate: 128
```

### VLM Benchmark (multimodal models)

`bin/vlm_benchmark.py` reports image-preprocessing time, time to first token,
and token-generation rate. The commands below install the bundled wheels and
load ONNX Runtime and the AMDGPU DLLs from the extracted package. Set
`$imagePath` to your local image.

```powershell
py -3.14 -m venv .venv
$python = '.\.venv\Scripts\python.exe'
$wheels = (Get-ChildItem .\gpu-test-package\wheels\*.whl).FullName
& $python -m pip install $wheels psutil pillow numpy

$bin = (Resolve-Path .\gpu-test-package\bin).Path
$imagePath = '.\image.jpg'

@'
import ctypes
import os
from pathlib import Path
import runpy
import sys

bin_dir = Path(sys.argv[1])
with os.add_dll_directory(str(bin_dir)):
    os.environ["PATH"] = str(bin_dir) + os.pathsep + os.environ.get("PATH", "")
    runtime = ctypes.WinDLL(str(bin_dir / "onnxruntime.dll"))
    script = str(bin_dir / "vlm_benchmark.py")
    sys.argv = [script, *sys.argv[2:]]
    runpy.run_path(script, run_name="__main__")
'@ | & $python - $bin --model_path $modelPath --image_path $imagePath `
  --max_tokens 128 --max_length 4096 --num_iterations 5 --warmup_iterations 1 `
  --output_json .\vlm-results.json --verbose
```

| Flag | Purpose |
|---|---|
| `--model_path <dir>` | OGA-ready model directory |
| `--image_path <path>` | Input image |
| `--max_tokens <n>` | Maximum tokens to generate |
| `--max_length <n>` | Maximum sequence length |
| `--num_iterations <n>` | Benchmark runs |
| `--warmup_iterations <n>` | Warm-up runs |
| `--output_json <path>` | Results file |
| `--verbose` | Verbose output |

In the output below, `Device: AMDGPU` is the benchmark's direct confirmation
that the AMDGPU provider is active:

```text
Loading model...
Device: AMDGPU
Prompt: <|im_start|>user
Running 1 warmup iteration(s)...
Running 5 benchmark iteration(s)...

============================================================
VLM BENCHMARK RESULTS
============================================================
```
