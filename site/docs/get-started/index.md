---
title: Get Started
description: "There are two ways to run HIP EP on an AMD GPU on Windows: the binary package and the Python package."
---

Both paths assume a Windows system with a supported AMD GPU and a current AMD
graphics driver. Each path takes you through installation and ends with a model
running on the GPU. The main difference is how HIP EP is installed and what
tools are available afterward. Choose the path that matches how you plan to use
HIP EP; the two paths are independent.

For source builds, see the [Windows quick start]({{ site.repo_url }}/blob/{{ site.hip_ep_version }}/docs/quick_start.md).
For Linux installation and builds, see the [Linux quick start]({{ site.repo_url }}/blob/{{ site.hip_ep_version }}/docs/quick_start_linux.md).

<div class="card-grid card-grid--fill" markdown="0">
  <div class="card">
    <p class="card__title">1 · Binary package</p>
    <p class="card__body">Extract the archive and run the bundled text benchmark. The vision-language benchmark uses Python 3.14.</p>
  </div>
  <div class="card">
    <p class="card__title">2 · Python package</p>
    <p class="card__body">Install the four bundled wheels in a Python 3.14 environment and run the supplied benchmark scripts.</p>
  </div>
</div>

## Which one

| If you want to | Read |
|---|---|
| Benchmark an ONNX model with the bundled Windows tools | [Run models with the binary package]({{ '/docs/get-started/binary-package/' | relative_url }}) |
| Use ONNX Runtime and OGA from your own Python code | [Run models from Python]({{ '/docs/get-started/python-package/' | relative_url }}) |

## Check that your GPU is covered

The table lists three RDNA 3.5 integrated GPUs covered by the Windows binary
package. The model benchmarks on this site were measured on Strix Halo
(`gfx1151`). To identify your adapter, run:

```powershell
Get-CimInstance Win32_VideoController |
  Select-Object Name, DriverVersion, AdapterCompatibility
```

| Adapter name contains | Architecture | Product family |
|---|---|---|
| Radeon 8060S / 8050S | `gfx1151` | Ryzen AI Max 300 ("Strix Halo") |
| Radeon 890M / 880M | `gfx1150` | Ryzen AI 300 ("Strix Point") |
| Radeon 860M / 840M | `gfx1152` | Ryzen AI 300 ("Krackan Point") |

The Windows binary archive also includes `gfx12` kernels. See
[supported hardware]({{ '/docs/' | relative_url }}#supported-hardware) and the
[release notes]({{ site.repo_url }}/releases/tag/{{ site.hip_ep_version }})
for platform details.

Also check that your AMD graphics driver is up to date. HIP EP uses the bundled
HIP runtime to communicate with the kernel-mode driver, and an outdated driver
can cause launch failures that are otherwise difficult to diagnose. If necessary,
install the current [AMD Adrenalin driver](https://www.amd.com/en/support).

## Before you start

**The Windows binary package does not require a separate ROCm installation.**
The archive includes the user-mode HIP runtime, the code-object manager and
hipBLASLt. The [Python package guide]({{ '/docs/get-started/python-package/' | relative_url }})
lists the bundled wheels and graphics driver requirements.

## What you get

| Tool | What it is for | Where it comes from |
|---|---|---|
| `hip-onnx-runner` | Run an ONNX model through the EP; dump outputs; compare against CPU results | binary package only |
| `hip-compiler`, `hip-mlir-opt`, `hip-inspect` | Compile and inspect the MLIR pipeline directly | binary package only |
| `onnxruntime_perf_test` | Measure steady-state inference latency for a single graph | binary package only |
| `model_benchmark` | Run an end-to-end generative benchmark, including prefill and decode, through OGA | binary package only |
| `model_mm`, `benchmark_multimodal.py` | Run the corresponding benchmarks for vision-language models | binary package only |
| `run_onnx.py`, `benchmark_e2e.py` | Run the Python text benchmark | Python package |
| `vlm_benchmark.py` | Run the Python vision-language benchmark | Both packages |

The binary package does not install anything into a system directory or register
global components. To remove it, delete the extracted directory.

The Python package is installed through pip, so it can be installed in a virtual
environment and removed with the environment when no longer needed.
