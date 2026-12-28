<!--
Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
Licensed under the MIT License.
-->
# Benchmarking packed matmul against llama.cpp's Vulkan backend

This note describes how the Loom backend's packed matmul is compared with
llama.cpp's Vulkan backend, and how to reproduce a comparison. The numbers
belong in the PR that reports them; this note records the method.

## What is compared

One matrix product of a GGUF block-quantized weight W[N, K] and activations
A[M, K], with FP32 activations and output: Loom's `hip.matmul_packed`
compiled with the shipped schedule, against GGML's `MUL_MAT` on llama.cpp's
Vulkan backend. Both sides read the same bytes: the weights in GGML's block
layout, uploaded as they are, and the same activations (values exactly
representable in F16, stored as F32).

The two sides do not use the same arithmetic. Loom implements
`f16_operands_f32_accumulate_reassoc`: F16 operands and F32 accumulation.
llama.cpp's Vulkan kernels quantize the activations to 8 bits on their
integer-dot paths and may accumulate in F16 in their matrix kernels. Say so
next to any comparison, prefill in particular. Both sides' outputs are
checked against the same float64 reference: Loom's must fall within its
arithmetic contract's bound, and Vulkan's error is reported.

## What is reported

- For each point (format, N, K, M): Vulkan time / Loom time. Above 1 means
  Loom is faster.
- For each format: the geometric mean over the shapes, separately for
  decode (M = 1) and prefill (M = 128 to 512), and an All row over every
  point.
- Output projections (vocabulary-sized N) in their own table. llama.cpp
  usually stores that weight as Q6_K, Q5_K or Q8_0, and runs it at large M
  only for perplexity, all logits or many parallel sequences.
- Both Vulkan builds, labelled: one with integer dot products, as current
  llama.cpp builds use, and one without. Integer dot changes Vulkan's speed
  mostly at M = 2 to 8.
- The GPU and its compute units, the driver and ROCm versions, the hip-ep and
  llama.cpp commits, and where the raw records are kept.

## Shapes, formats and row counts

The comparison uses real projections that the schedule tables were not
tuned on, so it measures what a new model would see. The reports so far use
six projections from public models, none of them among the 123 shapes the
shipped tables were measured on (`lib/Loom/Ops/MatmulPacked/Schedules/sources`):

| N x K | Source |
|---|---|
| 2048 x 7168 | DeepSeek-V3 expert gate/up |
| 7168 x 2048 | DeepSeek-V3 expert down |
| 8192 x 3584 | Gemma-2-9B attention QKV (fused) |
| 7168 x 7168 | Yi-34B attention output |
| 21504 x 5376 | Gemma-3-27B FFN gate/up |
| 131072 x 5120 | Mistral-Nemo-12B output projection |

The formats are Q4_0, Q4_K, Q5_K, Q6_K, Q8_0, Q1_0, IQ1_S, IQ2_XXS, IQ2_XS,
IQ3_XXS and IQ3_S, at M = 1 for decode and M = 128, 256 and 512 for prefill.
Small-batch work adds row counts between them (M = 2 to 64).

## Protocol

Both sides follow the schedule sweep's measurement protocol:

- **Cold weights.** The weights rotate through copies totalling at least
  128 MiB, so every launch reads them from memory instead of a cache.
- **Warm-up.** At least 200 launches, lasting at least 0.3 s, before timing,
  so the GPU clocks settle.
- **Samples.** 25 timed launches; the point's time is their median.

Loom's time is the kernel time from a rocprofv3 kernel trace of
`test-loom-packed-device time-sampled`. Every launch must match the kernel,
grid and workgroup the CPU predicted for its M, and the first launch's
output must pass the float64 reference check, or the point stops the run.

Vulkan's time is the GPU time GGML's Vulkan performance logger reports for
each compute: device timestamps around the `MUL_MAT` node, every dispatch
GGML issues for it included (on the integer-dot paths, the activation
quantization too). Each point runs twice in separate processes, and the
faster run's median counts. A format GGML's Vulkan backend has no kernel for
is listed as unsupported and left out of the means; any other failure stops
the run, and running the stage again retries it.

Both sides run on one GPU. The Loom records carry the PCI bus id of the GPU
they ran on, the Vulkan side selects the Vulkan device with that id, and the
comparison refuses records from different GPUs. It also refuses Loom records
timed with another table or rules than the plan's, and points either side is
missing.

Time Loom, then each Vulkan build, then Loom again; each point keeps the
lower of its two Loom medians.

Keep the measurement clean:

- Time only on a GPU nobody else is using. Check `/sys/class/kfd/kfd/proc`
  and other users' CPU load before and after, and discard a run that
  overlapped other work.
- Don't compile while timing. On APUs such as Strix Halo the CPU and GPU
  share memory bandwidth.
- Use laptops and WSL only for screening. Under a power cap the GPU clock
  wanders and kernels slow down by uneven amounts, so rankings can change;
  WSL has no kernel trace and no GPU Vulkan.

## Running a comparison

The schedule sweep (`lib/Loom/Ops/MatmulPacked/Schedules/sweep/sweep.py`)
runs both sides from one work directory. `sweep.py --help` and each stage's
`--help` describe the inputs and outputs.

1. Configure and build hip-ep with `-DHIP_EP_ENABLE_LOOM=ON` and the Loom
   tests, as for the GPU tests: the sweep reads the mlir-translate, clang,
   gguf-py and GGML reference paths from the build's `CMakeCache.txt`.
2. Build llama.cpp with `-DGGML_VULKAN=ON`, at the commit the report names,
   twice: once with a `glslc` that supports `GL_EXT_integer_dot_product`
   (llama.cpp's configure step reports whether it does) and once with one
   that doesn't.
3. Build the Vulkan adapter, and the GGML reference library if the build
   doesn't have one, against each llama.cpp build:

   ```
   cmake -S test/unit/loom/ggml -B build-ggml-dot \
     -DLLAMA_SOURCE_DIR=<llama.cpp> -DLLAMA_LIBRARY_DIR=<integer-dot build>/bin
   cmake --build build-ggml-dot
   ```

4. Write a settings file (the work directory, the hip-ep build and the GPU's
   compute units) and a spec with `"schedule": "shipped"`. Use a new work
   directory for each benchmark: a work directory keeps the one plan it was
   created for, and the stages refuse builds and records of another schedule
   or table.

   ```json
   {"target": "gfx1151",
    "encodings": ["q4_0", "q4_K", "q5_K", "q6_K", "q8_0", "q1_0",
                  "iq1_s", "iq2_xxs", "iq2_xs", "iq3_xxs", "iq3_s"],
    "shapes": [[2048, 7168], [7168, 2048], [8192, 3584], [7168, 7168],
               [21504, 5376], [131072, 5120]],
    "ms": [1, 128, 256, 512],
    "schedule": "shipped",
    "selection": "six public-model projections outside the tuning corpus"}
   ```

5. On the CPU, with nothing timing on the machine:

   ```
   sweep.py --settings s.json plan bench.json
   sweep.py --settings s.json inputs
   sweep.py --settings s.json build
   sweep.py --settings s.json build --restore
   sweep.py --settings s.json predict
   ```

6. On the GPU, with the machine to itself:

   ```
   sweep.py --settings s.json time --samples 25
   LD_LIBRARY_PATH=<integer-dot build>/bin sweep.py --settings s.json vulkan \
     --adapter build-ggml-dot/libloom_ggml_vulkan.so --label integer-dot
   LD_LIBRARY_PATH=<other build>/bin sweep.py --settings s.json vulkan \
     --adapter build-ggml-plain/libloom_ggml_vulkan.so --label no-integer-dot
   sweep.py --settings s.json time --samples 25 --repeat 1
   ```

7. `sweep.py --settings s.json compare` prints one table per Vulkan build
   and shape group, and writes every point's times and ratios to
   `WORK/compare.json`.

Keep `WORK/plan.json`, `WORK/runs/` (the Loom and Vulkan records and the
isolation log of every run) and `WORK/compare.json` with SHA256SUMS, so
every number in a report can be recomputed.

A performance change needs more than this comparison: a census of the
launches it changes, diff-timing against its base and a held-out score
([loom-backend.md](loom-backend.md#validation-and-performance)).
