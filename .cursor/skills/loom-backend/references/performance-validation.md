<!--
Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
Licensed under the MIT License.
-->
# Validation and performance measurement

Each gate below answers a different question. A performance claim needs all
of them, and every number in a PR should be recomputable from raw records
kept with SHA256SUMS.

## 1. Census: what changed in the compiled code

Build the base and head images for all 27 formats, both storages, the corpus
shapes and a spread of row counts (1-16, 24, 32, 64-16384) on every target.
Compare the launch each image predicts for each M (entry, dispatch, grid,
workgroup and a hash of the launched code object), for example with
`test-loom-packed-device predict <image.bin> <grid.so> <m>...`. Pass: zero
compile or prediction errors, changes only at the intended (format, storage,
M) points, and no change on targets the work doesn't cover. Rebuild any image
whose build was interrupted before counting; a cut build can leave an image
that looks complete. Build each image under a temporary name and rename it
on success.

## 2. Numerics

Run `Loom.DeviceNumerics`, `Loom.DeviceNumericsAllEncodings`,
`Loom.DeviceNumericsGolden`, `Loom.DeviceNumericsProduction`,
`PackedMatmulLaunch` and `HipepBackend.PackedMatmulRouting` on each target
whose code changed, at the exact head. A change claiming identical results
must also show byte-identical outputs against the base at the timed points.

## 3. Diff-timing: is the change faster

- **Points.** Every point the census changed on a corpus sample chosen before
  timing (for example shapes at evenly spaced N x K ranks), plus unchanged
  controls. Don't change the sample after seeing results.
- **Protocol.** Kernel time from a rocprofv3 trace, weights rotating through
  at least 128 MiB, the sweep's warm-up floor. For each (shape, format), run a
  quartet of separate processes in ABBA and BAAB order, so each point gets a
  ratio in both orders. The point's ratio is the geometric mean of the two.
- **Noise and regressions.** Noise per M band is the p95 of paired
  same-image repeats. A changed point is a regression candidate when it is
  slower than 1 + its band's noise in both orders. Confirm it with a
  fresh-process replay.
- **Pass.** The geometric mean over changed points is below 1, no regression
  is confirmed, and controls sit at 1.00. Report results by format, M band
  and shape, with short and long rows (K) separately.

## 4. Held-out set: does it generalize

Choose real-model shapes that appear in no corpus, plan or earlier set before
the change is frozen. Reveal them after the freeze, and score once with no
further changes under the same protocol and pass rule. A failure sends the fix
back to training data, microbenchmarks or rules, and the next freeze gets a
fresh set.

## 5. Comparison with llama.cpp's Vulkan backend

`docs/design/packed-matmul-benchmarking.md` has the shapes, the protocol and
the commands; the schedule sweep's `vulkan` and `compare` stages run it.

- Same machine, shapes, formats, row counts and cold-weight protocol. Time
  Vulkan with GGML's perf logger, twice per point in separate processes, and
  keep the faster.
- Time two Vulkan builds: one with integer dot products (what a current
  llama.cpp build uses) and one without. Integer dot changes Vulkan's speed
  mainly at M = 2-8 (Q4_K, Q5_K, Q8_0, IQ1_S).
- Report Vulkan time / Loom time (above 1 means Loom is faster), separately
  for decode (M = 1) and prefill (M = 128-512).
- Report output-projection (vocabulary-sized) shapes separately.
  llama.cpp usually stores that weight as Q6_K, Q5_K or Q8_0, and runs it at
  large M only for perplexity, all-logits or many parallel sequences.
- Vulkan's prefill quantizes activations to 8 bits and accumulates in F16,
  while Loom uses F16 operands with F32 accumulation. Say so next to any
  prefill comparison.

## Noise control

- Time only on a GPU no one else is using. Check `/sys/class/kfd/kfd/proc`
  and other users' CPU use before and after each hold, and discard holds that
  overlap other work.
- Don't compile during a timing hold. On APUs such as Strix Halo, the CPU and
  GPU share memory bandwidth.
- Laptops and WSL are screening machines, not timing references. Under a
  power cap the GPU clock wanders and runs far below a desktop's, and kernels
  slow down by uneven amounts (1.7-2.8x across formats and shapes on one
  gfx1151 laptop), so relative rankings can change. WSL has no kernel trace
  and no GPU Vulkan. Screen with interleaved A/B batches in one process, and
  time anything that ships on a reference machine with the protocol above.
