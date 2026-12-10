<!--
Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
Licensed under the MIT License.
-->
# Copilot code review instructions

hip-ep is an ONNX Runtime execution provider for AMD GPUs. The compiler lowers
ONNX operations through a custom MLIR HIP dialect to LLVM IR; generated code
dispatches to hipBLASLt and custom HIP kernels.

This file is a condensed copy of `docs/pr_review_checklist.md`. When one changes,
change the other in the same pull request.

## What to report

- Report concrete, verifiable problems in the diff: wrong results, crashes,
  silent fallback to CPU, ABI breaks, unsynchronized GPU reads, missing cache
  invalidation, and new behavior without a test.
- Cite the file and line for every comment.
- Skip formatting that clang-format or Ruff already enforces.
- When a claim depends on code outside the diff, ask a question instead of
  asserting it.
- Do not state an approval or merge verdict.

## Functional risk

- Say whether live results, control flow, fallback behavior, or the compiled body
  can change, and name the narrow cases that can still break.
- Separate an intentional bugfix from a behavior change.

## Architecture impact

- Flag changes to pipeline order, the dialect or ABI, runtime, allocators, or the
  artifact format. A local deletion or a tighter contract is not an architecture
  change.
- The compiler validates only what the IR needs to be well-formed: dtype, rank,
  static shape consistency, operand pairing, and ONNX spec rules. It must not
  duplicate the runtime's kernel coverage. A converter that refuses an input the
  op can express only because the runtime kernel lacks it is drift; flag it.
- A converter may refuse an input the HIP op cannot express, for example an
  attribute or operand the op does not have. That is not drift.
- A runtime-unsupported case must fail `Run`: `hipdnn_ep_state_set_error_flag`
  with a named code, or an equivalent channel. A bare `return -1` or an `fprintf`
  that the generated code ignores is a silent failure. Flag new ones. Do not block
  on existing wrappers that follow that pattern unless the PR makes it worse, for
  example by dropping an existing error flag or log.
- A change in runtime behavior for an existing artifact needs compiled-model cache
  invalidation. Check whether the wrapper ABI or the compiled artifact changes and
  whether the cache key covers it.

## Security

- Flag new parsing, file or network I/O, or memory operations driven by model or
  user input. Note any change that removes a crash or denial-of-service path.

## Merge to latest main

- Check whether the change still compiles and passes tests after merging the
  current `main`, not only against its own base. Green CI on an older base does
  not prove the merged result.
- If that cannot be checked from the diff, say it is not checked.

## Problem and root cause

- State the problem in terms of the observed failure: a wrong result, crash,
  fallback, or unsupported input.
- Say whether the fix removes the structural cause or handles only the instance it
  targets. A new parameter, branch, or special case added to an existing pattern is
  a symptom fix even when it is correct. Say so explicitly.
- Do not treat the PR description as evidence that the fix is the root fix.

## Repository invariants (report as blocking when violated)

- A host read of a GPU-computed value must use a synchronized HIP readback. Do not
  accept a bare `tensor.extract` or `memref.load` of device data, or a host read of
  mapped device memory without synchronization.
- Clear the HIP last-error state before a kernel launch and return
  `hipGetLastError()` after it. Never return `hipSuccess` unconditionally after
  `<<<>>>` or `hipLaunchKernelGGL`.
- Runtime-owned device transients use `hipdnn_ep_state_device_alloc` and
  `hipdnn_ep_state_device_free`, not raw `hipMalloc` or `hipFree`.
- Every transient allocation is pooled or rewritten as an output allocation.
- Functions called from generated code need `extern "C"` declarations in
  `lib/Runtime/hipdnn_ep_runtime.h`. Newly included runtime headers must be added
  to the bitcode build dependencies in `lib/Runtime/CMakeLists.txt`.
- Benchmarks must not run with `HIPDNN_EP_PERF=1` or `HIPDNN_EP_DEBUG=1`.
- Accuracy alone does not prove GPU execution. For a GPU claim, check that the test
  would fail if the graph silently fell back to CPU.

## Where things live

- ONNX-to-HIP conversion: `lib/Conversion/OnnxToHip/`
- HIP dialect: `include/hip/Dialect/`, `lib/Dialect/`
- HIP-to-LLVM lowering: `lib/Conversion/HipToLLVM/`
- Runtime: `lib/Runtime/`; custom HIP kernels: `lib/Runtime/Kernels/`
- Pass order: `docs/pipeline_pass_menu.md`
- Compiler and runtime contract: `docs/design/compiler-runtime-contract.md`
