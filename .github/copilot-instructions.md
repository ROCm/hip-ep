<!--
Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
Licensed under the MIT License.
-->
# Copilot code review instructions

hip-ep is an ONNX Runtime execution provider for AMD GPUs. The compiler lowers
ONNX operations through a custom MLIR HIP dialect to LLVM IR; generated code
dispatches to hipBLASLt and custom HIP kernels.

This file is the only copy of the pull request review checklist.
`docs/pr_review_checklist.md` points here and holds no review content of its own.
Human reviewers and GitHub Copilot code review both read this file.

## What to report

- A human review reports each section below, even when the answer is that
  nothing was found. A review that stays silent on a section is incomplete,
  because the reader cannot tell "checked, clean" from "not checked". Copilot
  comments inline on the diff and cannot be relied on to cover every section, so
  a human still answers every section.
- GitHub Copilot: begin every inline comment with the section it belongs to in
  square brackets: `[Functional risk]`, `[Architecture impact]`, `[Security]`,
  `[Merge to latest main]`, `[Problem and root cause]`, or
  `[Repository invariant]`. Use `[Other]` only when no section fits. In the
  review summary, list each section with its findings or `Checked, nothing
  found`. For a section that needs data outside the diff (the merge simulation,
  CI on `main`), write `Not checked: needs git or CI data` instead of guessing.
- Every finding cites a concrete `file:line` that can be verified against the
  diff. A finding without a verifiable location is a question for the author,
  not a finding.
- Report concrete problems: wrong results, crashes, silent fallback to CPU, ABI
  breaks, unsynchronized GPU reads, missing cache invalidation, and new behavior
  without a test.
- Skip formatting that clang-format or Ruff already enforces.
- When a claim depends on code outside the diff, ask a question instead of
  asserting it.
- Do not state an approval or merge verdict.

### Follow-up reviews

A review after the first one was requested on purpose, usually after the author
addressed earlier comments. Keep it focused on what changed.

- Comment on lines the pull request's own diff changed since the previous review.
  A rebase or a merge of `main` is not a change by the author; do not review code
  that arrived only through it.
- Do not repeat a finding from an earlier review thread that is resolved or that
  the author answered, unless the new code reintroduces the problem. Then cite the
  earlier thread and the new line.
- Do not add new hypothetical edge cases to code that did not change since the
  previous review. Raise a missed problem in unchanged code only when it is a
  concrete defect from the list above.

## Functional risk

Say whether live results, control flow, fallback behavior, or the compiled body
can change. Name the narrow cases that can still break. Separate an intentional
bugfix from a behavior change.

## Architecture impact

Say whether the change touches pipeline order, dialect or ABI, runtime,
allocators, or artifact format. A local deletion or a tighter contract is not an
architecture change. Say which layers stay the same.

Layer responsibilities:

- The compiler validates only what the IR needs to be well-formed: dtype, rank,
  static shape consistency, operand pairing, and ONNX spec rules. It must not
  duplicate the runtime's implementation coverage (which parameter combinations
  a kernel supports). A new runtime-unsupported case belongs in the runtime, so
  a future fix changes only the runtime module.
- A converter may refuse an input the HIP op cannot express (no attribute or
  operand exists for it, for example `softcap` or quantization scales on an op
  that has neither). That is an IR-expressibility gate, not drift. A converter
  that refuses something the op can express only because the runtime kernel
  lacks it is drift. Flag it and say whether the PR extends or fixes it.
- A runtime-unsupported case must surface as an error the caller reads:
  `hipdnn_ep_state_set_error_flag` with a named code, or an equivalent channel
  that makes `Run` fail. A bare `return -1` or an `fprintf` that the generated
  code ignores is a silent failure. Check every new failure path in the runtime
  wrappers and kernels, and state whether the failure fails `Run`. Many existing
  wrappers already return `-1` with only an `fprintf`, and some converters
  already pass runtime-unsupported features through. A PR that follows that
  pattern reports a pre-existing repository-wide gap, not a new defect; do not
  block on it. Block only when the PR makes it worse, for example by dropping an
  existing error flag or log. Note a missing stderr log as a non-blocking gap.
- Changing the runtime's behavior for an existing artifact requires cache
  invalidation. Check whether the change alters the wrapper ABI or the compiled
  artifact, and whether the compiled-model cache key covers that change.

## Security

Say whether the diff adds attack surface (parsing, file or network IO, memory
operations driven by model or user input) or removes a crash or denial-of-service
path. New tests count only if they read external input or open a new trust
boundary.

## Merge to latest main

Check whether the PR still compiles and passes tests after merging the latest
`main`, not only against its own base. Do this even when the PR is textually
mergeable or its CI is green on an older base.

- Compare the PR base with the current `main` head. If the PR is behind,
  simulate the merge (for example `git merge-tree --write-tree` against the
  current `origin/main`) and report any textual conflicts.
- For clean merges, check whether the PR's changed symbols, assembly syntax, ABI
  signatures, or test CHECK lines still match what `main` now emits. Changes that
  conflict semantically (for example an old operator syntax in a new test) count
  as failures even without a textual conflict.
- Check the latest `main` CI. If `main` is already red on a file this PR touches,
  say so and name the failing test, because the PR cannot be verified green until
  `main` is fixed or the PR is rebased.
- Report whether the PR's CI ran on its current head and whether it covers the
  post-merge state. Green CI on an old base does not prove the merged result
  compiles.
- If the merge cannot be simulated, say so and list what was not checked. Do not
  report a PR as safe to merge on this point without evidence.

A workflow posts these facts as a comment, computed by a script rather than
inferred by a model. The design is in `docs/pr_ai_review.md`.

## Problem and root cause

State the problem the PR solves in one or two sentences, in terms of the observed
failure or missing capability (what wrong result, crash, fallback, or unsupported
input). Do not restate the PR title or the PR's own motivation without checking it
against the code.

Then judge whether the fix is fundamental:

- Name the structural cause the fix sits on (for example an implicit contract
  carried by tensor shapes, duplicated positional ABI signatures, a missing
  verifier, a missing lowering rule, or an ordering assumption between passes).
- Say whether the PR removes that cause or only handles the instance it targets.
  A patch that adds one more parameter, branch, or special case to an existing
  pattern is a symptom fix even if it is correct. Say so explicitly.
- Name at least one alternative at the level of the cause when it exists (for
  example making a derived value an explicit attribute, a single config struct
  instead of positional arguments, decomposing into existing ops, or handling the
  case in one shared helper). Say what each costs, and do not recommend an
  alternative that was not checked against the code.
- Check whether the same class of bug already occurred elsewhere in the repo or in
  recent PRs. Cite the earlier occurrence when it exists.
- Separate "correct and acceptable for this PR" from "fundamental fix". A PR can be
  correct and mergeable while still not being the root fix. Report both verdicts.
- Do not treat existing reasoning in the PR body, prior review comments, or a
  previous review as evidence that the fix is the root fix.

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
