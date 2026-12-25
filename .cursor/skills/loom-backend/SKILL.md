<!--
Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
Licensed under the MIT License.
-->
---
name: loom-backend
description: Work on hip-ep's Loom compiler backend for packed (GGUF block-quantized) matmuls - the compile pass and runtime launcher, Loom kernel recipes and decoders, per-target schedule tables and tuning, and performance validation against llama.cpp's Vulkan backend. Use when changing, debugging or measuring anything under lib/Loom, test/unit/loom or test/lit/Loom, adding a format or GPU target, or retuning a schedule.
---

# Loom backend (packed matmul)

Loom is an optional compiler backend (`HIP_EP_ENABLE_LOOM=ON`, default `OFF`;
Linux or Windows, real runtime only). The `loom-compile` pass hands each
operation to the operator provider that owns it; packed matmul's provider
compiles each `hip.matmul_packed` with Loom recipes into a code-object image
plus a host grid function, and `wrap_packed_matmul` launches the one dispatch
the grid function selects for each M. Read `docs/design/loom-backend.md`
(architecture, rules, decisions and the plan for more operators) and
`docs/design/packed-matmul-loom-backend.md` before any non-trivial change;
`lib/Loom/Toolchain/README.md` covers the pinned toolchain and
`lib/Loom/Ops/MatmulPacked/Schedules/README.md` the schedules.

## Invariants

- **Loom off changes nothing.** Non-Loom builds compile, link and register
  tests exactly as before; nothing emits `hip.matmul_packed` without Loom.
- **Recipes are format-blind.** Outside `lib/Loom/Formats`, no recipe tests or
  switches on a format or calls a format-named function, and no table entry
  names a format. A format is a decoder, a `Formats.def` row and capability
  declarations; every capability has a generic path. `Loom.FormatBlindRecipes`
  enforces it.
- **Targets stay independent.** A path tuned on one GPU goes behind a template
  that is off by default (`packed_rdna.loom`) and is enabled in that target's
  rules (`Schedules/gfx1151.rules.loom`). Prove that other targets' compiled
  images are byte-identical.
- **Admission matches lowering.** The GGML frontend and `hipep_backend` share
  one admission check (`PackedMatmulAdmission.h`); a node the backend admits
  must always lower. A new lowering constraint goes into that check.
- **Numerics follow the contract.** Loom implements
  `f16_operands_f32_accumulate_reassoc` with matching activation and output
  storage. A change that claims identical results must show byte-identical
  outputs; cheaper arithmetic (8-bit activations, F16 accumulation) needs the
  maintainers' decision first.
- **Schedule data is generated.** Never hand-edit `*.lut.json`; change the
  sources or generator options and run `regenerate.py`
  (`Loom.ScheduleTablesUpToDate` checks the result).

## Where things live

| Path | Contents |
|---|---|
| `lib/Loom/Core` | device target, host-launch lowering (grid function), schedule-table lookup and forwarding |
| `lib/Loom/Runtime` | HPM1 image schema and checks, `wrap_packed_matmul` launcher |
| `lib/Loom/Formats` | `Formats.def`, decoder recipes and capabilities, IQ codebooks |
| `lib/Loom/Targets` | processor recipes: wave size, hardware facts, grid limits, flags |
| `lib/Loom/Ops/MatmulPacked` | compile pass and packed compiler, lowering, matmul recipes, `Schedules/` (tables, target rules, sources, generator, sweep) |
| `lib/Loom/Toolchain`, `lib/Loom/Tools/prepare` | pinned toolchain builder, `hip-loom-prepare` |
| `test/unit/loom`, `test/lit/Loom` | `Loom.*` CTests (CPU and GPU), golden decode data, lit tests |

## Read the reference for the task

- Compile pass, packed compiler, prepare tool, image and launcher, admission,
  cache identity, toolchain pin and common errors:
  [references/compiler-and-runtime.md](references/compiler-and-runtime.md)
- Recipe layout, decoders and capabilities, templates and target rules,
  adding a fast path, bitwise arguments, register and LDS budgets:
  [references/kernel-recipes.md](references/kernel-recipes.md)
- Built-in schedule, tables and forwarding, generator options, sweep and
  retune workflow: [references/schedules-and-tuning.md](references/schedules-and-tuning.md)
- Census, numerics, diff-timing, noise control, held-out sets, Vulkan
  comparison and reporting:
  [references/performance-validation.md](references/performance-validation.md)

## Before calling a change done

Run the Loom CPU tests (`ctest -R '^Loom\.' -LE gpu`, which need no GPU), a
census on every target (the compiled launches change only where intended), the
GPU tests on each target the change affects (`ctest -R '^Loom\.' -L gpu` plus
the backend tests the performance reference lists), and, for performance
changes, diff-timing on a fixed corpus sample followed by a held-out set chosen
before the change was frozen. The performance reference describes each gate.

## Improvements, fixes and enhancements found along the way

Keep each change to its own purpose. For a bug, missing test, schedule gap,
tooling problem or other improvement outside the current task, recommend a
GitHub issue to the user instead of folding it in: repository `ROCm/hip-ep`,
title starting with `Loom:`, label `bug` or `enhancement`, assignee
`fhanuman`, and a body with the problem, the evidence (commit, shapes,
formats, row counts, numbers) and the proposed change. Create it only after
the user agrees, for example
`gh issue create -R ROCm/hip-ep --assignee fhanuman --label enhancement --title "Loom: ..." --body-file issue.md`.
