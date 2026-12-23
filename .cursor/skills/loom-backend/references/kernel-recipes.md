<!--
Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
Licensed under the MIT License.
-->
# Kernel recipes, decoders and target rules

## Layout

| Path under `lib/Loom/` | Role |
|---|---|
| `Ops/MatmulPacked/Recipes/projection.loom` | the projection entry: one verified packed layout, M the only live dimension; row and matrix paths share the packed decoder |
| `.../matmul/commands/` | kernel selection per M: `f32_default.loom` (built-in FP32 choice), `f32_rdna_prefill.loom` (large-M tiles), `f32_measured.loom` (table-driven), `f16*.loom` |
| `.../matmul/kernels/` | launchable kernels: row kernels (`rows_f32*.loom`, `rows_f16*.loom`) and WMMA tiles (`wmma_rows_f32*.loom`, `wmma_f16*.loom`) |
| `.../matmul/cores/` | shared contractions: block dots, IQ dots (`iq_dot`, `iq_group_dot`, `iq2_codebook`), WMMA cores |
| `.../matmul/schedules/` | templates with neutral defaults (`packed_rdna.loom`, `packed_preferences.loom`) and decode preferences |
| `Ops/MatmulPacked/Schedules/<target>.rules.loom` | the target's measured overrides of those templates |
| `Formats/Formats.def`, `Formats/Recipes/quantization/ggml/` | format registry, decoders (`packet.loom`, `iq.loom`, `k_blocks.loom`, ...) and capability declarations (`capabilities.loom`) |
| `Targets/Recipes/targets/` | wave size, hardware facts, grid limits per processor |

The format, N, K, storage and arithmetic policy are compile-time arguments;
the row count may be dynamic. Capability queries and template choices fold
away, so each compiled kernel contains only its selected path.

## Adding a fast path

1. Implement it in the generic kernel or core, keyed on a decoder capability
   (declared in `capabilities.loom`), never on a format name. Keep a generic
   path for decoders that don't declare the capability.
2. Gate it with a template declared in `packed_rdna.loom` whose default keeps
   today's behavior, and enable it in the target's rules file (for example
   `template.def<...> priority(2)` in `Schedules/gfx1151.rules.loom`). Other
   targets then compile exactly what they did before; RDNA4's owner enables it
   for gfx1201 after timing it there.
3. Prove scope with a census (see performance-validation.md): only the
   intended formats, storages and row counts change, and other targets are
   byte-identical.
4. Add device numerics cases that reach the new path. Existing cases may sit
   below a new threshold; for example, cases with N = 65 or 129 never reached
   tiles enabled from 256 columns.

## Keeping unrelated code unchanged

- Moving shared code into a helper can change the code of every kernel that
  inlines it, on every target. If a census shows unrelated kernels changing,
  keep both branches inline under the template instead.
- A launch whose count can fold to zero must sit under `scf.if`; see
  compiler-and-runtime.md.
- Removing dead code can still reorder instructions elsewhere (one scalar move
  placed differently). Report such differences exactly; don't claim
  byte-identical output unless the census shows it.

## Bitwise equality

State why a change preserves results, and check it with byte-identical
outputs:

- Rounding decoded weights to F16 once, where every later use rounds the same
  value to F16, is exact.
- `a * (-b) == -(a * b)` exactly for finite values, so applying a sign before
  or after the scale multiply gives the same bits.
- `fma(g, d, d * δ)` equals `d * (g + δ)` rounded once when `d * δ` and
  `g + δ` are exact (δ a power-of-two fraction); only a zero scale can change
  the sign of a zero weight.
- Changing the order of the K reduction (a different tile or split) changes
  results within the numerics bound, not bitwise. Say so instead of claiming
  identity.

Equal worst-error ratios or a passing tolerance test don't show identity.
Compare the output bytes with the base kernel's, and assert which kernel each
case ran: a schedule change can route a test to another kernel while every
numerics check still passes.

## Register, LDS and occupancy budgets

Read the ISA of the changed kernels (instruction counts per weight: VMEM,
VALU, LDS, waits; VGPRs; spills) before timing. Lessons so far on RDNA3.5 and
RDNA4:

- Tiles that hold more rows or columns per wave raise VGPRs. The eight-row
  tile with two columns per wave spilled at about 132 VGPRs, so it keeps one
  column.
- A 16 KB lookup table in LDS cut occupancy and gained nothing. The packed
  4 KB form of the IQ1 grid, expanded in registers, did gain at M = 1.
- Narrow projections launch few workgroups. The IQ row tiles lost 1.2-2.7x at
  N = 1 and 48 and only win from N = 256.
- Some losses track a shape property, not row length. The IQ2 eight-row tile
  lost at 56 and 64 blocks per row but not at 54 and 60. Check counters
  before writing a threshold rule.

## Decoder work

A new format needs its decoder, its `Formats.def` row, capability declarations
and golden decode data in `test/unit/loom/data/golden-decode`. IQ codebooks
come from `codebooks.bin`, which `extract_codebooks.py` regenerates and
`Loom.Codebooks` checks. Decoders must match GGML bit for bit; the golden
tests and `Loom.DeviceNumericsAllEncodings` enforce it.
