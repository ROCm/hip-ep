# Ahead-of-time Winograd on gfx1151: status and open directions

Working notes for the AOT (hipcc, no hiprtc) fp16 Winograd F(2x2,3x3) path. Branches on ROCm/hip-ep:

- `users/ayanshul/winograd-aot-table` (this branch, on `main` 0cb04c1a3): #1621's Winograd with #91's
  ahead-of-time kernels, shape-class instances, compile-time tuning, the per-arch table / spec mechanism.
- `users/ayanshul/winograd-aot-fusion`: the above plus residual-add fusion (same epilogue as AMD-SPE/hip-ep-2#99).

Design details: `docs/design/winograd-conv.md`.

## Goal

Ship Winograd on gfx1151 with no runtime compiler (first load stays seconds) and at least the speed of #1621's
hiprtc kernels in real models, without slowing models where Winograd should not run, within fp16 accuracy
(rel_l2 1e-2 vs ORT CPU).

## Where we are (gfx1151, Ryzen AI Max+ 395, 20 WGPs)

All numbers: #1520 builds on main 0cb04c1a3 that differ only in the Winograd implementation, LUT tuning,
variants interleaved per model; Winograd-off paths agree within 0.2 %.

| stage | geomean vs Winograd off | vs hiprtc | first load |
|---|---|---|---|
| #1621 hiprtc (shape-specialized JIT, quick-tunes 8 configs per shape by default) | 0.882 (19 models) | 1.00 | 48-244 s |
| #91 AOT as ported (5 generic runtime-shape instances, rule-picked config) | 0.982 (19 models) | slower on 9 models (worst +20 %) | 3-17 s |
| shape-class instances + compile-time tuning (this branch, before the review fixes) | 0.894 vs hiprtc 0.880 (9 models) | ~1.016 | 3-8 s |
| + review fixes (spill-free, 2-D grid, refit rule) | microbench: within 1 % of hiprtc on 6/9 shapes, faster on N=16 SD shapes | | |

### Why #91's generic instances lost

Not displacement (this base has no NHWC/KYXC pass). Two causes:

1. Runtime-shape writeback and epilogue: in 41110 the store path was ~2000 instructions in ~125 branchy blocks with
   8 VGPRs spilled, against 367 instructions in one block for the shape-specialized hiprtc kernel. The WMMA loop
   itself was nearly identical.
2. Config choice: hiprtc quick-tunes by default (`rocMlirAutotuneSpace` returns Quick when unset); the AOT rule's
   pick was ~4-7 % off the best instance.

### Shape-class instances

Runtime shape arguments, but a few properties fixed at compile time (template flags on the vendored MIGraphX
header, patches 0003/0004):

- `FULL_TILES`: H, W even and K % 16 == 0, so no partial tiles or channel masks;
- `C16`: C % 16 == 0 (non-C16 class instances use bitmask row bounds);
- bias present, branch-free epilogue `max(t, t*alpha)` with t = s + b (alpha 1 = none, 0 = ReLU, slope for
  LeakyRelu; slope > 1 is not folded).

41110 class: writeback 1 block, kernel 3026 -> ~1610 instructions, 0 spills. All shipped instances are spill-free
(41110, 81101, 81110 class + generic; 43101 and SK=2 removed). About 87 % of eligible conv work is in the class.

### Tuning and rule

At model compile the 3-4 precompiled instances are timed per distinct shape (warm-up, interleaved rounds, median,
3 % margin in favour of the rule's pick) and the pick is stored in the artifact; works on Linux and Windows
(library loaded next to the EP module). Without tuning, the rule gives 41110, and 81110 when N*C*K >= 1.5M.

### Residual fusion (fusion branch)

`conv -> [act] -> [* scalar] -> + residual -> [act]` fused into the Winograd epilogue (fp32, one rounding), RES
instances per class; the matcher rejects LeakyRelu slope > 1 and broadcast adds. Catalog-wide (224 models, 8556
eligible convs) residual tails are ~12.5 % of eligible conv work across ~130 models. Microbench: fused vs separate
add 4-5 % faster on chf/thm shapes; fused Winograd vs direct 1.21-1.28x on those shapes.

## Reference: MIOpen Fury

MIOpen (open source, ROCm/rocm-libraries `projects/miopen`) has a hand-written assembly Winograd F(2,3) solver for
gfx11/gfx12, `ConvWinoFuryRxS<2-3>` (`src/kernels/winograd/Conv_Winograd_Fury_v2_4_1_gfx11_*_fp16_fp16acc_f2x3_{c16,c32}_stride1.inc`):
persistent (one workgroup per CU, each owning a 16-output-channel slice, looping over a flat tile list), input
transform + in-kernel filter transform + WMMA + output transform + bias/activation in one kernel, no per-shape
specialization, fp16 accumulation on gfx11, no residual fusion. Same lineage as AMDMLSS's Fury backend.

Kernel-only (rocprofv3) on 9 of our shapes, against this branch after the review fixes:

| | ratio |
|---|---|
| Fury / ours | 0.685 geomean (0.56-0.85): ours is 1.46x slower |
| Fury / hiprtc-tuned | ~0.67 |
| Fury / direct rocMLIR conv | 0.55 |

e.g. 48->48 @ 512x512: Fury 195 us, ours 351 us; N=16 320->320 @ 90x160: 7.2 ms vs 9.8 ms.
Accuracy (MIOpenDriver verify): Fury's fp16 accumulation is ~1.9x the error of MIOpen's f2x3 kernel at small C and
~4.8x at C >= 640.

So the AOT path is near hiprtc, but both are ~1.5x from what this GPU can do for these convs. Fury is used here
only as a reference: hip-ep does not depend on MIOpen and will not ship MIOpen code; the goal is to bring our own
HIP kernel closer.

Where the gap is (time fit over 8 shapes, t = a * channel_units + b * output_blocks):

| term | Fury | ours | ours slower by |
|---|---|---|---|
| a: steady channel loop, per 16-channel unit | 18.4 ns | 24.8 ns | 1.35x |
| b: per output block (output transform, epilogue, store) | 16.8 ns | 38.1 ns | 2.3x |

That is why small-C shapes (e.g. C = 48) show the largest gap (1.79x). From the disassembly, Fury issues about
25 instructions per WMMA against our ~50: its input transform is packed fp16 add/sub done in registers directly in
the WMMA operand layout, its global loads are interleaved with compute as a second stream, and it holds two
fp16-accumulated result matrices per register set (which also halves its output transform). There is no
fp32-accumulating Fury for gfx11 (gfx12 has one).

## Open problems and directions to explore

1. **Close the gap in our own HIP kernel, keeping fp32 accumulation.** Candidates, in expected-gain order: cut the
   per-output-block path (merge output transform and epilogue, wider stores, dual-issue/packed math where fp32
   allows, hoisted address math); do the input transform in registers directly in WMMA operand layout (packed fp16
   add/sub; the transform is add/sub only); software-pipeline the global loads (prefetch the next tile while
   computing the current one); then a persistent K-slice loop with the transformed filter resident. An
   instruction-level comparison of the two kernels is in progress to rank these.
2. **Large-spatial K=32 shapes** (drw-like: C >= 64, K = 32, 1024x1024) stay ~10 % behind hiprtc, which picks
   KW=3 (43101) there. Needs a spill-free KW > 1 instance (KW > 1 currently requires fold_at_end off; buildable
   KW=2 variants spill 3-18 VGPRs).
3. **Per-arch table verdicts from in-model data.** Microbench verdicts disagree with in-model results for shapes
   inside fused chains; neighbouring rows can flip (e.g. 512->128 @ 72x84 loses while 384/640/768->128 win).
4. **Fusion beyond residual:** broadcast add (time embedding, ~7.7 % of eligible work, SD/UNet); a second residual
   level in RRDB blocks. Prologue fusion has almost no candidates (producers already fuse the activation).
5. **Accuracy budget:** more convs on Winograd raise accumulated error in deep chains; gate each table version on
   per-model rel_l2.

## Relation to AMD-SPE/hip-ep-2 and requests

- Built on #91 (AOT kernels, odd-C gate), #93/#94 (table mechanism, warp-coordinate gate) and #45 (fp32 epilogue).
- The fusion branch implements the same epilogue as #99, independently; it adopts #99's LeakyRelu slope > 1 fix
  and its integer-data bit-exact test.
- #93's table verdicts were measured on a base with NHWC/KYXC; on main (no channels-last pass) the losses came
  from kernel quality and config choice instead, so verdicts need re-measuring per base.
- Request: #91's step-A microbench data (110 shapes x configs) would let us cross-check our per-shape sweep.
- To avoid duplicate work, the directions above are open for whoever picks them up first.

Not worth pursuing (measured or analysed): SK=2 instances, 43101 in the default set, F(4x4,3x3) in fp16,
an analytic cost model instead of tuning, padding C/K in the filter store, fp16 accumulation in our kernel,
shipping MIOpen's Fury code.

## Known issues

- Table lookup: a placeholder row `(16, 320, 320, 90, 160, use = 0)` at exactly the neighbour-distance limit made
  N=16 640->320 @ 90x160 inherit "no" and run direct, although Winograd is faster there. Fix in progress: drop
  unmeasured placeholder rows, make a SPEC row imply use, and do not inherit a "no" verdict across a 2x change in
  C or K.
- Residual fusion is limited to shape-class convs (#99 also fuses general instances); the overlap of non-class
  shapes and residual tails is ~1.6 % of eligible work, so this is deferred.
- Large-spatial small-C convs (e.g. 64->64 @ 576x672) are memory-bound: fused Winograd (1.585 ms) still trails the
  direct conv (1.453 ms); the per-output-block work above is the lever there.
