# rope / Xfp16_Wfp16_Yfp16

Unit test for `hip_rope_forward` (`hip/rope_kernel.hip`), half-rotated
(`interleaved = 0`), with fp16 input (`X`), cos/sin tables (`W`) and output
(`Y`).

## What it checks

Every output is compared with a CPU reference computed in fp32 from the fp16
inputs: the pair (x0, x1) of columns d and d + rotary_dim / 2 becomes
x0 * c - x1 * s and x0 * s + x1 * c. The kernel computes in fp16, so a rotated
value must be within 3e-3 + 2e-3 * |ref| of the reference (a few fp16 ulps);
a column past `rotary_dim` must be copied bit for bit.

The table forms are how token (b, s) finds its cos/sin row:

| Table | position_ids | Rows | Row of token (b, s) |
|---|---|---|---|
| `token` | none | batch * seq | b * seq + s |
| `position` | none | seq | s |
| `shared` | none | 1 | 0 |
| `ids` | [batch, seq], some outside the table | 37 | position_ids clamped to [0, 36] |

The first three are a per-token cos/sin table and its broadcasts over batch
and over batch and sequence, as an exported graph that multiplies by cos and
sin may leave them. Any other row count
without position_ids must be refused: every tier also runs 3 rows for batch 2,
seq 5, which must return non-zero and leave the output untouched (the entry
prints a "cos/sin rows" line for it; that is expected).

Every element is written and nothing outside the output: each case runs twice
with two different fill bytes and 64 guard elements on each side. Both
layouts run: BSNH (`[B, S, H, D]`, also the 3-D `[B, S, H * D]`) and BNSH
(`[B, H, S, D]`).

## Coverage

`--coverage N` (or `HIPDNN_UT_COVERAGE`, default 3) picks the cases.

| Tier | Cases |
|---|---|
| 1 | every table form in BSNH, and token, position and shared in BNSH (7) |
| 2 | + partial rotation in both layouts, a one-token decode, shared with a batch of one (11) |
| 3 | + 256 token-major rows of 32 x 128, 4 x 64 rows of a position table (13) |

## Targets

```
make test        HIP_SDK=<sdk> [OFFLOAD=--offload-arch=<gfx>] [COVERAGE=1|2|3]
make test_custom HIP_SDK=<sdk> [BATCH=<b>] [SEQ=<s>] [HEADS=<h>] [HEAD_DIM=<d>]
                 [ROTARY_DIM=<r>] [LAYOUT=bsnh|bnsh] [TABLE=token|position|shared|ids]
                 [SEED=<seed>]
make build ...
make clean
```

`test_custom` runs one case through the same check and timer as the suite:

| Make | Exe flag | Default | Meaning |
|---|---|---|---|
| `BATCH` | `--batch` | 1 | Batch, 1..4096. |
| `SEQ` | `--seq` | 7 | Sequence length, 1..65536. |
| `HEADS` | `--heads` | 32 | Heads, 1..256. |
| `HEAD_DIM` | `--head-dim` | 128 | Head size, 2..1024. |
| `ROTARY_DIM` | `--rotary-dim` | `HEAD_DIM` | Rotated columns, even, at most `HEAD_DIM`. |
| `LAYOUT` | `--layout` | `bsnh` | `bsnh` or `bnsh`. |
| `TABLE` | `--table` | `token` | `token`, `position`, `shared` or `ids`. |
| `SEED` | `--seed` | 0 | Seed of the random inputs, >= 0. |

Unknown or out-of-range arguments exit 2.

## Timing

Every passing case is timed with the shared UT timer
(`common/hip_adaptive_timing.h`) and writes `UT_TIMING` /
`UT_TIMING_BINDING` records; `time_ms` in `out/results.csv` is its mean.
`TIMING=screen|standard|confirm` (default `standard`) selects the preset and
`ADLX_INCLUDE=<dir>` optionally adds GPU clock sampling.

## Architectures and MODE

`OFFLOAD` defaults to `--offload-arch=gfx11-generic` (gfx115x); pass
`--offload-arch=gfx1151`, `gfx1170` or `gfx1171` for a chip build.

The op has no autotune table and no tuner; `MODE` only labels
`out/results.csv`, and every row's `config` is `fixed:rope`.
