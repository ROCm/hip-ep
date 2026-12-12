# K-quant MMVQ autotune

The launch a K-quant MMVQ product runs in - the products of a decode step,
one or a few activation rows - in `kquant_matmul_kernel.hip`: the lanes an
output column takes (a wave, or groups of 8 or 16 lanes, and for a mixture of
experts' routed products also 2 or 4) and the threads a
workgroup holds. It follows [the MMQ autotune](../kquant_mmq/README.md): a
measured table per arch embedded in `custom_kernels_<arch>`, a
nearest-neighbour resolver with a validator, and a compiled-in heuristic as the
last resort.

## How a launch is resolved

The MMVQ launchers build a `KquantMmvqRequest` for every product and ask
`hip_kquant_mmvq_autotune_resolve()` (`kquant_mmvq_autotune.cpp`), which
caches each product's answer per thread:

1. **Kind and format - exact match.** The kinds are a dense product (also the
   parts of one launch, `hip_kquant_matmul_q8_1_parts`, as one product of all
   their rows), a dense gated linear unit, and a mixture of experts' routed
   product, routed gated linear unit and routes' weighted sum; each kind and
   format is its own kernel instantiation.
2. **Nearest measured point** in weighted log2 space over `rows` (N), `k` and
   `routes` (a token's selected experts). Distance 0 is an **Exact** hit,
   otherwise **Nearest**.

A point whose launch the device cannot run (lanes not narrower than its wave,
threads no whole number of waves), or that would idle over half its lanes on
every row (a routed row of a group of more than twice its Q8_1 groups, which a
point measured for longer rows may hold), is skipped for the next-nearest. No usable
point, or no table for the device, leaves the product to the **Heuristic**:
a wave a column and the default threads (a wave on gfx1151), and for a routed
row of fewer than two waves' Q8_1 groups the lanes that leave the fewest of
them idle.

## The table layout

FlatBuffers (`kquant_mmvq_autotune.fbs`), one arch per file: **`points[]`**,
each a measured winner - `kind`, `format` (`hip_kquant_format_t`; a GLU's gate
format), `lanes`, `threads`, and the literal dims `routes / rows / k` - and the
distance's weights. The loader rejects a table whose `schema_version`,
`kernel_abi` or `gpu_arch` does not match, and counts points it drops;
`KquantMmvqAutotuneUnitTest` asserts that count is zero.

## Files

| File | Role |
|---|---|
| `kquant_mmvq_autotune.fbs` | table schema (flatc via `schemas/CMakeLists.txt`) |
| `kquant_mmvq_autotune.h` | request/config/result structs and the C-ABI |
| `kquant_mmvq_autotune.cpp` | loader, resolver, validator, heuristic, the sweep's forced launch |
| `lut/<arch>.json` | the table, one point a line: the reviewable source |
| `lut/<arch>.fb` | what `custom_kernels_<arch>` embeds (`_emit_lut_registry`) |
| `tools/kquant_mmvq_autotune_sweep.cpp` | GPU sweep through the products' entry points with each launch forced (`hip_kquant_mmvq_autotune_force`) |
| `scripts/update_lut.py` | `build` (best CSV -> JSON) and `compile` (JSON -> .fb) |

## Updating the table

The sweep links the `custom_kernels_<arch>` library under test and times every
launch of each product in `shapes.csv` (`kind,format,N,K,routes,experts`: the
decode products of the models the table is for), as decode runs them: a dense
product cycles through enough copies of its weights that none is cached when
read again, a routed one routes the token to a different random set of
experts each call. A launch must reproduce the heuristic launch's products to
be ranked.

```bash
cd tools
make KERNELS_LIB=<build>/lib/Runtime/Kernels/libcustom_kernels_gfx1151.so
make run SHAPES=shapes.csv           # -> build/kquant_mmvq_best.csv
cd ../scripts
python update_lut.py build --best ../tools/build/kquant_mmvq_best.csv --arch gfx1151
python update_lut.py compile --arch gfx1151 --flatc <flatc>
```

A winner within 2% (`--margin`) of the heuristic's launch keeps the heuristic's.
`HIPDNN_KQUANT_MMVQ_LUT_LOG=1` logs each distinct resolution once. Bump
`kKernelAbi` in `kquant_mmvq_autotune.cpp` (and `KERNEL_ABI` in
`update_lut.py`) with a kernel change that invalidates measured winners.
