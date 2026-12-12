# K-quant MMQ autotune

The tile width (activation columns a tile: 16, 32, ..., 128) a K-quant MMQ
product runs in (`kquant_mmq_launch.h`), dense or a mixture of experts' routed
product. It follows the design of [the GQA autotune](../gqa/README.md): a
measured table per arch embedded in `custom_kernels_<arch>`, a
nearest-neighbour resolver with a validator, and a compiled-in heuristic as the
last resort.

## How a width is resolved

`kquant_mmq_plan.hip` builds a `KquantMmqRequest` for every product and asks
`hip_kquant_mmq_autotune_resolve()` (`kquant_mmq_autotune.cpp`):

1. **Format and routing - exact match.** Each weight format is its own kernel
   instantiation, and a routed product's grid spans every expert's tiles.
2. **Nearest measured point** in weighted log2 space over `columns` (the
   columns the tile is chosen for: a dense product's activation rows, a routed
   one's rows an expert sees on average), `rows` (N), `k` and `experts`.
   Distance 0 is an **Exact** hit, otherwise **Nearest**.

The request carries the format's row tile at each width (`tile_rows`, kernel
facts the caller has); a width runs a product when its row tile divides the
product's rows. A point whose width does not is skipped for the next-nearest.
No usable point, or no table for the device, leaves the product to the
**Heuristic**, llama.cpp's choice on RDNA 3.5: the narrowest width that covers
the columns in the fewest tiles, or the bounded tile (`tile_width` 0) when no
width runs the product.

## The table layout

FlatBuffers (`kquant_mmq_autotune.fbs`), one arch per file: **`points[]`**,
each a measured winner - `format` (`hip_kquant_format_t`), `routed`,
`tile_width`, and the literal dims `columns / experts / rows / k` - and the
distance's weights. A config is one width, as small as an index into a config
pool would be, so there is no pool. The loader rejects a table whose
`schema_version`, `kernel_abi` or `gpu_arch` does not match, and counts points
it drops; `KquantMmqAutotuneUnitTest` asserts that count is zero.

## Files

| File | Role |
|---|---|
| `kquant_mmq_autotune.fbs` | table schema (flatc via `schemas/CMakeLists.txt`) |
| `kquant_mmq_autotune.h` | request/config/result structs and the C-ABI |
| `kquant_mmq_autotune.cpp` | loader, resolver, validator, heuristic |
| `lut/<arch>.json` | the table, one point a line: the reviewable source |
| `lut/<arch>.fb` | what `custom_kernels_<arch>` embeds (`_emit_lut_registry`) |
| `tools/kquant_mmq_autotune_sweep.cpp` | GPU sweep through `hip_kquant_mmq_packed_q8_1_configured` and `hip_kquant_mmq_moe_matmul_configured` |
| `scripts/update_lut.py` | `build` (best CSV -> JSON) and `compile` (JSON -> .fb) |

## Updating the table

The sweep links the `custom_kernels_<arch>` library under test and times every
width of each product that runs it, so it measures the kernels the product
runs. A width must reproduce the first width's products to be ranked. A routed
product routes each token to `selected` distinct experts at random; only the
matrix product is timed (the rows are sorted by expert once).

```bash
cd tools
make KERNELS_LIB=<build>/lib/Runtime/Kernels/libcustom_kernels_gfx1151.so
make run KERNELS_LIB=...                      # built-in grid -> build/*_best.csv
make run KERNELS_LIB=... SHAPES=shapes.csv    # format,routed,tokens,N,K,selected,experts
cd ../scripts
python update_lut.py build --best ../tools/build/kquant_mmq_best.csv --arch gfx1151
python update_lut.py compile --arch gfx1151 --flatc <build>/bin/flatc
```

`build` keeps the heuristic's width where the winner does not beat it by more
than `--margin` (2%). Every measured product ships as a point. To cover a new
model, add its formats and shapes to the sweep's grid (or a shapes file) and
rebuild the table; a new arch is a new `lut/<arch>.fb`.

## Keeping it current

Re-sweep after changing the tile kernels (`kquant_mmq_device.h`) or after a
compiler bump. Bump `kKernelAbi` (`kquant-mmq-v1`, and `KERNEL_ABI` in
`update_lut.py`) when a width's meaning changes, so a stale `.fb` is rejected
rather than misread.

## Runtime controls

| Control | Effect |
|---|---|
| `HIPDNN_KQUANT_MMQ_LUT_LOG=1` | logs the table load and each distinct product's resolution once (`exact`/`nearest` with the distance, or `heuristic`). Verification only - do not benchmark with it on. |
