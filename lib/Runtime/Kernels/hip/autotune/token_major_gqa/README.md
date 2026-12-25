# hip_token_major_gqa autotune

Which kernel runs a `hip_token_major_gqa` call (GGML's flash attention): the
matrix-core kernel (`token_major_gqa_wmma.hip`) or llama.cpp's tile kernel
(`token_major_gqa_tile.hip`). It follows the design
of [the GQA autotune](../gqa/README.md): a measured table per arch embedded in
`custom_kernels_<arch>`, a nearest-neighbour resolver with a validator, and a
compiled-in heuristic as the last resort.

## How a config is resolved

`token_major_gqa_plan.hip` builds a `TokenMajorGqaRequest` for every call and
asks `hip_token_major_gqa_autotune_resolve()` (`token_major_gqa_autotune.cpp`):

1. **Head width - exact match.** Each head width is its own instantiation of
   both kernels.
2. **Geometry.** The points of the exact `(num_heads, kv_num_heads)` pair when
   the table measured it, else every point of the head width; the head terms of
   the distance then pick the closest measured pair.
3. **Lengths - nearest measured point** in weighted log2 space over
   `num_heads`, `kv_num_heads`, `batch`, `seq_q` (the step's query tokens) and
   `seq_kv` (the cache rows it attends over):

   ```
   d = sqrt( sum (w_dim * log2(query_dim / point_dim))^2 )
   ```

   Distance 0 is an **Exact** hit, otherwise **Nearest**.

A point whose config the call cannot run - the matrix-core kernel does not take
the call (`wmma_available`: device, head width, mask, sizes) - is skipped for
the next-nearest. No usable point, or no table for the device, leaves the
call to the **Heuristic**: the matrix-core kernel for steps of 16 tokens or
more, and for shorter steps whose query rows of a key head (tokens times the
query heads sharing it) are 32 or more - latent attention's decode step, its
keys then split over blocks - the tile kernel otherwise. `TuneSource`
reports which answered. A call resolved to the tile kernel runs on the
streaming decode kernel (`token_major_gqa_decode.hip`) when that takes it.

Unlike GQA's table there are no per-head-width fallback rows: the query length
decides the kernel, so one config per head width would be wrong either for
decode or for prompts. The whole head width's points serve instead.

## The table layout

FlatBuffers (`token_major_gqa_autotune.fbs`), one arch per file:

- **`configs[]`** - each distinct config once: its `kernel` (`Tile`/`Wmma`).
  Each kernel has one instantiation per head width, so the kernel is the
  whole config.
- **`points[]`** - one measured winner per shape: `head_dim`, a 1-byte `config`
  index, and the literal dims `num_heads / kv_num_heads / batch / seq_q /
  seq_kv`.
- **weights** of the distance, in the table so the builder and the resolver
  cannot drift apart.

The loader rejects a table whose `schema_version`, `kernel_abi` or `gpu_arch`
does not match, and counts points it drops (a dangling config index, a zero
dim); `TokenMajorGqaAutotuneUnitTest` asserts that count is zero.

## Files

| File | Role |
|---|---|
| `token_major_gqa_autotune.fbs` | table schema (flatc via `schemas/CMakeLists.txt`) |
| `token_major_gqa_autotune.h` | request/config/result structs and the C-ABI |
| `token_major_gqa_autotune.cpp` | loader, resolver, validator, heuristic |
| `lut/<arch>.json` | the table, one entry a line: the reviewable source |
| `lut/<arch>.fb` | what `custom_kernels_<arch>` embeds (`_emit_lut_registry`) |
| `tools/token_major_gqa_autotune_sweep.cpp` | GPU sweep through `hip_token_major_gqa_configured` |
| `scripts/update_lut.py` | `build` (best CSV -> JSON) and `compile` (JSON -> .fb) |

## Updating the table

The sweep links the `custom_kernels_<arch>` library under test and times both
kernels on each shape through `hip_token_major_gqa_configured`, so it measures
the kernels the product runs, built the way the product builds them. A config
must reproduce the tile kernel's output to be ranked. Each shape is a step of
`seq_q` tokens at the end of a `seq_kv`-row cache under a causal mask, as
llama.cpp runs it.

```bash
cd tools
make KERNELS_LIB=<build>/lib/Runtime/Kernels/libcustom_kernels_gfx1151.so
make run KERNELS_LIB=...                      # built-in grid -> build/*_best.csv
make run KERNELS_LIB=... SHAPES=shapes.csv    # batch,num_heads,kv_num_heads,head_dim,seq_q,seq_kv
cd ../scripts
python update_lut.py build --best ../tools/build/token_major_gqa_best.csv --arch gfx1151
python update_lut.py compile --arch gfx1151 --flatc <build>/bin/flatc
```

`build` keeps the heuristic's config where the winner does not beat it by more
than `--margin` (2%), so noise between near-tied configs does not reach the
table. Every measured shape ships as a point (the table is a few kilobytes; no
pruning). To cover a new model, add its `(head_dim, num_heads, kv_num_heads)`
to the sweep's grid (or a shapes file) and rebuild the table; a new arch is a
new `lut/<arch>.fb`.

## Keeping it current

The table is a claim about the kernels and the compiler that built them.
Re-sweep after changing either kernel's tiles or loops, or after a compiler
bump. Bump `kKernelAbi` (`token-major-gqa-v2`, and `KERNEL_ABI` in
`update_lut.py`) when a config's meaning changes, so a stale `.fb` is rejected
rather than misread.

## Runtime controls

| Control | Effect |
|---|---|
| `HIPDNN_TOKEN_MAJOR_GQA_LUT_LOG=1` | logs the table load and each distinct shape's resolution once (`exact`/`nearest` with the distance, or `heuristic`). Verification only - do not benchmark with it on. |
