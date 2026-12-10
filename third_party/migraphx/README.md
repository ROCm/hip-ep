# MIGraphX kernel headers (vendored)

The header-only GPU kernel library that MIGraphX compiles at run time, limited to
the files that `winograd_conv.hpp` (the fp16 Winograd F(2x2, 3x3) WMMA kernel)
includes. hip-ep compiles the kernel ahead of time into its custom kernel
library (`lib/Runtime/Kernels/hip/winograd`), with the shape as kernel
arguments; see `docs/design/winograd-conv.md`.

- Source: https://github.com/ROCm/AMDMIGraphX, `src/targets/gpu/kernels/include`
- Commit: `013f7fe7c` ("Prevent FP16 GroupNorm overflow with float intermediates (#5474)")
- License: MIT, see `LICENSE` in this directory.

The files are byte-identical to upstream except for four local patches in
`include/migraphx/kernels/winograd_conv.hpp`.

`patches/0004-winograd-grid-2d-row-masks.patch`:

- `MIGRAPHX_WINOGRAD_GRID_2D` (default 0, the upstream 1-D grid): 1 takes the
  K block from the x work-group id and the tile group from y (continued in z
  past the grid's y size, at most 65535: y + grid_y * z), so the kernel does
  not divide its work-group id by the K block count. Work groups past the
  last tile group (the z rounding) return at once. The caller launches the
  matching grid.
- The NCHW stride-1 input path loads each 4-half row as before and applies
  the W bounds with two 32-bit AND masks (computed once per lane) instead of
  a select per half. Same values (+0 for a column outside W); with runtime
  shapes it saves about 150 instructions per channel block and the register
  spills of the fold-at-end configurations.

`patches/0003-winograd-shape-class.patch`: two template parameters of
`winograd_conv_f23_wmma`, both false by default (the upstream kernel):
`FULL_TILES` (packed NCHW output, even H and W, K a multiple of 16 * KW)
drops the output-tile and K-block bounds tests of the NCHW writeback, and
`C16` (C a multiple of 16) drops the channel test of the input load. The
caller checks the shape. With runtime shapes those tests cost a ladder of
divergent branches in the writeback and register spills in the channel loop.

`patches/0002-winograd-gfx11-macro.patch`: the gfx11 WMMA operand path is
keyed on `MIGRAPHX_WINOGRAD_GFX11` instead of `__gfx1151__`. It defaults to 1
when `__gfx1151__` is defined (the upstream behaviour); hip-ep's kernel library
defines it for the device pass of every gfx11 slice, including gfx11-generic,
whose code runs on every gfx11 GPU.

`patches/0001-winograd-x-guard-bytes.patch`:

- `MIGRAPHX_WINOGRAD_X_GUARD_BYTES` (default 0, which keeps the upstream
  behaviour) is defined above the doc comment of `winograd_conv_f23_wmma`,
  with a `static_assert` that it is 0, or even and at least 4.
- `x_data` starts that many bytes before `x.data()` and `x_byte_count` adds
  twice that many, so the input buffer descriptor covers a guard on each side.
- `hw_off` adds the guard, so every in-bounds input offset moves with the base.

hip-ep's kernel library defines the guard as 16 bytes, so the vector
loads at the first and last tile rows, which reach up to 2 bytes before and 4
bytes after the input, stay inside the descriptor range instead of returning 0.
Any even guard of at least 4 bytes would do (load addresses do not change with
it); 16 is a round margin.
The memory around the input must be readable; see "Guard bytes" in
`docs/design/winograd-conv.md`.

To update the headers, copy the same file list from a newer MIGraphX commit,
update the commit above, reapply the patches in order (`git apply` from the
MIGraphX source root, or `patch -p1`), and rerun the Winograd LIT and numeric
tests.
