# MIGraphX kernel headers (vendored)

The header-only GPU kernel library that MIGraphX compiles at run time, limited to
the files that `winograd_conv.hpp` (the fp16 Winograd F(2x2, 3x3) WMMA kernel)
includes. hip-ep compiles the kernel ahead of time into its custom kernel
library (`lib/Runtime/Kernels/hip/winograd`), with the shape as kernel
arguments; see `docs/design/winograd-conv.md`.

- Source: https://github.com/ROCm/AMDMIGraphX, `src/targets/gpu/kernels/include`
- Commit: `013f7fe7c` ("Prevent FP16 GroupNorm overflow with float intermediates (#5474)")
- License: MIT, see `LICENSE` in this directory.

The files are byte-identical to upstream except for the local patches in
`include/migraphx/kernels/winograd_conv.hpp` (`patches/`, applied in order).

`patches/0011-winograd-u-slack-bytes.patch`: `MIGRAPHX_WINOGRAD_U_SLACK_BYTES`
widens the filter (U) descriptor past the end of the store. With an odd C the
last b128 filter load's word that holds the last weight (last row and column,
k = K - 1, c = C - 1) ends 2 bytes past the store, and the per-word range
check returned 0 for it: output channel K - 1 lost that weight. The caller
keeps that many zero bytes after the store.

`patches/0010-winograd-channel-pair-input.patch`: the NCHW stride-1 input
path builds channel-pair words after the row loads: per pair of the lane's
channels and row, four `v_perm_b32` make the (c, c + 1) word of each
column, with the W bounds folded into the byte selectors (0x0c gives a zero
byte; columns 1 and, with `FULL_TILES`, 2 are always inside W). The input
transform then runs on those words (`winograd_input_transform_f23_vec` with
`vec<half, 2>`), whose results are the B operand words (`v_pair`): no
repacking from column pairs to channel pairs. Each half sees the same
operands in the same order as the per-channel transform, so the result is
bit-identical (+0 for a masked column as before). The other input paths
pack their per-channel results into the same words.

`patches/0009-winograd-buffer-store-bounded.patch`: with
`MIGRAPHX_WINOGRAD_BUFFER_STORE`, the bounded writeback (the general kernel)
also stores through a buffer descriptor, with the same 32-bit per-lane
offset and uniform `soffset` (b32 for the packed pair, b16 for an edge
value); its bounds tests are unchanged.

`patches/0008-winograd-full-tiles-k8.patch`: `FULL_TILES` with KW = 1 also
admits K a multiple of 8, so the last K block may be its first half. On
gfx11 a lane holds rows `2 * ki + lane / 16` of the block, so the half is
`ki < 4` on every lane: the writeback stores rows 0-3 unconditionally and
rows 4-7 under one work-group-uniform test (`winograd_full_tiles_k_in`;
gfx12 tests the row). The filter loads already bound K.

`patches/0007-winograd-buffer-store.patch`: `MIGRAPHX_WINOGRAD_BUFFER_STORE`
(default 0, the upstream stores). 1 makes the `FULL_TILES` packed NCHW
writeback store each output pair with `raw_buffer_store_b32`: a 32-bit
per-lane byte offset (the lane's tile, first K row) plus the K-row and H-row
step as the uniform `soffset`, instead of a 64-bit address per store. An
extra epilogue input with a `load_pair(voffset, soffset)` member (hip-ep's
residual, laid out like the output) reads its pair the same way. The output
must be smaller than 4 GiB; hip-ep's shape-class and residual checks
require it.

`patches/0006-winograd-lds-only-barrier.patch`: the kernel's work-group
barriers (`winograd_lds_barrier`) fence the LDS address space only (release
and acquire fences scoped to "local" around `s_barrier`) instead of
`__syncthreads()`, so they no longer invalidate the vector L0 cache
(`buffer_gl0_inv`, two per channel block) that the waves share for their
input and filter reads. The barriers order the LDS staging of the filter
and the split-c reduction only; the global buffers the kernel reads are
read-only and never its output.

`patches/0005-winograd-untied-permlanex16.patch`: the half-wave exchange
(`permlanex16_word_gfx1151`) passes an undefined old value (an empty
`asm volatile` output) with fi set, so `v_permlanex16_b32` no longer has its
destination tied to the source and needs no copy before it (63 fewer moves
per channel block). The result does not depend on the old value: every
source lane is read.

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
