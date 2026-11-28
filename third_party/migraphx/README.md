# MIGraphX kernel headers (vendored)

The header-only GPU kernel library that MIGraphX compiles at run time, limited to
the files that `winograd_conv.hpp` (the fp16 Winograd F(2x2, 3x3) WMMA kernel)
includes. hip-ep embeds these files into the compiler and builds one Winograd
kernel per convolution shape with hiprtc while it compiles a model; see
`docs/design/winograd-conv.md`.

- Source: https://github.com/ROCm/AMDMIGraphX, `src/targets/gpu/kernels/include`
- Commit: `013f7fe7c` ("Prevent FP16 GroupNorm overflow with float intermediates (#5474)")
- License: MIT, see `LICENSE` in this directory.

The files are byte-identical to upstream except for one local patch,
`patches/0001-winograd-x-guard-bytes.patch`, in
`include/migraphx/kernels/winograd_conv.hpp`:

- `MIGRAPHX_WINOGRAD_X_GUARD_BYTES` (default 0, which keeps the upstream
  behaviour) is defined above the doc comment of `winograd_conv_f23_wmma`,
  with a `static_assert` that it is 0, or even and at least 4.
- `x_data` starts that many bytes before `x.data()` and `x_byte_count` adds
  twice that many, so the input buffer descriptor covers a guard on each side.
- `hw_off` adds the guard, so every in-bounds input offset moves with the base.

hip-ep's generated kernel source defines the guard as 16 bytes, so the vector
loads at the first and last tile rows, which reach up to 2 bytes before and 4
bytes after the input, stay inside the descriptor range instead of returning 0.
Any even guard of at least 4 bytes would do (load addresses do not change with
it); 16 is a round margin.
The memory around the input must be readable; see "Guard bytes" in
`docs/design/winograd-conv.md`.

To update the headers, copy the same file list from a newer MIGraphX commit,
update the commit above, reapply the patch (`git apply` from the MIGraphX
source root, or `patch -p1`), and rerun the Winograd LIT and numeric tests.
