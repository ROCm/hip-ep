# Rounded FP16 RMS norm, width 64
The public launcher is `hip_rounded_rms_norm(stream, x, gain, y, rows, epsilon)`.
The input and output are contiguous FP16 `[rows,64]`; `gain` is FP16 `[64]`.
One 256-thread block handles eight rows. The FP32 square/mean/sqrt/divide
is rounded to FP16 **before** the FP16 gain multiplication.

`make test HIP_SDK=<sdk> COVERAGE=1` checks both aligned buffers and a
one-half offset, with one row, a partial block, and many rows. Tiers 2 and 3
add exact-block and longer shapes. Every output bit (including signed zero)
and both output guards are compared with an independent host reference.
The inputs include zero, large, subnormal and rounding-sensitive values.
The same cases check the scaled launcher's separate FP16 multiplication by a
device singleton, with a witness against precombining gain and post-scale.
Only the original, unscaled launcher is timed.
Every suite tier also checks `hip_joint_rounded_rms`: two independent FP16
gains and a device scalar, BSHD and BHSD inputs, unequal sequences crossing a
block boundary, contiguous BHSD output, guards and invalid launch arguments.

`make test_custom HIP_SDK=<sdk> ROWS=257 OFFSET=1` checks and times one case.
`ROWS` defaults to 257 and must be positive; `OFFSET` is 0 (default) or 1
half element. `build` only builds the executable; `clean` removes its output.
`OFFLOAD` defaults to `--offload-arch=gfx11-generic`; it can also target
`gfx1170` or `gfx1171`. `MODE=lookup|autotune` only labels the results: the
kernel has no lookup table. `TIMING=screen|standard|confirm` selects the shared
timer policy. Fewer than 256 rows are timed warm; larger cases rotate inputs
unless `HIPDNN_KERNEL_UT_WARM=1`.
