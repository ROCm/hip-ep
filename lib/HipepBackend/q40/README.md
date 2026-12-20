<!--
Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
Licensed under the MIT License.
-->
# First-use GGML weight preparation inside HIP-EP

The existing GGML backend ABI 7 already describes Q4_0, Q8_0 and Q4_K weights
and dispatches `MUL_MAT` to HIP-EP. No llama.cpp changes or caller extension
are required.

On gfx1151, eligible dense Q4_0, Q8_0 and Q4_K products use the existing
MatMulNBits kernel:

```text
Unmodified GGML caller: supports / find / compile / run
  -> HIP-EP compiler keeps the F32 activation for this product
  -> first use: original weight -> private prepared copy (format below)
  -> F32 activation -> FP16 -> existing MatMulNBits -> FP16 -> F32 output
  -> later uses: same private copy, no weight conversion
```

| Source | Prepared copy | MatMulNBits | Per call | Bytes vs source |
|---|---|---|---|---|
| Q4_0 | U4 codes, FP16 d | bits 4, block 32, default zero point 8 | casts | 1.000 |
| Q8_0 | U8 = q + 128, FP16 d | bits 8, block 32, default zero point 128 | casts | 1.000 |
| Q4_K | U4 codes, FP16 S = RN(d x sc), 16-byte header records | bits 4, block 32, default zero point 8 | affine prologue/epilogue | 1.111 |

Q4_0's 32-weight blocks hold a signed FP16 scale followed by 16 bytes of
nonadjacent nibbles. The unchanged prepack kernel reorders the nibbles into
adjacent U4 pairs and copies each scale bit for bit. MatMulNBits uses group
size 32 and the default zero point 8. This conversion is lossless. Q8_0 is
lossless the same way: each signed code becomes q + 128 and d is copied.

Q4_K is w = (d x sc_g) x q - dmin x mn_g over eight 32-weight subgroups of a
256-weight superblock. Its offsets cannot in general become MatMulNBits zero
points (the zero point -O/S is undefined for S = 0 and need not be finite or
exact in FP16), so the codes and FP16 scales go to the ordinary bits=4 product
and each superblock's original 16-byte header is kept. The term
sum_g (O_g + 8 S_g) x sum(A over g), which depends on the activation, is added
on every call: the F32-to-FP16 cast becomes a prologue that also sums each
32-value activation group, and the FP16-to-F32 cast an epilogue that adds the
term (no extra launch). The only weight rounding is the FP16 scale
RN(d x sc); a column whose scale is not finite in FP16 is recomputed exactly
by the epilogue. The compute adapters use FP16 activations and outputs; their
numerical difference from the previous Q8_1/native route must be checked with
native and model tests.

Q5_1, Q5_K, Q6_K, IQ4_NL and every other format keep their native kquant
routes. Expert products (`MUL_MAT_ID`) and products of a packed weight with
several matrices are not prepared: they quantize their activations to Q8_1 at
compile time and need a routed consumer that does not exist yet.

## Ownership and reuse

- One backend owns the prepared-weight cache, shared by its compiled states.
  The key is the source format, the original pointer, N and K. M is not a
  key: prefill and decode reuse the same conversion.
- The original GGML buffer is neither overwritten nor freed. Other raw-format
  readers remain valid. The prepared copy is a separate allocation (sizes in
  the table above).
- A Q8_0 or Q4_K weight the cache cannot take (shape, source alignment,
  allocation failure) is declined once and stays on the native route without
  further conversion attempts (`cache=declined` in the log). Q4_0 keeps its
  original failure policy.
- Model weights must remain immutable and alive until backend shutdown. Close
  the backend before replacing/releasing its model weights. This ABI has no
  weight-upload invalidation notification.
- FP16 activation/output workspaces (and the Q4_K group sums) grow when
  needed and are reused. Repeated calls fitting those workspaces do not
  allocate adapter-owned buffers.
- Stream events order shared prepared weights and workspaces. Cross-stream
  adapted products are ordered on the device. Host waits are limited to
  workspace growth, failures and shutdown.
- Shutdown drains outstanding adapted work before releasing private buffers.
  Failed preparation stops this cache instead of reusing partial data.

The feature is built into the existing `hipep_backend` library when the
`custom_kernels_gfx11-generic` target is available. Set
`HIPDNN_EP_GGML_Q40_SEPARATED=OFF` at configure time to retain the previous
route. Other devices and weight formats keep their existing paths. Expert
indexed products are outside these dense adapters.

## Validation

CPU state tests compile the actual cache implementation against mocked HIP
and compute functions. They check conversion count, changing M, multiple
weights and formats, cross-stream ordering, concurrent calls, declines,
cleanup and failure paths. `test-prepared-format-reference` runs the Q8_0 /
Q4_K block code of the kernels on the host under an emulation of their
indexing and compares it with the GGML equations, including the Q4_K affine
projection; set `HIPEP_GGML_REFERENCE_DIR` to a llama.cpp checkout to link its
`ggml-quants.c` dequantizers as the reference. None of these establish device
numerical correctness.

```sh
cmake -S lib/HipepBackend/q40/tests -B build-q40-host \
  -DHIPEP_Q40_HOST_TESTS_ONLY=ON
cmake --build build-q40-host
ctest --test-dir build-q40-host --output-on-failure
```

The native `test-hipep-q40` target uses only the existing public ABI 7. It
describes GGML Q4_0 products, runs changing M and activations, compares a CPU
reference, and checks that original weights stay unchanged. Configure the
same tests directory against the installed HIP-EP package and HIP, without
`HIPEP_Q40_HOST_TESTS_ONLY`. Run it only under the normal GPU execution scope:

```sh
python lib/HipepBackend/q40/tests/native_route_check.py \
  build-q40-native/test-hipep-q40 build-q40-cache
```

The wrapper requires two preparation logs and two first-reuse logs from this
test, so a successful numerical test against an old SDK is not accepted.
`test-hipep-prepared-formats` does the same for Q8_0 and Q4_K with a Q5_1
control; run it through `prepared_route_check.py`, which requires one
`hipep_ggml_prepared ... cache=prepared` and one `cache=reuse` line per
prepared format and none for Q5_1.
Enable `HIPEP_BACKEND_LOG=1`: expect one `cache=prepared` per original weight
and `cache=reuse` on its next invocation. Inspect the emitted artifacts and
route log as well as output correctness; an old SDK can produce correct
answers through its original route.

For model qualification, select a GGUF whose dense tensors are Q4_0, Q8_0 or
Q4_K in the existing GGML CI, and read the route log: expert tensors and
other formats stay native. No Jenkins changes are needed.
