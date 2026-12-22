<!--
Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
Licensed under the MIT License.
-->
# First-use Q4_0 preparation inside HIP-EP

The existing GGML backend ABI 7 already describes Q4_0 weights and dispatches
`MUL_MAT` to HIP-EP. No llama.cpp changes or caller extension are required.

On gfx1151, eligible dense Q4_0 products use the existing MatMulNBits kernel:

```text
Unmodified GGML caller: supports / find / compile / run
  -> HIP-EP compiler keeps the F32 activation for this product
  -> first use: original Q4_0 -> private contiguous B + FP16 scales
  -> F32 activation -> FP16 -> existing MatMulNBits -> FP16 -> F32 output
  -> later uses: same private B/scales, no weight conversion
```

Q4_0's 32-weight blocks hold a signed FP16 scale followed by 16 bytes of
nonadjacent nibbles. The unchanged prepack kernel reorders the nibbles into
adjacent U4 pairs and copies each scale bit for bit. MatMulNBits uses group
size 32 and the default zero point 8. This conversion is lossless. The
compute adapter uses FP16 activations and output; its numerical difference
from the previous Q8_1/native route must be checked with native and model tests.

## Ownership and reuse

- One backend owns the prepared-weight cache, shared by its compiled states.
  The key is the original pointer, N and K. M is not a key: prefill and decode
  reuse the same conversion.
- The original GGML buffer is neither overwritten nor freed. Other raw-format
  readers remain valid. Prepared B/scales occupy a separate allocation of the
  same total size as the original Q4_0 tensor.
- Model weights must remain immutable and alive until backend shutdown. Close
  the backend before replacing/releasing its model weights. This ABI has no
  weight-upload invalidation notification.
- FP16 activation/output workspaces grow when needed and are reused. Repeated
  calls fitting those workspaces do not allocate adapter-owned buffers.
- Stream events order shared prepared weights and workspaces. Cross-stream
  adapted products are ordered on the device. Host waits are limited to
  workspace growth, failures and shutdown.
- Shutdown drains outstanding adapted work before releasing private buffers.
  Failed preparation stops this cache instead of reusing partial data.

The feature is built into the existing `hipep_backend` library when the
`custom_kernels_gfx11-generic` target is available. Set
`HIPDNN_EP_GGML_Q40_SEPARATED=OFF` at configure time to retain the previous
route. Other devices and weight formats keep their existing paths. Expert
indexed products are outside this dense Q4_0 adapter.

## Validation

CPU state tests compile the actual cache implementation against mocked HIP
and compute functions. They check conversion count, changing M, multiple
weights, cross-stream ordering, concurrent calls, cleanup and failure paths.
They do not establish device numerical correctness.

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
Enable `HIPEP_BACKEND_LOG=1`: expect one `cache=prepared` per original weight
and `cache=reuse` on its next invocation. Inspect the emitted artifacts and
route log as well as output correctness; an old SDK can produce correct
answers through its original route.

For model qualification, select a GGUF containing actual Q4_0 tensors in the
existing GGML CI. A Q4_K model alone cannot exercise this decoder. No Jenkins
changes are needed.
