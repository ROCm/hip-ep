# Experimental direct INT4 prefill

This XDNA2 program accepts the EP's original row-major packed Q4G128 weights.
It is opt-in because its measured prefill is slower than the current BFP path.
The default NPU path uses the shared HIP weight-packing workspace from commit
`0ac28ec9d`.

## Measured behavior

Qwen3.8-27B export revision `0c75d4c27f27fce78f150fde4aee4a19ef189b6b`,
Ryzen AI MAX+ PRO 395 / Radeon 8060S, NPU driver `32.0.20102.3930`.
The image plus prompt produces 18,397 input tokens. Chunk size and maximum
length are 33,024, with eight NPU slices. Each fresh process runs two fresh
generators over the entire prompt. All configurations generated token 760.
Model loading and input processing are outside TTFT.

| Configuration | First TTFT, seconds | Warm TTFT, seconds |
| --- | --- | --- |
| GPU only | 48.995 | 46.471 |
| Original GPU+NPU, rebuilt from `1dcf4450a` | 46.087 | 42.367 |
| Shared HIP scratch | 46.061 | 42.747 |
| Direct INT4, contiguous metadata upload | 119.351 | 111.042 |

These are local observations. They establish the direct kernel's performance
regression. Three original/shared pairs put warm TTFT around 42–43 seconds.
They do not establish a statistically significant speed difference between
those two configurations.

Shared scratch changes 1,024 retained HIP buffers of 5,898,240 bytes to one,
saving 6,033,899,520 bytes, or 5.6195 GiB. The 6,039,797,760-byte XRT BFP
weight cache remains in that configuration.

Direct INT4 uses 16 parity/slice slots with 41,943,040 bytes of Q4 weights
and 5,242,880 bytes of metadata, plus one 163,840-byte metadata upload buffer.
The 45.15625 MiB weight staging budget stays constant across all layers and
the second request. This saves another 5.5864 GiB of weight allocations
relative to shared scratch, or 11.2059 GiB relative to the original path.
Activation, output, instruction and down-projection allocations are additional.

| Windows counter, GiB | Original | Shared scratch | Direct INT4 |
| --- | --- | --- | --- |
| Dedicated GPU memory | 35.7860 | 30.1548 | 30.1377 |
| Shared GPU memory | 7.0321 | 7.0321 | 1.4512 |

Original/shared values are sampled over their full repeated run. Direct
sampling started during the run, so its numbers are observed maxima for that
interval. Windows counters overlap and must be interpreted separately.

A warmed 4096×5120×1024 slice takes approximately 18.7 ms with direct INT4
and 1.5 ms with prepacked BFP. Those numbers include launch/wait and exclude
host weight staging. Removing the persistent conversion cache saves memory,
but tile unpacking, BFP conversion and strided DMA recur during every prefill.
The final kernel explicitly sets convergent rounding before unpacking and
was rechecked with the numerical fixtures and PPL smoke. The full 16k timing
above predates that rounding-initialization change.
The initial scalar unpack prototype took approximately 491 ms per slice.
A narrow two-byte metadata-copy implementation was also abandoned during a
slow first request. The current host copies metadata contiguously and
interleaves FP16 scale/zero pairs on the CPU.

## Standalone tile-ordered INT4

The tile-ordered experiment arranges four adjacent 8×8 BFP blocks into the
nibbles of 64 consecutive 16-bit lanes. Each tile carries its 128 FP16 scales
and zeros. The HIP probe preserves those bits and generates the default zero
of 8 for symmetric data. The AIE program fetches contiguous tile pairs,
applies the metadata and emits BFP blocks directly in matrix order.

| `4096 × 5120 × 1024` on Strix Halo | Warm launch and wait | Four warm launches |
| --- | ---: | ---: |
| Prepacked BFP | 1.50 ms | 6.0 ms |
| Row-major INT4 | 18.53 ms | 74.1 ms |
| Tile-ordered INT4 | 7.58 ms | 30.3 ms |
| Tile-ordered DMA control | 2.44 ms | 9.8 ms |

The model-slice timing uses the median of four launches after the first.
HIP reorder and copy took about 0.20 ms, and XRT weight sync took 0.025 ms.
Staging plus four warm launches was about 30.5 ms. Each staged slice takes
2.8125 MiB, including FP16 metadata. The isolated DMA control uses the same
transfers and matrix instructions while reusing the first unpacked tile. Its
outputs differ by design. The 5.1 ms delta estimates the cost of repeated
conversion in this graph. The compact kernel takes about 243 ms of serialized
NPU launch time per eight-slice gate/up projection with four full row blocks.
That misses the GPU overlap window at the matched 16k split, so this variant
is a standalone experiment.

The exact, asymmetric and symmetric fixtures matched all 4,718,592 output
bytes from BFP. The one-hot exact fixture also selects K indices 127 and 128.
Relative error on the real model slice was 0.01596545 versus 0.01914095 for BFP.

Build with `build.sh <output> --tile-ordered` using the same toolchain and
packaging steps below. Use `--tile-ordered-dma-control` for the timing control.
Build the Windows verifier with `build.ps1 -RocmDirectory <rocm>` and pass the
resulting `tile-ordered.exe` and tile-ordered artifact directory to `verify.py`.
Add `--raw-exe <direct.exe> --runtime-raw <runtime_q4>` for the row-major
control. The tile-ordered binary and DMA control are local benchmark artifacts.

## Accuracy smoke

The existing Wikitext2 runner was exercised at window length 8192 using the
cached non-raw dataset, nsamples=0.002 and stride 256. It scored three next-token
targets from three independent prefills because this export prunes logits to
the last position. GPU-only PPL was 22.53043747, shared-scratch PPL 22.08193207,
and direct INT4 PPL 22.41284370. Both candidates are within the requested
+0.5% bound on this smoke. This sample is too small to certify model accuracy.
The original raw-dataset attempt failed because only the non-raw configuration
was cached. All reported comparisons use the same cached token stream.

## Input and lifetime contract

The program supports one shape, M=4096, K=5120 and N=1024, with group size 128.
Byte `[n * 2560 + k/2]` supplies the low nibble for even k and high nibble for
odd k. Scale and zero point are IEEE FP16. A missing zero point becomes 8.
The GPU weight allocation receives no conversion or reordering.

A and C retain the existing BFP stream formats. Four shim streams gather Q4
rows in pairs of 128 output columns. Four metadata streams occupy the other
shim channels. Memory tiles join weights and metadata before broadcast to
compute tiles, whose two input channels carry A and the combined B payload.
Each core unpacks only its 128 columns and reuses them for four activation
subtiles.

Shim DMA strides must be multiples of four bytes. Host staging therefore
interleaves each FP16 scale/zero pair into one 32-bit item and duplicates the
metadata tensor for the two 64-element K tiles in each 128-element group.
Metadata staging preserves the original FP16 values. It causes the staging
budget to differ from the plan's initial 42.5 MiB estimate.

The runtime stages each slice once per projection call and reuses it for all
4096-row blocks. Its existing worker completion gate protects parity reuse.
The original down-projection program and direct program use persistent XRT
contexts. They execute successfully in the same process. The end-to-end
regression includes any scheduling/context-switch overhead between them.

An isolated fault-injection build threw after one direct NPU launch and
latched off further NPU work. Both complete 18,397-token requests recovered
through the full-GPU fallback and generated token 760. The worker drained the
submitted run with output decodes suppressed. The fault hook exists only in
the retained local test copy, outside the production source.

The final runtime also completed two 1,882-token image prompts through the
short-prompt fallback. The log contains no completed NPU split for that case.
The existing diagnostic banner remains an uncommitted user edit.

## Build and reproduce

The Linux toolchain was installed in an isolated virtual environment with
`mlir-aie==1.3.4` and `llvm-aie==22.0.0.2026120901+13962795`. Installation uses
the corresponding Xilinx GitHub release wheel indexes. The latest MLIR-AIE
wheel had removed the TensorTiler2D API used by this graph.

```sh
python3 -m venv /tmp/npu-prefill-aie
/tmp/npu-prefill-aie/bin/python -m pip install mlir_aie==1.3.4 \
  -f https://github.com/Xilinx/mlir-aie/releases/expanded_assets/v1.3.4
/tmp/npu-prefill-aie/bin/python -m pip install llvm-aie==22.0.0.2026120901+13962795 \
  -f https://github.com/Xilinx/llvm-aie/releases/expanded_assets/nightly
AIE_PYTHON=/tmp/npu-prefill-aie/bin/python bash third_party/runtime_q4/build.sh /tmp/q4-build
```

AIECC generates `direct.txt` and `direct.mlir.prj`. When xclbinutil is absent
on the builder, copy that directory and instruction file to a host with XRT
and package them using the following command.

```powershell
python third_party/runtime_q4/package.py C:/path/to/q4-build --xclbinutil C:/path/to/xclbinutil.exe
```

The committed xclbin and instruction stream were built through this toolchain
and exercised on the local NPU. The existing BFP program was first rebuilt
and passed its numerical check with relative Frobenius error 0.01948.

```powershell
./tools/npu_direct_int4/build.ps1
python tools/npu_direct_int4/verify.py tools/npu_direct_int4/build/direct.exe tools/npu_direct_int4/build/reference.exe --runtime-q4 third_party/runtime_q4 --runtime-k third_party/runtime_k
```

The verifier compares every output byte with the current BFP program for
exact, asymmetric and symmetric fixtures. Scales vary across group boundaries,
nibbles alternate, and neighboring weight rows differ. All three fixtures
passed with 4,718,592 output bytes identical. The exact fixture also has zero
error against FP32. The other synthetic fixtures have the same FP32 error in both paths.
Passing `--model C:/path/to/Qwen3.8-27B` also extracts columns 1024–2047 from
layer zero's real gate projection and checks relative error. That check passed
with direct error approximately 0.01597 and prepacked BFP error 0.01914095.

To select the experimental path in a fresh model process, set the following.

```powershell
$env:HIPDNN_EP_NPU_DIRECT_INT4 = '1'
$env:HIPDNN_EP_NPU_MEMORY = '1'
# Optional when runtime_q4 is beside runtime_k.
$env:HIPDNN_EP_NPU_DIRECT_DIR = 'C:/path/to/runtime_q4'
```

A successful output handoff emits `npu: direct INT4 first split completed`.
The same run should also emit a legacy completion for down projection.
The Windows package workflow stages both runtime directories.

Raw local logs, model/image hashes, benchmark scripts and Windows counter
samples are retained in `C:/Users/yueqingz/workspace/prefill-2x/npu/ws3`.
Direct INT4 remains opt-in because it fails the speed criterion. The requested
CI sequence is to update PR #1861, wait for build_real, then replay Jenkins
4570 with TEST_MODELS empty. This exercises the default shared-scratch path
across all models. The PR records the current CI status.
