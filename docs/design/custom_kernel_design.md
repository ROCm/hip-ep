<!--
Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
Licensed under the MIT License.
-->
# Custom HIP Kernel Infrastructure

## Architecture

The existing ops (Conv, Gemm, etc.) call ROCm library APIs (hipBLASLt) which ship as `.lib` + `.dll`. GQA, RoPE, and the other ops without ROCm-library coverage are built as **per-arch shared libraries** (`custom_kernels_<arch>.{dll,so}`) that ship next to the EP binary. `LlvmIrJit` `dlopen`s the matching variant at JIT init based on the device's `gcnArchName`, so the per-model bitcode never carries kernel code.

```mermaid
flowchart TD
    subgraph buildTime ["Build Time (once, per arch)"]
        HIP["lib/Runtime/Kernels/hip/*.hip"]
        HIPCC["hipcc --offload-arch=gfxNNNN"]
        KSO["custom_kernels_gfxNNNN.{dll,so}"]
        HIP -->|"hipcc -c"| HIPCC --> KSO

        RT["lib/Runtime/real/gqa.cpp\nlib/Runtime/real/rotary_embedding.cpp"]
        HDR["lib/Runtime/Kernels/include/\nhip_custom_kernels.h (pure C)"]
        BC["runtime.bc"]
        RT -->|"clang -emit-llvm\n(includes pure C header)"| BC
        HDR -.->|"#include"| RT
    end

    subgraph modelCompile ["Model Compile Time (per model)"]
        MIR["Model MLIR IR"]
        BCOUT["model.bc (OS-portable)"]
        MIR -->|"LLVM opt + strip-triple"| BCOUT
    end

    subgraph runtime ["Session Creation (per session, in EP DLL)"]
        BCIN["model.bc bytes"]
        EMBED["runtime.bc embedded in EP DLL"]
        JIT["LlvmIrJit::create\n(LLJIT JITDylib)"]
        BCIN --> JIT
        EMBED --> JIT
        KSO -->|"dlopen + DynamicLibrarySearchGenerator"| JIT
        ROCM["amdhip64.dll\nhipblaslt.dll"] -->|"DynamicLibrarySearchGenerator::Load"| JIT
    end
```

Key insight: The `.hip` files contain `__global__` kernels compiled by hipcc into fat binaries (host + device code). They live in `custom_kernels_<arch>.{dll,so}` co-located with the EP binary, NOT inside the per-model artifact. `LlvmIrJit` resolves `hip_*` launcher symbols against this shared library at JIT init via `DynamicLibrarySearchGenerator::Load`, anchored on `GetModuleFileName` / `dladdr` of the EP DLL.

## Directory Structure

```
hip-ep/
├── lib/Runtime/
│   ├── Kernels/                          # GPU-arch-dependent kernels (this doc)
│   │   ├── CMakeLists.txt                # Builds .hip files into per-arch shared libs + install rules
│   │   ├── cmake/
│   │   │   └── hip_utils.cmake           # hipcc compilation infrastructure
│   │   ├── include/
│   │   │   ├── hip_custom_kernels.h      # Pure C header (no HIP types)
│   │   │   └── debug_log.h
│   │   └── hip/
│   │       ├── rope_kernel.hip           # RoPE __global__ kernel + host launcher
│   │       ├── gqa_kernel.hip            # GQA __global__ kernel + host launcher
│   │       └── ...                       # Additional op kernels
│   ├── real/
│   │   ├── rotary_embedding.cpp          # wrap_rotary_embedding -> calls C launchers
│   │   └── gqa.cpp                       # wrap_group_query_attention -> calls C launchers
│   └── CMakeLists.txt                    # Compiles runtime .cpp to bitcode; -I Kernels/include
└── backend-mlir-compiler/custom-op-mlir/
    ├── src/LlvmIrJit.cpp                 # dlopens custom_kernels_<arch>.{dll,so} at JIT init
    └── CMakeLists.txt                    # add_dependencies on per-arch custom_kernels_<arch>
```

## File Details

### 1. `lib/Runtime/Kernels/cmake/hip_utils.cmake`

Adapted from hip-ep. Provides `hip_add_library()` function that:

- On Windows: Uses `hipcc -c` to compile each `.hip` file to `.obj`, bundles into static lib
- On Linux: Uses CMake HIP language support
- Handles architecture flags (`--offload-arch=gfxNNNN`), MSVC ABI compatibility (`-fms-extensions`, `-fms-compatibility`), CRT flags (`/MT` static CRT), and Debug/Release configs
- Finds HIP via `HIP_PATH`, `ROCM_PATH`, or `THEROCK_DIST` environment/CMake variables

### 2. `lib/Runtime/Kernels/include/hip_custom_kernels.h`

Pure C header with `extern "C"` declarations -- no HIP types, only `void*`, `int64_t`, `float`, etc. This is what the runtime `.cpp` files include (compiled by Clang to bitcode). Example interface:

```c
#ifdef __cplusplus
extern "C" {
#endif

int hip_rope_forward(
    void* stream,           // hipStream_t cast to void*
    const void* input,      // GPU pointer
    const void* position_ids,
    const void* cos_cache,
    const void* sin_cache,
    void* output,
    int64_t batch_size, int64_t seq_len,
    int64_t num_heads, int64_t head_dim,
    int64_t rotary_dim,
    int64_t interleaved,
    int64_t element_size_bytes);

int hip_gqa_forward(
    void* stream,
    const void* query, const void* key, const void* value,
    const void* past_key, const void* past_value,
    const void* seqlens_k, const void* total_seq_len,
    void* output, void* present_key, void* present_value,
    int64_t batch_size, int64_t seq_len_q, int64_t seq_len_kv,
    int64_t num_heads, int64_t kv_num_heads, int64_t head_dim,
    float scale, float softcap,
    int64_t do_rotary, int64_t rotary_interleaved,
    const void* cos_cache, const void* sin_cache,
    int64_t element_size_bytes);

#ifdef __cplusplus
}
#endif
```

### 3. `lib/Runtime/Kernels/hip/rope_kernel.hip`

Implements the RoPE HIP kernel:

- `__global__ void rope_forward_kernel(...)` -- per-element rotary embedding: for each (batch, head, pos, dim_pair), applies cos/sin rotation
- `extern "C" int hip_rope_forward(...)` -- host launcher that calculates grid/block dims and calls `hipLaunchKernelGGL`

### 4. `lib/Runtime/Kernels/hip/gqa_kernel.hip`

Implements GQA as a multi-step operation:

- **KV cache update**: Concatenate current K/V with past K/V into present K/V
- **Optional RoPE**: If `do_rotary`, apply RoPE to Q and K (reuse rope logic)
- **Attention** (single-token decode): two co-resident kernel families dispatched by `lib/Runtime/real/gqa.cpp`:
  - `gqa_fused_decode` — short-context kernel (one block per query head); preferred at small `skv` where the split-K reduction overhead would dominate. Uses LDS-tiled K/V prefetch: each outer iteration cooperatively stages `TILE=8` rows of K and V into shared memory, then the inner loop crunches 8 softmax steps from LDS. This drives memory-level parallelism via TILE (16 outstanding loads per thread per tile) rather than wave count, since the decode grid (B=1, H=32 → ~32 blocks / ~128 waves on RDNA3 wave32) is too small to hide ~400-cycle global-load latency by wave switching. LDS use per block: `2 * TILE * D * sizeof(_Float16)` = 8 KB at D=128. No `__syncthreads` is needed between prefetch and inner loop because each thread writes only its own column (`K_tile[i*D + tid]`) and reads only its own column. TILE=8 chosen by sweep: TILE=4 loses to outer-loop overhead at small skv; TILE=16 saturates the per-thread outstanding-load budget.
  - `gqa_flash_decode<D, K_SPLITS>` + `gqa_flash_decode_reduce_kernel<D, K_SPLITS>` — GQA-aware split-K Flash Attention 2 for long contexts. One block per (batch, kv-head, K_SPLIT); each block stages K/V tiles into LDS once and reuses them across all HPG=4 query heads (eliminating the 4× KV bandwidth waste of per-query-head loops). Online softmax in log2e space writes `{m, l, O[D]}` partials to a workspace; the reduction kernel merges them across splits. Templated for `D ∈ {64, 128}`, `K_SPLITS=8`.
  - `hip_gqa_flash_decode_fused_copy` — the same split-K decode for a layer whose past and present caches are separate buffers (no shared KV buffer, the ORT GenAI default): each split block reads its K/V tiles from `past` (rows below `past_len`) or from the new token, attends, and writes the rows it read into `present`. The separate `kv_cache_concat` pass (one full read and write of both caches per layer per token) goes away. Covers B=1, HPG ∈ {4, 5, 6, 8} at D=128 with fp16 caches and no sliding window, with the lookup (not online) autotune policy; anything else keeps concat + flash decode. It always runs the scalar kernel and does not consult the decode LUT: one read and one write of the cache beat concat + decode's two reads and a write whatever impl the LUT would pick for the decode alone. The copy makes the kernel bound by that traffic, which it reaches at far fewer splits than the decode-only kernel, so it sizes its own split count: it targets about 4 blocks (`B·G·splits`) per reported multiprocessor, with at least 16 keys per split (`flashDecodeFusedCopySplits`). Its tile barriers wait on LDS only (`HIPDNN_LDS_BARRIER`), since no global data is exchanged within a block. `HIPDNN_GQA_DECODE_SPLITS` overrides the count, as on the other decode paths.
  - `hip_gqa_flash_decode_f32` / `hip_gqa_flash_prefill_f32` — causal GQA with fp32 Q/K/V and an fp32 cache, without WMMA or hipBLASLt and without narrowing to fp16. Decode is the scalar split-K kernel above for D ∈ {64, 96, 128, 256} and HPG ∈ {1, 2, 3, 4, 5, 6, 8, 16}. Prefill takes the same D and any HPG. Each of its lanes holds one query position, so a wave loads a K or V element once, into SGPRs, for 32 queries. The head dim is split over waves of up to 64 dims, and the keys over 4 or 8 groups of waves that merge their softmax states in LDS. Both support the sliding window, smooth softmax and `head_sink`, and neither uses the autotune tables. Attention masks, per-key bias, `no_causal`, rank-4 K/V, other geometries and wave64 devices use the decomposed hipBLASLt pipeline. `HIPDNN_EP_GQA_FP32_DECOMPOSED=1` sends all fp32 GQA there for comparison; that pipeline reads an fp32 `head_sink` as fp16 and gives wrong results with one.
- **Prefill**: `gqa_fused_prefill` (multi-token) computes Q·K^T, softmax, and `attn·V` against the assembled KV cache.
- Can start with a straightforward implementation and optimize later (or swap in CK).

### 5. `lib/Runtime/Kernels/CMakeLists.txt`

Build one SHARED library per arch in `HIP_ARCHITECTURES`, each carrying a single fatbin slice for that arch. Install side-by-side with the EP binary so `LlvmIrJit` finds it via `GetModuleFileName` / `dladdr` anchoring. No static archive is produced.

```cmake
cmake_minimum_required(VERSION 3.18)

include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/hip_utils.cmake)

# Require HIP_ARCHITECTURES (no silent default that may not match hardware)
if(NOT HIP_ARCHITECTURES)
    message(FATAL_ERROR "HIP_ARCHITECTURES is not set.")
endif()

set(_kernel_sources
    hip/rope_kernel.hip
    hip/gqa_kernel.hip
    # ... ~30 more .hip TUs
)

# One SHARED target per arch; OFFLOAD_ARCHS narrows the global list to a
# single element so each DLL/SO carries one fatbin slice instead of N.
foreach(_arch IN LISTS HIP_ARCHITECTURES)
    set(_target custom_kernels_${_arch})
    hip_add_library(${_target} SHARED ${_kernel_sources}
        INCLUDE_DIRECTORIES ${CMAKE_CURRENT_SOURCE_DIR}/include
        OFFLOAD_ARCHS       ${_arch}
    )
    install(TARGETS ${_target}
        RUNTIME DESTINATION bin   # Windows .dll co-located with EP .dll
        LIBRARY DESTINATION lib   # Linux .so co-located with EP .so
        ARCHIVE DESTINATION lib   # Windows import lib (unused by EP, harmless)
    )
endforeach()

set(HIP_CUSTOM_KERNELS_INCLUDE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/include" PARENT_SCOPE)
```

After `cmake --install`, the install prefix contains one DLL/SO per requested arch:

- Windows: `<prefix>/bin/custom_kernels_gfx1100.dll`, `<prefix>/bin/custom_kernels_gfx1151.dll`, ...
- Linux:   `<prefix>/lib/libcustom_kernels_gfx1100.so`, `<prefix>/lib/libcustom_kernels_gfx1151.so`, ...

The header is intentionally NOT installed: the EP-side build always uses the in-tree header at `lib/Runtime/Kernels/include/hip_custom_kernels.h` so the host-side declarations stay in lockstep with the kernel TUs.

The top-level `CMakeLists.txt` adds the subdir on real-runtime EP builds (the per-arch SHARED targets are needed by `backend-mlir-compiler/custom-op-mlir/CMakeLists.txt` to register `add_dependencies`):

```cmake
if(NOT BUILD_MOCK_RUNTIME AND NOT _CUSTOM_KERNELS_SUBDIR_ADDED)
    add_subdirectory(lib/Runtime/Kernels)
    set(_CUSTOM_KERNELS_SUBDIR_ADDED TRUE)
endif()
```

### 6. `lib/Runtime/real/rotary_embedding.cpp` and `gqa.cpp`

These are compiled to bitcode (via `clang -emit-llvm`) and merged into `runtime.bc`. They:

- Include `hip_custom_kernels.h` (pure C, Clang-compatible)
- Implement `wrap_rotary_embedding(...)` and `wrap_group_query_attention(...)` (declared in [hipdnn_ep_runtime.h](../../lib/Runtime/hipdnn_ep_runtime.h))
- Extract the HIP stream from `RuntimeState*` via `hipdnn_ep_state_get_stream()`
- Compute shape info from the parameters passed by the compiler lowering
- Call the `hip_rope_forward()` / `hip_gqa_forward()` C functions

### 7. `lib/Runtime/CMakeLists.txt` changes

Add the new bitcode modules to the real runtime build (around line 210):

```cmake
compile_to_bitcode(real/rotary_embedding.cpp runtime_rotary_embedding.bc)
compile_to_bitcode(real/gqa.cpp runtime_gqa.bc)
```

Add them to `RUNTIME_BC_MODULES` list. Also add `-I${CMAKE_SOURCE_DIR}/lib/Runtime/Kernels/include` to the `compile_to_bitcode` macro's include flags so Clang can find `hip_custom_kernels.h`.

### 8. Consumer-side resolution in `LlvmIrJit::create`

The compiler is no longer involved in linking against the kernel library — the per-model bitcode keeps external `hip_*` declarations and resolution happens at JIT init inside the EP DLL:

```cpp
// lib/Runtime/Kernels installs custom_kernels_<arch>.{dll,so} next
// to the EP binary. LlvmIrJit picks the matching variant via gcnArchName.
const std::string kernel_arch = detectCustomKernelArch();   // hipGetDeviceProperties
const std::string basename =
#ifdef _WIN32
    "custom_kernels_" + kernel_arch + ".dll";
#else
    "libcustom_kernels_" + kernel_arch + ".so";
#endif
std::string kernel_lib = thisModuleDirectory();             // GetModuleFileName / dladdr
kernel_lib += path_sep;
kernel_lib += basename;

auto gen = llvm::orc::DynamicLibrarySearchGenerator::Load(
    kernel_lib.c_str(), global_prefix);
jit->getMainJITDylib().addGenerator(std::move(*gen));
```

`thisModuleDirectory()` anchors the lookup to the EP DLL's own directory, so the kernel SO/DLL resolves through the loader without any `LD_LIBRARY_PATH` / `PATH` dependency. The generator is added BEFORE `GetForCurrentProcess` so the per-arch DLL takes priority over any look-alike symbol that may live in another already-loaded module.

### 9. Install layout

After `cmake --install`, the install prefix contains:

- Windows: `<prefix>/bin/hipgpu.dll` (the EP) and `<prefix>/bin/custom_kernels_<arch>.dll` (one per requested arch) co-located.
- Linux:   `<prefix>/lib/libhipgpu.so` (the EP) and `<prefix>/lib/libcustom_kernels_<arch>.so` (one per requested arch) co-located. The EP `.so` is built with `RPATH=$ORIGIN`.

CI workflows assert co-location by checking for `custom_kernels_gfx1151.dll` / `libcustom_kernels_gfx1151.so` in the staging step — failure here means the install rule in `lib/Runtime/Kernels/CMakeLists.txt` regressed.

### 10. `lib/Runtime/Kernels/hip/matmul_nbits_kernel.hip`

Implements MatMulNBits — fused dequant + matmul for INT4 packed weights (FP16 activations). This is the dominant operator in INT4 LLM decode (~78% of GPU time for Llama 8B).

Five execution paths, auto-dispatched by shape:

| Path | Condition | Strategy |
|------|-----------|----------|
| Direct-B WMMA (few rows) | batch==1, K%32==0, 8≤M≤16, int4, power-of-two block_size ≥ 32, wave32 | Weight streamed straight into registers once per 16-row tile, no LDS staging (see below) |
| WMMA | batch==1, K%32==0, M>16 (or 8≤M≤16 when the direct-B path declines) | RDNA3 wave matrix multiply with double-buffered shared memory, grid swizzling |
| GEMV col-major | batch==1, K%32==0, 1<M<16 | K-parallel GEMV with internal row→col transpose, FP16 zero points, autotuned |
| GEMV row-major | batch==1, K%32==0, M=1 | K-parallel GEMV, uint8 zero points (nibble-unpacked if packed), autotuned |
| Naive | fallback | Per-element row-major, uint8 zero points (nibble-unpacked if packed) |

**Single-token decode (M=1) uses the GEMV row-major path.** Key design choices:

- **K-parallel reduction**: Each threadblock cooperates on the K dimension for TILE_N output columns. This gives sequential per-row B access that is prefetcher-friendly on LPDDR5X (APU shared memory). An N-parallel approach (each thread reads all K/2 bytes) was tried and abandoned — scattered reads across hundreds of loads defeated the LPDDR5X prefetcher. A tiled B layout variant `[K/32, N, 16]` was also tried (28% regression).
- **Factored dequant**: Computes `(dot(A,B) - a_sum*zp) * scale`, saving ~40% FLOPs vs the naive `sum(a[k] * (b[k]-zp) * scale)`. Single multiply per group instead of per-element.
- **Vectorized B loads**: 128-bit (uint4) main loop processes 32 nibbles per transaction, with uint2 (16-nibble) and uint32 (8-nibble) remainder phases. Load-compute separation issues all B loads before FMA compute. Explicit `__fmaf_rn` intrinsics for dot product accumulation.
- **Runtime autotune**: First call for each (M,N,K,block_size) benchmarks all 35 (BLOCK_SIZE, TILE_N) configurations and caches the fastest. BLOCK_SIZE ∈ {32,64,128,256,512,1024}, TILE_N ∈ {1,2,4,8,16,32,64}. BS=32 configs use single-warp shuffle-only reduction (no LDS). TILE_N=32 tested only when N≥1024; TILE_N=64 only when N≥2048.
- **Compile-time warp size**: RDNA 3 (gfx11xx) runs wave32 by default. The reduction uses `constexpr int WARP_SIZE = 32` for dead-code elimination — a runtime `__builtin_amdgcn_wavefrontsize()` check caused 13% regression due to both branches being compiled for every template instantiation.
- **Single-warp fast path**: For BLOCK_SIZE=32 (one wave on RDNA 3), `if constexpr (BLOCK_SIZE <= WARP_SIZE)` eliminates the shared memory reduction entirely — warp shuffle result is final, no `__syncthreads` or LDS write/read needed.
- **M=1 col-major bypass**: For M=1 decode, the GEMV path skips the col-major GEMV route (which requires FP16 zero-point conversion via `convertZpToFp16`) and falls through to the row-major GEMV path which reads uint8 zero_points natively. Saves 225 kernel launches per Llama 8B inference. The M=1 autotune cache key also deduplicates row/col entries since the layouts are identical for a single row.
- **Packed nibble ZP unpacking**: ONNX MatMulNBits stores zero_points as packed nibbles when `zp_elem_size==1`: shape `[N, ceil(k_blocks/2)]` with two 4-bit ZPs per byte (low nibble = even group, high nibble = odd group). The GEMV row-major and naive paths index ZPs as `zp[n * k_blocks + grp]` expecting one byte per group. A `unpack_zp_nibbles_to_u8_kernel` unpacks to `[N, k_blocks]` uint8 (one ZP per byte) into a persistent grow-on-demand GPU buffer before dispatch. Without this, block_size=128 models (e.g. Qwen2.5-14B) cause 2x out-of-bounds GPU memory reads and crash. The WMMA/col-major paths use `convertZpToFp16` which already handles packed nibbles correctly.
- **Optimization attempts that regressed**: K-loop unroll x2 (+5% register spilling), nontemporal stores (+3%, output too small to pollute cache), N-parallel tiled GEMV (+28%, prefetcher defeated). All reverted with comments documenting the regression.

**Weight layout**: B is stored as `[N, K/2]` with pairs of 4-bit values packed into bytes (low nibble first). Scales are per quantization group: `[N, ceil(K/block_size)]`. Zero-points may be the packed integer stream (`zp_elem_size==1`: packed nibbles for bits=4, 4-per-byte for bits=2, a continuous 3-bit stream for bits=3) or per-group FP16 `[N, k_blocks]` (`zp_elem_size==2`). block_size is always power-of-2 (typically 32 or 128), enabling bit-shift group index calculation.

**bits=2 fractional FP16 zero-points**: AMD Quark 2-bit models encode the non-uniform levels `[-1, -1/3, 1/3, 1]` in the `(index - zero_point) * scale` form by using a *fractional* zero-point of `1.5` (the `2/3` factor is folded into the per-group scale). These arrive as an FP16 zero-point tensor (`zp_elem_size==2`, one value per group), which must be read as FP16 — rounding to an integer would corrupt the `1.5`. The u2 GEMV, WMMA (fused inline-decode and dequant+GEMM), and naive kernels are templated on the zero-point element type (`uint8_t` for the packed-integer path, `_Float16`/`__half` for this path); the dequant math is already float, so the FP16 path matches the uint8 path's performance and the integer path is unchanged. The FP16 buffer is one value per group already, so it is passed straight through with no unpack/convert step.

**WMMA path** (prefill, M≥16): Transposes A/C to column-major internally, converts uint8 zero-points to FP16, then uses `__builtin_amdgcn_wmma_f16_16x16x16_f16` intrinsics with double-buffered shared memory for A tiles and grid swizzling (Morton-order blocks) for L2 cache locality.

**Direct-B WMMA for a few rows** (`hip_matmul_nbits_wmma_smallm`, 8..16 rows by default: a block drafter's block, a wide speculative verify call). The LDS-staged tiles compute 32-64 rows whatever M is and wait on a barrier every K step, so at these row counts they stream the weight at a fraction of the bus. This path reuses the register-only core of the QMoE expert kernel (`SmallMWmmaAccum`): each lane loads its column's packed nibbles straight from global memory in WMMA fragment order, dequantizes them in registers with the magic-bias math of the WMMA tiles (fractional fp16 zero points included), and every 16-row tile reads the weight once. A workgroup covers 16 or 32 columns; its waves (at most 16) split K into contiguous ranges, each walked as runs of CPW 32-wide chunks, and are summed through LDS once at the end. Bias, fp16 zero points and packed uint4 zero points are read as they arrive, so for the rows it claims (`hip_matmul_nbits_wmma_smallm_claims`) `wrap_matmul_nbits` builds no unpacked zero-point copies and skips the row-padding repack. Rows the dp4a kernels take (`HIPDNN_EP_MATMUL_DP4A_MAX_M`) stay on them, including the grouped verify kernels, and a config pinned with `HIPDNN_MATMUL_NBITS_WMMA_CFG` keeps its rows on that LDS-staged tile. The config (`kSmallMDenseConfigs`) is chosen from M, N and K, without autotuning. `HIPDNN_EP_MATMUL_WMMA_SMALLM=0` restores the previous paths; `HIPDNN_EP_MATMUL_WMMA_SMALLM_MIN_M` / `_MAX_M` move the row window; `_CFG` pins a config and `_WAVES` caps the waves per workgroup.

**Extended WMMA entries.** `WMMA_EXT_CONFIGS` lists fused int4 entries that run `GemmFp16U4ImplX` (`matmul_nbits_wmma_core_x.h`) instead of the shipped `GemmFp16U4Impl`. The extended core is a separate copy so that no existing `kWmmaConfigs` entry changes. It is specialized to the fused-dequant, FP16-zero-point, no-bias contract its kernels use. Extended entries are chosen only through a LUT that names them (or by the sweep on such a device), never by the online autotuner. They were measured and verified on gfx1151 only, so they run only on a gfx1151 device: `wmmaConfigApplies` refuses them on any other device, which covers LUT answers, sweep candidates, `HIPDNN_MATMUL_NBITS_WMMA_CFG` and an explicit config index. The kernels are still compiled into every WMMA code object (`gfx11-generic` serves gfx1151 too), but nothing launches them elsewhere. `WmmaConfig::variant` selects pipeline options per entry:

| Bit | Option |
|---|---|
| 1 | Two-deep global prefetch: two register sets of A/B in flight, with quant-group constants carried per tile |
| 2 | Wave-uniform source base plus 32-bit per-thread offsets |
| 4 | Store-first step: write tile i+1 to LDS, issue loads for i+2, then run tile i's WMMAs |
| 8/16/24 | `sched_group_barrier` pattern on the store-first step (full / LDS reads + global loads / dequant VALU) |
| 32 | Stage C through LDS and write 16-byte rows (interior tiles only) |
| 64 | XOR-swizzle 16-byte LDS chunks instead of padding rows |
| 128 | CU mode: the kernel's waves share one CU and its half of the LDS instead of spreading over the WGP |

An entry's swizzle (`WmmaConfig::swizzle_n`) is the tile-mapping width, a launch argument: groups of that many N-tiles are walked down all M-tiles (1 is plain row-major), which decides whether a group's B columns or the current A rows are reused from cache. Entries that differ only in it run the same kernels, so a width costs no build size.

What the measurements behind these options showed (gfx1151, int4 prefill shapes of the models used to build its table):

- Once B rows are padded (the per-call repack for aliasing strides), the fused dequant VALU work limits int4 at large M. Options that let the next tile's dequant overlap the current WMMAs (store-first, two-deep prefetch) help most. Moving dequant later, by keeping int4 B in LDS and dequantizing at fragment load, did not help.
- No single option set wins everywhere, so each entry is a measured winner for some shapes and the LUT picks per shape.
- `sched_group_barrier` patterns constrain the compiler's schedule, so whether one helps depends on the compiler version. That is one reason LUT rows must be measured on the product kernel binary (see the autotune README).
- The two-deep prefetch also depends on how the compiler widens each tile's 16-bit scale for the packed dequant. Widened in place, in the register its load is still filling, the scale waits for every load in flight and the prefetch drains at every K-step; TheRock 7.13 did that on Linux. HIP 7.16, the SDK of both platforms, widens into another register. After a compiler bump, check the PGR 2 K-loops for `s_waitcnt vmcnt(0)` before the step's WMMAs.

Every extended entry is forced by index in the `Xfp16_Wu4_Yfp16` kernel unit test through `hip_matmul_nbits_u4_wmma_run_config`, which runs exactly the requested config or fails. On any device other than gfx1151 (`hip_matmul_nbits_u4_wmma_ext_device` returns 0), it launches nothing and the test skips that phase. `update_lut.py` rejects a table naming an entry that `WMMA_EXT_CONFIGS` does not compile.

**Grouped dp4a GEMV** (`hip.matmul_nbits_group`, `hip_matmul_nbits_dp4a_group`, `hip_matmul_nbits_dp4a_group_f16zp`). `hip-fusion-transform` groups 2-4 int4 `hip.matmul_nbits` ops that read the same fp16 activation, such as a layer's q/k/v or its MLP gate and up. A projection read only through column slices becomes one member per slice. To be grouped, members need no `g_idx` and no bias, the same K, block_size and scale type, and either no zero points or zero points of the same element size (packed uint8 or fp16) on every member. For one activation row, the runtime quantizes the row to int8 once (`hip_matmul_nbits_quant_act_i8`, one scale per quantization block) and computes every projection in one launch:

- Epilogue 0 (concat) writes each projection to its own output. Each segment keeps the column tiles it would have alone.
- Epilogue 1 (silu_mul) applies when two weights have equal N and their only consumer is SiLU(gate) * up (including `hip.swish(gate) * up` with alpha=1 and input_scale=1). It computes the same columns of both weights and writes silu(gate) * up. Each intermediate is rounded to fp16, as in the unfused Sigmoid and Mul graph.

Other row counts run each projection through the MatMulNBits kernels. The silu_mul form writes gate into the output and up into `matmul_group_scratch`, then applies `hip_matmul_nbits_silu_mul` in place. That scratch is M * N * 2 bytes, owned by the session, grown by 1.5x and freed at session destroy.

Concat groups with block_size 32 and K = 2048, 4096 or 8192 run one 32-lane block per output row (`matmul_nbits_gemv_dp4a_group_wave_kernel`). Each lane reads one run of G = K / 1024 consecutive 32-wide blocks: G * 16 weight bytes, plus that run's scales, zero points and activation scales in one vector load each. The whole row is then in flight in a single pass. At decode these weights are read cold from DRAM. The tile kernel below reads 16 bytes per lane per row, with 2-byte scale loads, and its lanes loop when K exceeds 32 times the block's threads. Measured cold, it ran a few percent short of a pure read of the same bytes on wide groups. On narrow groups with large K, such as 260 rows at K = 8192, it took about twice as long. The wave kernel has no config and is not tuned. It needs 16-byte-aligned weights and activation copy, with scales, zero points and activation scales aligned to their run. A misaligned group, a pinned `HIPDNN_EP_MATMUL_DP4A_CFG`, or any other shape keeps the tile kernel.

For the tile kernel, the launch config is one of the 29 dp4a GEMV configs (`kGemvConfigs`: 32-1024 threads, tile_n 1-16; the silu_mul form halves tile_n). It is tuned on the grouped kernel itself, per group shape (`getOrTuneDp4aGroupConfig`), with the widest segment's single-weight config as the seed, and cached in-process only. The tuner keeps the seed when the seed runs under 0.1 ms, or when no candidate beats it by 5%. `HIPDNN_EP_MATMUL_DP4A_CFG` pins it, as it pins the other dp4a GEMVs. A session's first decode step pays for this tuning once.

**fp16 GEMV** (`hip_gemv_f16_kn`). A dense f16 `hip.matmul` with one activation row and a row-major `[K, N]` B (K ≤ 8192, N ≤ 16384, N % 8 == 0, 16-byte aligned B) skips hipBLASLt for one GEMV launch; wider outputs, such as an LM head, stay on hipBLASLt, which measured no slower there. Up to `HIPDNN_EP_MATMUL_GEMV_MAX_M` rows (default 4) of a contiguous activation against a narrow B (N ≤ 512) launch the GEMV once per row, so each row re-reads B from cache and equals its own one-row result bit for bit. A workgroup owns the columns of a few 16-byte vectors over all of K; each lane loads one vector of a row and the 256 threads' row groups stride over K. Below N = 1024 a workgroup takes one or two vectors (`gemv_kn_kernel`, shared with the f32 GEMV), because the workgroup count sets the bandwidth there. From N = 1024 it takes 128 or 256 columns (`gemv_f16_wide_kernel`), so the workgroup count grows more slowly than N.

Sibling projections of one activation reach this kernel as one wider `hip.matmul`: `hip-merge-sibling-matmuls` (with `decode-gemv-only`, after `hip-fusion-transform`) concatenates their exclusive constant weights along N up to `N <= 512` for single-row and dynamic-M graphs (see [pipeline_pass_menu.md](../pipeline_pass_menu.md)), so a decode step reads the activation once and launches one GEMV for all of them. A wider merge would take the 2-4 rows of a verify call off the per-row GEMV, so wider projections stay separate.

**Producer-written activation copies.** When a group's activation comes straight from `hip.skip_rms_norm`, `hip.hyper_connection_pre_mix` or `hip.hyper_connection_post_mix_norm`, that producer also writes the int8 copy (`quant_outputs`, `quant_block_size = 32`). Its layout and rounding match `hip_matmul_nbits_quant_act_i8`, and the group reads it (`quantized(...)`) instead of quantizing the rows, with the single-row grouped kernel or, for the 2..8 rows of a speculative verify call, the rows kernel. Both sides test `hip_norm_quant_supported(rows, K, 32)` (1 to 8 fp16 rows, K % 32 == 0), so they agree without a flag between them. A shape outside that test falls back to the plain producer plus the group's own quantization. The post-mix norm's copy covers the flattened `branches * hidden` row. A branch that does not start on a 32-element boundary takes the plain kernel plus the standalone quantizer, which writes the same bytes.

The post-mix norm serves calls of up to 64 (row, branch) pairs with hidden <= 4096 from a 1024-thread block per pair, and larger calls from 256 threads. The two kernels sum the squares in different orders, so `normed` for a row can differ by one fp16 ulp, or a few fp32 ulps, depending on the call's row count. `residual` does not depend on it.

The `group` phase of the `Xfp16_Wu4_Yfp16` kernel unit test runs on every coverage tier and checks these contracts directly:

- every producer copy equals `hip_matmul_nbits_quant_act_i8` of the producer's fp16 output, byte for byte;
- every producer's fp16 outputs equal its plain entry point's;
- the group's result from a prefilled copy equals its result from its own quantization;
- the grouped outputs match the CPU reference, on both the wave kernel (K 2048/4096/8192 at block 32, with and without zero points, a one-row segment) and the tile kernel (block 128, silu_mul, other K, misaligned scales);
- the 1024-thread post-mix norm stays within the ulp bound of the 256-thread kernel across row counts.

**Single-token int4 QMoE decode** (`hip_qmoe_decode_fused_dp4a`). One token's MoE layer runs as top-k routing, an int8 quantization of the input, FC1 + SwiGLU, an int8 quantization of the k expert activations, and FC2 fused with the weighted k-slot sum. FC1 and FC2 read the k selected experts' weights cold, so their cost is DRAM bandwidth, and what holds it down is how a wave splits its loads:

- At block_size 32, FC1 takes `qmoe_decode_fc1_dp4a_rows_kernel` when hidden is 2048 or 4096 (64 or 128 groups). Sixteen lanes share a weight row, and each lane reads 4 or 8 consecutive groups: one run of weight bytes and one vector load of their scales. The general kernel spreads a row's groups over the block and loads every scale 2 bytes at a time. Those small loads and its cross-wave reduction keep it well below the weight-only read rate on cold weights.
- At block_size 32, FC2 takes `qmoe_decode_fc2_reduce_dp4a_slots_kernel` when inter is 512 or 1024 (16 or 32 groups). Each 32-lane group takes one expert slot and 16 or 8 consecutive output rows, so its loads are contiguous runs of one expert. The general kernels give each slot a segment of lanes within the group. Each load instruction then spans k experts in pieces of a few dozen bytes.
- Both kernels are sized so that a lane covers its part of a row in one run. A lane that loops over a second run serializes its loads and is slower than the general kernels, so other shapes keep the general kernels.
- Both kernels use vector loads of up to 16 bytes. A call whose weights, scales or quantized activations are not 16-byte aligned takes the general kernels.

Each of the small launches between FC1 and FC2 costs about as much as it computes, so two of them are folded away:

- When FC1 takes the row kernel, it quantizes the k slot activations itself. A block that finishes its outputs bumps a counter per 32-wide group. The block that completes a group quantizes it from L2 and resets the counter. The counters have a buffer of their own in the runtime state, apart from the workspace that other ops overwrite. It is zeroed when it is allocated, and every call leaves it at zero. Only the decode that launches one token at a time requests it, and the request never reclaims expert pools. Without it, the activations are quantized in a separate launch.
- When `hip.qmoe` shares its input with a `hip.matmul_nbits_group` whose producer writes an int8 copy (see producer-written activation copies above), the fusion transform hands the copy to the QMoE as well (`quantized(...)`). Single-token decode reads it instead of quantizing the input under the producer's own `hip_norm_quant_supported` test, so a shape the producer skipped never reads a stale copy.

Bursts of 2 to 8 tokens with at most 64 slots take the expert-major kernels (`hip_qmoe_decode_fused_dp4a_experts`), which walk each distinct expert's weights once for all the tokens routed to it. Larger fused calls, and `HIPDNN_EP_QMOE_EXPERT_MAJOR=0`, use the online-tuned general FC1. Both quantize the input and the slot activations in their own launches and ignore the producer's copy. `HIPDNN_EP_QMOE_BURST=0` launches each token as a single-token call instead, which reads that token's row of the copy.

The `Xfp16_Wu4_Yfp16` QMoE kernel unit test covers both kernels, with and without zero points and biases, including a k that leaves one slot group of the FC2 block a shorter walk than the other. It checks that the counters end at zero, that reading a producer copy gives the same output bits as quantizing the input in the call, and that a single-token call does read the copy. Its cold timing rotates copies of whole expert tensors. When the routing is fixed and only the selected experts are read, the bytes actually read can fit in the last-level cache, which understates the cold cost.

## Key Design Decisions

- **Per-arch SHARED library, not static lib**: One `custom_kernels_<arch>.{dll,so}` per arch in `HIP_ARCHITECTURES`, each with a single fatbin slice. Co-located with the EP binary; `LlvmIrJit::create` `dlopen`s the matching variant at JIT init based on `gcnArchName`. Per-model bitcode stays free of GPU code, which is what keeps it OS-portable and bytewise-stable across model recompiles when only the host CRT changes.
- **Pure C header interface**: The header uses only C types (`void`*, `int64_t`, `float`) so it can be included by Clang during bitcode compilation AND by MSVC if needed.
- **Separation of concerns**: `.hip` files contain device code (compiled by hipcc); `.cpp` runtime wrappers contain host logic (compiled by Clang to bitcode and embedded as `runtime.bc` inside the EP DLL). They communicate through the C header.
- **`hip_utils.cmake` reuse**: Proven approach for Windows hipcc compilation, multi-config generators, architecture flags. The `OFFLOAD_ARCHS` arg overrides the global `HIP_ARCHITECTURES` so each per-arch target builds a single-slice fatbin instead of a multi-slice bloated one.
