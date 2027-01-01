/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#pragma once
// Runtime debug logging gated on HIPDNN_EP_DEBUG env var (default: off)
// Set HIPDNN_EP_DEBUG=1 to enable all [Runtime DEBUG] output.
// Set HIPDNN_EP_PERF=1 to enable only [PERF] timing breakdown per inference.
#include <cstdio>
#include <cstdlib>
#include <string>

#include "hip/env.h" // single cross-platform env reader (see its header)

inline bool hipdnn_ep_debug_enabled() {
  static const bool enabled = hipdnn_ep::env_enabled("HIPDNN_EP_DEBUG");
  return enabled;
}

// W4A8 integer-dot-product (dp4a) path for matmul_nbits GEMV. When enabled,
// eligible bits==4, K%32==0 fp16 GEMVs dynamically quantize the activation to
// per-group int8 and use a v_dot4_i32_iu8 dot product instead of the
// dequant-ALU-bound fp GEMV.
// DEFAULT-ON (so CI validates the optimization); set HIPDNN_EP_MATMUL_DP4A=0
// to force the classic fp GEMV path for A/B isolation. Latched on first read
// like the other flags here.
inline bool hipdnn_ep_matmul_dp4a_enabled() {
  static const bool enabled =
      hipdnn_ep::env_enabled_default_on("HIPDNN_EP_MATMUL_DP4A");
  return enabled;
}

// Widest token burst wrap_qmoe serves by iterating the one-token fused kernel
// (three launches per token, no host sync, one expert set read per token)
// instead of the grouped path (one pass over the union of experts in padded
// WMMA tiles). Speculative verify presents 2-8 tokens. 1 restores the
// decode-only behaviour, which is the A/B control. Clamped to [1, 64].
// With the dp4a burst launch (hipdnn_ep_qmoe_burst_enabled) fused beats
// grouped through 8 tokens on gfx1151 (Qwen3.6-35B-A3B, 256 experts top-8);
// the per-token loop alone crosses over at 5.
inline int hipdnn_ep_qmoe_fused_max_tokens() {
  static const int n = [] {
    const std::string v =
        hipdnn_ep::env_string("HIPDNN_EP_QMOE_FUSED_MAX_TOKENS");
    if (v.empty())
      return 8;
    const int parsed = atoi(v.c_str());
    return (parsed >= 1 && parsed <= 64) ? parsed : 8;
  }();
  return n;
}

// Serve a fused QMoE burst (2..fused_max_tokens tokens) with one set of dp4a
// launches over all token*k slots instead of one set per token. Default on;
// HIPDNN_EP_QMOE_BURST=0 restores the per-token loop for A/B.
inline bool hipdnn_ep_qmoe_burst_enabled() {
  static const bool enabled =
      hipdnn_ep::env_enabled_default_on("HIPDNN_EP_QMOE_BURST");
  return enabled;
}

// Expert-major kernels for a 4-bit dp4a burst
// (hip_qmoe_decode_fused_dp4a_experts): 0 = slot-major (one pass over an
// expert's weights per token routed to it), 1 = expert-major FC1, 2 =
// expert-major FC1 and FC2 (default). Clamped to [0, 2]; 0 is the A/B control.
inline int hipdnn_ep_qmoe_expert_major() {
  static const int m = [] {
    const std::string v = hipdnn_ep::env_string("HIPDNN_EP_QMOE_EXPERT_MAJOR");
    if (v.empty())
      return 2;
    const int parsed = atoi(v.c_str());
    return parsed < 0 ? 0 : (parsed > 2 ? 2 : parsed);
  }();
  return m;
}

// hip.mla_attention decode on its int4 up-projections (query absorb and
// v_b projection) instead of hipBLASLt over their fp16 copies. Default on;
// HIPDNN_EP_MLA_INT4_DECODE=0 restores the hipBLASLt path for A/B.
inline bool hipdnn_ep_mla_int4_decode_enabled() {
  static const bool enabled =
      hipdnn_ep::env_enabled_default_on("HIPDNN_EP_MLA_INT4_DECODE");
  return enabled;
}

// 2-bit QMoE experts on the W2A8 dp4a fused decode (needs the dp4a path on
// too).
inline bool hipdnn_ep_qmoe_dp4a_u2_enabled() {
  static const bool enabled =
      hipdnn_ep::env_enabled_default_on("HIPDNN_EP_QMOE_DP4A_U2");
  return enabled;
}

// Longest sequence wrap_linear_attention runs through the one-launch burst
// kernel (decode included) instead of copy + per-step decode or the chunked
// prefill scan. Clamped to [0, 64]; 0 disables.
inline int hipdnn_ep_la_burst_max_tokens() {
  static const int n = [] {
    const std::string v =
        hipdnn_ep::env_string("HIPDNN_EP_LA_BURST_MAX_TOKENS");
    if (v.empty())
      return 16;
    const int parsed = atoi(v.c_str());
    return (parsed >= 0 && parsed <= 64) ? parsed : 16;
  }();
  return n;
}

// Widest M the dp4a path claims. 1 is decode; above that is the speculative
// verify pass, where blocking rows over one pass of the weight is the whole
// point (see the GEMV-M dp4a section in matmul_nbits_kernel.hip). The default
// stops below the fp path's WMMA cutoff, which owns M >= 8 and is measured
// per shape there. HIPDNN_EP_MATMUL_DP4A_MAX_M=1 restores decode-only
// behaviour, which is the A/B control for the verify-pass claim.
inline int hipdnn_ep_matmul_dp4a_max_m() {
  static const int m = [] {
    const std::string v = hipdnn_ep::env_string("HIPDNN_EP_MATMUL_DP4A_MAX_M");
    if (v.empty())
      return 7;
    const int parsed = atoi(v.c_str());
    return (parsed >= 1 && parsed <= 64) ? parsed : 7;
  }();
  return m;
}

// Most rows hip.matmul_nbits_group hands the grouped dp4a kernels: one
// quantization of the rows and one launch for every segment (2..8 rows, within
// hipdnn_ep_matmul_dp4a_max_m; see hip_matmul_nbits_dp4a_group_rows).
// HIPDNN_EP_MATMUL_GROUP_MAX_M=1 keeps the grouped kernel to decode and runs
// each segment through MatMulNBits at more rows, which is the A/B control.
// Clamped to [1, 8].
inline int hipdnn_ep_matmul_group_max_m() {
  static const int m = [] {
    const std::string v = hipdnn_ep::env_string("HIPDNN_EP_MATMUL_GROUP_MAX_M");
    if (v.empty())
      return 8;
    const int parsed = atoi(v.c_str());
    return parsed < 1 ? 1 : (parsed > 8 ? 8 : parsed);
  }();
  return m;
}

// Most rows an fp16 MatMul against a narrow weight runs as one GEMV launch per
// row instead of a hipBLASLt call (see wrap_hipblasLtMatmul): 4, from where
// the launches cost what the one call does. HIPDNN_EP_MATMUL_GEMV_MAX_M=1
// keeps the GEMV to one row, which is the A/B control. Clamped to [1, 8].
inline int hipdnn_ep_matmul_gemv_max_m() {
  static const int m = [] {
    const std::string v = hipdnn_ep::env_string("HIPDNN_EP_MATMUL_GEMV_MAX_M");
    if (v.empty())
      return 4;
    const int parsed = atoi(v.c_str());
    return parsed < 1 ? 1 : (parsed > 8 ? 8 : parsed);
  }();
  return m;
}

// Run a MatMul whose batches are single rows against one shared weight
// ([batch, 1, K] @ [K, N]) as one dense [batch, K] @ [K, N] GEMM instead of a
// batch of one-row GEMMs (see wrap_hipblasLtMatmul). Default on;
// HIPDNN_EP_MATMUL_FOLD_BATCH_ROWS=0 keeps the batched call, which is the A/B
// control.
inline bool hipdnn_ep_matmul_fold_batch_rows_enabled() {
  static const bool enabled =
      hipdnn_ep::env_enabled_default_on("HIPDNN_EP_MATMUL_FOLD_BATCH_ROWS");
  return enabled;
}

// Largest ratio between a Gemm's M and the M an algo was benchmarked at for
// which wrap_gemm takes that algo over instead of benchmarking again (same N,
// K, transposes, type and bias epilogue; see reuseFamilyAlgo in gemm.cpp).
// HIPDNN_EP_GEMM_FAMILY_REUSE_MAX_RATIO=1 benchmarks every M, which is the A/B
// control. Clamped to [1, 64].
inline int hipdnn_ep_gemm_family_reuse_max_ratio() {
  static const int ratio = [] {
    const std::string v =
        hipdnn_ep::env_string("HIPDNN_EP_GEMM_FAMILY_REUSE_MAX_RATIO");
    if (v.empty())
      return 4;
    const int parsed = atoi(v.c_str());
    return parsed < 1 ? 1 : (parsed > 64 ? 64 : parsed);
  }();
  return ratio;
}

// Take wrap_gemm's algo for a new problem from the offline LUT
// (lib/Runtime/Kernels/hip/autotune/hipblaslt_gemm/README.md) before family
// reuse and the benchmark. Default on; HIPDNN_EP_GEMM_LUT=0 selects as before,
// which is the A/B control.
inline bool hipdnn_ep_gemm_lut_enabled() {
  static const bool enabled =
      hipdnn_ep::env_enabled_default_on("HIPDNN_EP_GEMM_LUT");
  return enabled;
}

// HIPDNN_EP_GEMM_LUT_LOG=1 (or HIPDNN_EP_DEBUG=1) logs which LUT wrap_gemm
// uses and whether each new problem hits, misses or rejects its row.
inline bool hipdnn_ep_gemm_lut_log_enabled() {
  static const bool enabled =
      hipdnn_ep::env_enabled("HIPDNN_EP_GEMM_LUT_LOG") ||
      hipdnn_ep_debug_enabled();
  return enabled;
}

inline bool hipdnn_ep_perf_enabled() {
  // PERF intentionally does NOT inherit from HIPDNN_EP_DEBUG: enabling PERF
  // forces a hipStreamSynchronize on every inference (so hipEventElapsedTime
  // can sample the H2D / Compute / D2H phases), which serializes the GPU
  // pipeline and skews measurements. Users who only want the per-call
  // [Runtime DEBUG] traces should not pay that cost.
  // A set HIPDNN_EP_TRACE_FILE also implies PERF (the trace needs the profiler
  // running).
  static const bool enabled =
      hipdnn_ep::env_enabled("HIPDNN_EP_PERF") ||
      !hipdnn_ep::env_string("HIPDNN_EP_TRACE_FILE").empty();
  return enabled;
}

// Chrome-trace output path (HIPDNN_EP_TRACE_FILE). Empty => tracing disabled.
// A non-empty path writes a chrome://tracing JSON of the per-op timeline (one
// fenceless marker per op, GPU time derived by differencing consecutive
// markers) and also flips hipdnn_ep_perf_enabled() on.
inline const std::string &hipdnn_ep_trace_path() {
  static const std::string path = hipdnn_ep::env_string("HIPDNN_EP_TRACE_FILE");
  return path;
}
inline bool hipdnn_ep_trace_enabled() {
  return !hipdnn_ep_trace_path().empty();
}

#define RUNTIME_DEBUG_LOG(fmt, ...)                                            \
  do {                                                                         \
    if (hipdnn_ep_debug_enabled())                                             \
      fprintf(stderr, fmt, ##__VA_ARGS__);                                     \
  } while (0)

// Conditional fprintf to stderr, gated on HIPDNN_EP_PERF only (DEBUG does
// not enable PERF; see hipdnn_ep_perf_enabled() above for why). Used by the
// per-inference [PERF] timing breakdown emitted from
// hipdnn_ep_runtime_tensor.cpp. Arguments are only evaluated when PERF is
// enabled, so leaving HIPDNN_EP_PERF unset has zero overhead.
#define RUNTIME_PERF_LOG(fmt, ...)                                             \
  do {                                                                         \
    if (hipdnn_ep_perf_enabled())                                              \
      fprintf(stderr, fmt, ##__VA_ARGS__);                                     \
  } while (0)
