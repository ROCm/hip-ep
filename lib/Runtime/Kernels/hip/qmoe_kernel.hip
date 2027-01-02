/*
 * Copyright (C) 2023 - 2025 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 *
 * QMoE sub-kernels — pure kernel launches, no memory or stream management.
 * The orchestration logic (hipMalloc, hipMemcpy, expert loop, hipFree) lives
 * in the runtime wrapper (lib/Runtime/real/qmoe.cpp).
 */

#include "hip_custom_kernels.h"
#include "hip_arch_compat.h"
#include "debug_log.h"
#include "hip/moe_route_abi.h"

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <type_traits>
#include <unordered_map>

static constexpr int kBlock = 256;
static_assert(HIP_QMOE_MAX_TOP_K <= 32,
              "topk_routing_wave_kernel keeps selected expert i "
              "in lane i of a 32-lane group");
static_assert(HIP_MOE_ROUTE_MAX_SELECTED <= HIP_QMOE_MAX_TOP_K &&
                  HIP_MOE_ROUTE_MAX_EXPERTS <= 32 * 16,
              "hip_moe_route runs on topk_routing_wave, at most 16 experts a "
              "lane");
// topk_routing runs one block per token with this many threads; per-expert exp
// values are staged in dynamic shared memory sized num_experts at launch, so
// there is no compile-time cap on the expert count.
static constexpr int kRoutingBlock = 256;

// ---------------------------------------------------------------------------
// Top-k routing (fp16 only): for each token, find top-k experts by
// probability. Uses insertion sort — k is small (typically 2-8).
// With router_weights, router_probs only selects the experts and the mixing
// weight of each selected expert is gathered from router_weights instead of
// the softmax of router_probs.
// ---------------------------------------------------------------------------
__global__ void topk_routing_kernel(
    const __half* __restrict__ router_probs,
    const __half* __restrict__ router_weights,
    int32_t* __restrict__ expert_indices,
    __half* __restrict__ expert_weights,
    int64_t num_tokens,
    int64_t num_experts,
    int64_t k,
    int64_t normalize) {
  // One block per token; threads cooperate over experts. The previous design
  // was one thread per token, so single-token decode left a lone thread to
  // scan all experts serially (~30 us/layer for 256 experts). Block-parallel
  // max / exp-sum reductions plus k rounds of block argmax cut that to a few us.
  const int token = static_cast<int>(blockIdx.x);
  if (token >= num_tokens) return;

  const __half* logits =
      router_probs + static_cast<int64_t>(token) * num_experts;
  const int tid = static_cast<int>(threadIdx.x);
  const int nthreads = static_cast<int>(blockDim.x);
  const int ik =
      static_cast<int>(k < HIP_QMOE_MAX_TOP_K ? k : HIP_QMOE_MAX_TOP_K);
  const int ne = static_cast<int>(num_experts);

  extern __shared__ float s_exp[];        // [num_experts] exp(logit - max)
  __shared__ float s_red[kRoutingBlock];  // reduction scratch
  __shared__ int s_idx[kRoutingBlock];
  __shared__ float s_w[HIP_QMOE_MAX_TOP_K]; // selected weights, fp32

  // Pass 1: stash logits, block-reduce the max (numerically-stable softmax).
  // A NaN logit is taken as -inf, as in the sigmoid routing: it sorts last but
  // stays selectable, so a token's k experts are distinct and in range.
  float lmax = -1e30f;
  for (int e = tid; e < ne; e += nthreads) {
    float v = static_cast<float>(logits[e]);
    v = v == v ? v : -INFINITY;
    s_exp[e] = v;
    lmax = fmaxf(lmax, v);
  }
  s_red[tid] = lmax;
  __syncthreads();
  for (int s = nthreads / 2; s > 0; s >>= 1) {
    if (tid < s)
      s_red[tid] = fmaxf(s_red[tid], s_red[tid + s]);
    __syncthreads();
  }
  const float max_logit = s_red[0];
  __syncthreads();

  // Pass 2: exp in place, block-reduce the softmax denominator over all experts.
  // exp(inf - inf) = NaN (a +inf logit) is taken as 0 for the same reason.
  float lsum = 0.0f;
  for (int e = tid; e < ne; e += nthreads) {
    float ev = expf(s_exp[e] - max_logit);
    ev = ev == ev ? ev : 0.0f;
    s_exp[e] = ev;
    lsum += ev;
  }
  s_red[tid] = lsum;
  __syncthreads();
  for (int s = nthreads / 2; s > 0; s >>= 1) {
    if (tid < s)
      s_red[tid] += s_red[tid + s];
    __syncthreads();
  }
  const float exp_sum = s_red[0];
  __syncthreads();

  // Pass 3: k rounds of block argmax over s_exp (exp is monotonic in logit, so
  // top-k by exp == top-k by logit). Ties resolve to the lower expert index to
  // match the previous insertion-sort order. The winner is masked each round.
  for (int i = 0; i < ik; i++) {
    float bv = -1e30f;
    int bi = ne;
    for (int e = tid; e < ne; e += nthreads) {
      float v = s_exp[e];
      if (v > bv || (v == bv && e < bi)) {
        bv = v;
        bi = e;
      }
    }
    s_red[tid] = bv;
    s_idx[tid] = bi;
    __syncthreads();
    for (int s = nthreads / 2; s > 0; s >>= 1) {
      if (tid < s) {
        if (s_red[tid + s] > s_red[tid] ||
            (s_red[tid + s] == s_red[tid] && s_idx[tid + s] < s_idx[tid])) {
          s_red[tid] = s_red[tid + s];
          s_idx[tid] = s_idx[tid + s];
        }
      }
      __syncthreads();
    }
    if (tid == 0) {
      const int win = s_idx[0];
      expert_indices[token * k + i] = win;
      s_w[i] = router_weights
                   ? static_cast<float>(
                         router_weights[static_cast<int64_t>(token) * num_experts + win])
                   : s_red[0] / exp_sum;
      s_exp[win] = -1e30f;
    }
    __syncthreads();
  }

  // Optional renormalization of the top-k weights to sum to 1. A zero sum
  // yields zero weights (only reachable with router_weights).
  if (tid == 0) {
    float scale = 1.0f;
    if (normalize) {
      float sum = 0.0f;
      for (int i = 0; i < ik; i++)
        sum += s_w[i];
      scale = sum != 0.0f ? 1.0f / sum : 0.0f;
    }
    for (int i = 0; i < ik; i++)
      expert_weights[token * k + i] = static_cast<__half>(s_w[i] * scale);
  }
}

// The weights of hip_moe_route (llama.cpp's routing): divided by
// max(sum, floor) when the floor is positive (by sum + floor with
// additive_floor), or a softmax over the selected logits, then times scale.
struct MoeRouteWeights {
  float floor;
  float scale;
  bool additive_floor;
  bool delayed_softmax;
};

// Same contract as topk_routing_kernel for num_experts <= 32 * EPL: one
// 32-lane group per token holds EPL experts per lane in registers and reduces
// with shuffles, so there is no LDS and no block barrier. A 32-thread block is
// a full wave on wave32 and the low half of one on wave64; the xor offsets
// stay below 32 either way.
//
// kMoeRoute selects hip_moe_route's form: fp32 in and out, no router_weights,
// a gate that is the softmax (kSoftmax) or the logits themselves, and
// MoeRouteWeights in place of `normalize`. Without it (QMoE's), the code is
// the fp16 softmax routing alone.
template <int EPL, typename T, bool kSoftmax, bool kMoeRoute>
__device__ __forceinline__ void topk_routing_wave(
    const T* __restrict__ router_probs, const T* __restrict__ router_weights,
    int32_t* __restrict__ expert_indices, T* __restrict__ expert_weights,
    int num_experts, int k, int normalize, const MoeRouteWeights& weighting) {
  static_assert(kSoftmax || kMoeRoute, "QMoE's routing gates by a softmax");
  const int token = static_cast<int>(blockIdx.x);
  const int lane = static_cast<int>(threadIdx.x);
  const int ne = num_experts;
  const T* logits = router_probs + static_cast<int64_t>(token) * ne;

  float v[EPL];
  float max_logit = -INFINITY;
#pragma unroll
  for (int j = 0; j < EPL; j++) {
    const int e = lane + 32 * j;
    v[j] = e < ne ? static_cast<float>(logits[e]) : -INFINITY;
    v[j] = v[j] == v[j] ? v[j] : -INFINITY;   // NaN logit: as in topk_routing_kernel
    max_logit = fmaxf(max_logit, v[j]);
  }

  // The values selected from, and the mark of padding and of experts already
  // selected, below every value: with the softmax, exp(logit - max) >= 0 (a NaN
  // from inf - inf is taken as 0, so every real expert stays selectable) and
  // -1. With the logits, -inf; a NaN or -inf logit takes -FLT_MAX, so k <=
  // num_experts selections always find an expert.
  constexpr float kTaken = kSoftmax ? -1.0f : -INFINITY;
  float exp_sum = 0.0f;
  if constexpr (kSoftmax) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
      max_logit = fmaxf(max_logit, __shfl_xor(max_logit, off));
#pragma unroll
    for (int j = 0; j < EPL; j++) {
      const float ev = expf(v[j] - max_logit);
      v[j] = (lane + 32 * j) < ne ? (ev == ev ? ev : 0.0f) : -1.0f;
      exp_sum += fmaxf(v[j], 0.0f);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
      exp_sum += __shfl_xor(exp_sum, off);
  } else {
#pragma unroll
    for (int j = 0; j < EPL; j++)
      if ((lane + 32 * j) < ne && (isnan(v[j]) || v[j] == -INFINITY))
        v[j] = -FLT_MAX;
  }

  // k rounds of argmax; ties resolve to the lower expert index, as in
  // topk_routing_kernel. Each lane scans its experts in ascending index order,
  // so a strict > keeps the lowest index among its own ties. The winner of
  // round i is wave-uniform after the shuffles; lane i keeps it.
  float my_w = 0.0f, w_total = 0.0f;
  int my_idx = 0;
  for (int i = 0; i < k; i++) {
    float bv = kSoftmax ? -2.0f : -INFINITY;
    int bi = ne;
#pragma unroll
    for (int j = 0; j < EPL; j++) {
      if (v[j] > bv) {
        bv = v[j];
        bi = lane + 32 * j;
      }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      const float ov = __shfl_xor(bv, off);
      const int oi = __shfl_xor(bi, off);
      if (ov > bv || (ov == bv && oi < bi)) {
        bv = ov;
        bi = oi;
      }
    }
#pragma unroll
    for (int j = 0; j < EPL; j++)
      if (bi == lane + 32 * j) v[j] = kTaken;
    float wi;
    if constexpr (kMoeRoute)
      wi = kSoftmax ? bv / exp_sum : bv;
    else
      wi = router_weights
               ? static_cast<float>(
                     router_weights[static_cast<int64_t>(token) * ne + bi])
               : bv / exp_sum;
    w_total += wi;
    if (lane == i) {
      my_w = wi;
      my_idx = bi;
    }
  }

  if constexpr (kMoeRoute) {
    float w = my_w;
    if (weighting.floor > 0.0f)
      w /= weighting.additive_floor ? w_total + weighting.floor
                                    : fmaxf(w_total, weighting.floor);
    if (weighting.delayed_softmax) {
      // Lane 0 holds the first, largest selection.
      const float top = __shfl(my_w, 0);
      float e = lane < k ? expf(my_w - top) : 0.0f;
      float sum = e;
#pragma unroll
      for (int off = 16; off > 0; off >>= 1)
        sum += __shfl_xor(sum, off);
      w = e / sum;
    }
    if (lane < k) {
      const int64_t slot = static_cast<int64_t>(token) * k + lane;
      expert_indices[slot] = my_idx;
      expert_weights[slot] = w * weighting.scale;
    }
  } else {
    // Optional renormalization of the top-k weights to sum to 1. A zero sum
    // yields zero weights (only reachable with router_weights).
    if (lane < k) {
      const float scale =
          normalize ? (w_total != 0.0f ? 1.0f / w_total : 0.0f) : 1.0f;
      expert_indices[token * k + lane] = my_idx;
      expert_weights[token * k + lane] = static_cast<__half>(my_w * scale);
    }
  }
}

template <int EPL>
__global__ void topk_routing_wave_kernel(
    const __half* __restrict__ router_probs,
    const __half* __restrict__ router_weights,
    int32_t* __restrict__ expert_indices,
    __half* __restrict__ expert_weights,
    int num_experts, int k, int normalize) {
  topk_routing_wave<EPL, __half, /*kSoftmax=*/true, /*kMoeRoute=*/false>(
      router_probs, router_weights, expert_indices, expert_weights,
      num_experts, k, normalize, MoeRouteWeights{});
}

template <int EPL, bool kSoftmax>
__global__ void moe_route_wave_kernel(const float* __restrict__ logits,
                                      int32_t* __restrict__ expert_ids,
                                      float* __restrict__ weights,
                                      int num_experts, int k,
                                      MoeRouteWeights weighting) {
  topk_routing_wave<EPL, float, kSoftmax, /*kMoeRoute=*/true>(
      logits, nullptr, expert_ids, weights, num_experts, k, 0, weighting);
}

// ---------------------------------------------------------------------------
// Sigmoid + correction-bias routing over fp32 logits: the experts are the
// top-k of sigmoid(logit) + bias in descending order, ties to the lower index
// (ONNX TopK), and each weight is its unbiased sigmoid score, divided by the
// sum over the k selected plus `norm_eps` when `normalize`, times `scale`,
// rounded once to fp16. Same output layout as topk_routing_kernel. A NaN
// score sorts last.
// ---------------------------------------------------------------------------
__global__ void qmoe_sigmoid_bias_route_kernel(
    const float* __restrict__ logits,
    const float* __restrict__ correction_bias,
    int32_t* __restrict__ expert_indices,
    __half* __restrict__ expert_weights,
    int64_t num_tokens,
    int64_t num_experts,
    int64_t k,
    int64_t normalize,
    float scale,
    float norm_eps) {
  const int token = static_cast<int>(blockIdx.x);
  if (token >= num_tokens) return;

  const float* row = logits + static_cast<int64_t>(token) * num_experts;
  const int tid = static_cast<int>(threadIdx.x);
  const int nthreads = static_cast<int>(blockDim.x);
  const int ik =
      static_cast<int>(k < HIP_QMOE_MAX_TOP_K ? k : HIP_QMOE_MAX_TOP_K);
  const int ne = static_cast<int>(num_experts);

  extern __shared__ float s_dyn[];
  float* s_prob = s_dyn;                                 // [ne] sigmoid
  float* s_sel = s_dyn + ne;                             // [ne] sigmoid + bias
  int* s_taken = reinterpret_cast<int*>(s_dyn + 2 * ne); // [ne]
  __shared__ float s_red[kRoutingBlock];
  __shared__ int s_idx[kRoutingBlock];
  __shared__ float s_w[HIP_QMOE_MAX_TOP_K];

  for (int e = tid; e < ne; e += nthreads) {
    const float p = 1.0f / (1.0f + expf(-row[e]));
    const float sel = p + correction_bias[e];
    s_prob[e] = p;
    s_sel[e] = sel == sel ? sel : -INFINITY;
    s_taken[e] = 0;
  }
  __syncthreads();

  for (int i = 0; i < ik; i++) {
    float bv = -INFINITY;
    int bi = ne;
    for (int e = tid; e < ne; e += nthreads) {
      const float v = s_sel[e];
      if (!s_taken[e] && (v > bv || (v == bv && e < bi))) {
        bv = v;
        bi = e;
      }
    }
    s_red[tid] = bv;
    s_idx[tid] = bi;
    __syncthreads();
    for (int s = nthreads / 2; s > 0; s >>= 1) {
      if (tid < s) {
        const float ov = s_red[tid + s];
        const int oi = s_idx[tid + s];
        if (oi < ne && (s_idx[tid] >= ne || ov > s_red[tid] ||
                        (ov == s_red[tid] && oi < s_idx[tid]))) {
          s_red[tid] = ov;
          s_idx[tid] = oi;
        }
      }
      __syncthreads();
    }
    if (tid == 0) {
      const int win = s_idx[0];
      expert_indices[static_cast<int64_t>(token) * k + i] = win;
      s_w[i] = s_prob[win];
      s_taken[win] = 1;
    }
    __syncthreads();
  }

  if (tid == 0) {
    float sum = 0.0f;
    for (int i = 0; i < ik; i++) sum += s_w[i];
    for (int i = 0; i < ik; i++) {
      const float w = normalize ? s_w[i] / (sum + norm_eps) : s_w[i];
      expert_weights[static_cast<int64_t>(token) * k + i] =
          static_cast<__half>(w * scale);
    }
  }
}

// Same contract as qmoe_sigmoid_bias_route_kernel for num_experts <= 32 * EPL
// and k <= 32, laid out like topk_routing_wave_kernel: one 32-lane group per
// token keeps EPL experts per lane in registers and reduces with shuffles.
// Selected experts are tracked in a bitmask rather than by overwriting the
// score, because a NaN score is stored as -inf and must stay selectable.
template <int EPL>
__global__ void qmoe_sigmoid_bias_route_wave_kernel(
    const float* __restrict__ logits,
    const float* __restrict__ correction_bias,
    int32_t* __restrict__ expert_indices,
    __half* __restrict__ expert_weights,
    int num_experts, int k, int normalize, float scale, float norm_eps) {
  const int token = static_cast<int>(blockIdx.x);
  const int lane = static_cast<int>(threadIdx.x);
  const int ne = num_experts;
  const float* row = logits + static_cast<int64_t>(token) * ne;

  float prob[EPL], sel[EPL];
  unsigned live = 0;
#pragma unroll
  for (int j = 0; j < EPL; j++) {
    const int e = lane + 32 * j;
    prob[j] = 0.0f;
    sel[j] = -INFINITY;
    if (e < ne) {
      const float p = 1.0f / (1.0f + expf(-row[e]));
      const float s = p + correction_bias[e];
      prob[j] = p;
      sel[j] = s == s ? s : -INFINITY;
      live |= 1u << j;
    }
  }

  // k rounds of argmax with ties to the lower expert index. Each lane scans
  // its experts in ascending index order; bi == ne marks "nothing left".
  float my_w = 0.0f, sum = 0.0f;
  int my_idx = 0;
  for (int i = 0; i < k; i++) {
    float bv = -INFINITY, bp = 0.0f;
    int bi = ne;
#pragma unroll
    for (int j = 0; j < EPL; j++) {
      if ((live >> j & 1u) && (bi == ne || sel[j] > bv)) {
        bv = sel[j];
        bp = prob[j];
        bi = lane + 32 * j;
      }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      const float ov = __shfl_xor(bv, off);
      const float op = __shfl_xor(bp, off);
      const int oi = __shfl_xor(bi, off);
      if (oi < ne &&
          (bi >= ne || ov > bv || (ov == bv && oi < bi))) {
        bv = ov;
        bp = op;
        bi = oi;
      }
    }
#pragma unroll
    for (int j = 0; j < EPL; j++)
      if (bi == lane + 32 * j) live &= ~(1u << j);
    sum += bp;
    if (lane == i) {
      my_w = bp;
      my_idx = bi;
    }
  }

  if (lane < k) {
    const float w = normalize ? my_w / (sum + norm_eps) : my_w;
    expert_indices[static_cast<int64_t>(token) * k + lane] = my_idx;
    expert_weights[static_cast<int64_t>(token) * k + lane] =
        static_cast<__half>(w * scale);
  }
}

// hip_moe_route's sigmoid gate: qmoe_sigmoid_bias_route_wave_kernel's
// selection, F32 weights scaled as MoeRouteWeights says. (A kernel of its own
// so that QMoE's stays as it is.)
template <int EPL>
__global__ void moe_route_sigmoid_wave_kernel(
    const float* __restrict__ logits, const float* __restrict__ correction_bias,
    int32_t* __restrict__ expert_indices, float* __restrict__ expert_weights,
    int num_experts, int k, MoeRouteWeights weighting) {
  const int token = static_cast<int>(blockIdx.x);
  const int lane = static_cast<int>(threadIdx.x);
  const int ne = num_experts;
  const float* row = logits + static_cast<int64_t>(token) * ne;

  float prob[EPL], sel[EPL];
  unsigned live = 0;
#pragma unroll
  for (int j = 0; j < EPL; j++) {
    const int e = lane + 32 * j;
    prob[j] = 0.0f;
    sel[j] = -INFINITY;
    if (e < ne) {
      const float p = 1.0f / (1.0f + expf(-row[e]));
      const float s = p + correction_bias[e];
      prob[j] = p;
      sel[j] = s == s ? s : -INFINITY;
      live |= 1u << j;
    }
  }

  // k rounds of argmax with ties to the lower expert index. Each lane scans
  // its experts in ascending index order; bi == ne marks "nothing left".
  float my_w = 0.0f, sum = 0.0f;
  int my_idx = 0;
  for (int i = 0; i < k; i++) {
    float bv = -INFINITY, bp = 0.0f;
    int bi = ne;
#pragma unroll
    for (int j = 0; j < EPL; j++) {
      if ((live >> j & 1u) && (bi == ne || sel[j] > bv)) {
        bv = sel[j];
        bp = prob[j];
        bi = lane + 32 * j;
      }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      const float ov = __shfl_xor(bv, off);
      const float op = __shfl_xor(bp, off);
      const int oi = __shfl_xor(bi, off);
      if (oi < ne &&
          (bi >= ne || ov > bv || (ov == bv && oi < bi))) {
        bv = ov;
        bp = op;
        bi = oi;
      }
    }
#pragma unroll
    for (int j = 0; j < EPL; j++)
      if (bi == lane + 32 * j) live &= ~(1u << j);
    sum += bp;
    if (lane == i) {
      my_w = bp;
      my_idx = bi;
    }
  }

  if (lane < k) {
    const int64_t slot = static_cast<int64_t>(token) * k + lane;
    float w = my_w;
    if (weighting.floor > 0.0f)
      w /= weighting.additive_floor ? sum + weighting.floor
                                    : fmaxf(sum, weighting.floor);
    expert_indices[slot] = my_idx;
    expert_weights[slot] = w * weighting.scale;
  }
}

// ---------------------------------------------------------------------------
// Gather (fp16 only): collect rows by index.
// output[i, :] = input[token_ids[i], :]
// ---------------------------------------------------------------------------
template <int kVec>
struct alignas(2 * kVec) HalfVec {
  __half h[kVec];
};

// Vector width for kernels that move fp16 rows: 8 when every row and base
// pointer allows 16-byte accesses, else 1.
static int half_vec_width(int64_t width, const void* a, const void* b) {
  return width % 8 == 0 &&
                 ((reinterpret_cast<uintptr_t>(a) |
                   reinterpret_cast<uintptr_t>(b)) & 15) == 0
             ? 8
             : 1;
}

template <int kVec>
__global__ void gather_tokens_kernel(
    const __half* __restrict__ input,
    __half* __restrict__ gathered,
    const int32_t* __restrict__ token_ids,
    int64_t width,
    int64_t count) {
  using Vec = HalfVec<kVec>;
  const int64_t vec_width = width / kVec;
  int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= count * vec_width) return;

  int64_t row = idx / vec_width;
  int64_t col = idx - row * vec_width;
  int64_t src_row = static_cast<int64_t>(token_ids[row]);

  reinterpret_cast<Vec*>(gathered)[idx] =
      reinterpret_cast<const Vec*>(input)[src_row * vec_width + col];
}

// ---------------------------------------------------------------------------
// In-place bias addition (fp16 only): data[i, j] += bias[j]
// ---------------------------------------------------------------------------
__global__ void add_bias_kernel(
    __half* __restrict__ data,
    const __half* __restrict__ bias,
    int64_t n,
    int64_t width) {
  int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= n * width) return;

  int64_t col = idx % width;
  float val = static_cast<float>(data[idx]) + static_cast<float>(bias[col]);
  data[idx] = static_cast<__half>(val);
}

// ---------------------------------------------------------------------------
// SwiGLU activation (fp16 only, fused interleaved, swiglu_fusion=1).
//
// input:  [n, 2 * inter_size]  — interleaved: gate[0], up[0], gate[1], up[1]...
// output: [n, inter_size]
//
//   G = min(gate, limit)
//   L = clamp(linear, -limit, limit)
//   out = G * sigmoid(alpha * G) * (L + beta)
//
// The product can leave the fp16 range while gate/linear fit (an activation
// of ~8e5 from inputs of ~1e3). Each row is therefore computed in fp32 and
// stored as out / s, s a power of two (exact) that brings the row's largest
// |out| to at most kSwigluRowMax; row_scale[row] = s and the routed-pair
// reduce multiplies it back in, since fc2 is linear in its input row. The
// bound leaves fc2's fp16 output room above it. s is 1 for every row already
// within the bound, so those rows are stored exactly as before. With
// row_scale null no row is scaled.
// ---------------------------------------------------------------------------
// One block per row; each thread produces kVec contiguous outputs from
// 2 * kVec interleaved inputs (inter_size % kVec == 0).
constexpr float kSwigluRowMax = 1024.0f;
constexpr int kSwigluBlock = 256;

__device__ __forceinline__ float swiglu_value(float g, float l, float alpha,
                                              float beta, float limit) {
  const float G = fminf(g, limit);
  const float L = fmaxf(fminf(l, limit), -limit);
  const float sigmoid_val = 1.0f / (1.0f + expf(-alpha * G));
  return G * sigmoid_val * (L + beta);
}

template <int kVec>
__global__ void __launch_bounds__(kSwigluBlock) swiglu_kernel(
    const __half* __restrict__ input,
    __half* __restrict__ output,
    float* __restrict__ row_scale,
    int64_t inter_size,
    float alpha,
    float beta,
    float limit) {
  using In = HalfVec<2 * kVec>;
  using Out = HalfVec<kVec>;
  const int64_t row = blockIdx.x;
  const int tid = threadIdx.x;
  const int64_t vec_cols = inter_size / kVec;
  const In* in = reinterpret_cast<const In*>(input + row * 2 * inter_size);
  Out* out = reinterpret_cast<Out*>(output + row * inter_size);

  float inv_scale = 1.0f;
  if (row_scale) {
    float local_max = 0.0f;
    for (int64_t c = tid; c < vec_cols; c += kSwigluBlock) {
      const In v = in[c];
#pragma unroll
      for (int j = 0; j < kVec; ++j)
        local_max = fmaxf(
            local_max, fabsf(swiglu_value(static_cast<float>(v.h[2 * j]),
                                          static_cast<float>(v.h[2 * j + 1]),
                                          alpha, beta, limit)));
    }
    constexpr int WARP_SIZE = HIPDNN_WAVE_SIZE;
    constexpr int NUM_WARPS = kSwigluBlock / WARP_SIZE;
    for (int off = WARP_SIZE >> 1; off > 0; off >>= 1)
      local_max = fmaxf(local_max, __shfl_down(local_max, off));
    __shared__ float smax[NUM_WARPS];
    if ((tid & (WARP_SIZE - 1)) == 0)
      smax[tid / WARP_SIZE] = local_max;
    __syncthreads();
    float row_max = 0.0f;
#pragma unroll
    for (int i = 0; i < NUM_WARPS; i++)
      row_max = fmaxf(row_max, smax[i]);
    float scale = 1.0f;
    if (row_max > kSwigluRowMax && isfinite(row_max))
      scale = exp2f(ceilf(log2f(row_max / kSwigluRowMax)));
    inv_scale = 1.0f / scale;
    if (tid == 0)
      row_scale[row] = scale;
  }

  for (int64_t c = tid; c < vec_cols; c += kSwigluBlock) {
    const In v = in[c];
    Out o;
#pragma unroll
    for (int j = 0; j < kVec; ++j)
      o.h[j] = static_cast<__half>(
          swiglu_value(static_cast<float>(v.h[2 * j]),
                       static_cast<float>(v.h[2 * j + 1]), alpha, beta,
                       limit) *
          inv_scale);
    out[c] = o;
  }
}

// ---------------------------------------------------------------------------
// GeGLU activation (fp16 only, fused interleaved gate/up layout).
//
// input:  [n, 2 * inter_size] — gate[0], up[0], gate[1], up[1]...
// output: [n, inter_size]
//
// ONNX Runtime QMoE semantics: GELU_tanh(gate) * up. SwiGLU attributes
// affect only SwiGLU.
//
// Standalone GeGLU for the general QMoE path; no SwiGLU row scaling.
// ---------------------------------------------------------------------------
constexpr float kGeluTanhScale = 0.7978845608f;
constexpr float kGeluTanhCubic = 0.044715f;

__device__ __forceinline__ float geglu_value(float gate, float up) {
  const float gate3 = gate * gate * gate;
  const float gelu = 0.5f * gate *
      (1.0f + tanhf(kGeluTanhScale * (gate + kGeluTanhCubic * gate3)));
  return gelu * up;
}

template <int kVec>
__global__ void __launch_bounds__(kSwigluBlock) geglu_kernel(
    const __half* __restrict__ input,
    __half* __restrict__ output,
    int64_t inter_size) {
  using In = HalfVec<2 * kVec>;
  using Out = HalfVec<kVec>;
  const int64_t row = blockIdx.x;
  const int tid = threadIdx.x;
  const int64_t vec_cols = inter_size / kVec;
  const In* in = reinterpret_cast<const In*>(input + row * 2 * inter_size);
  Out* out = reinterpret_cast<Out*>(output + row * inter_size);

  for (int64_t c = tid; c < vec_cols; c += kSwigluBlock) {
    const In v = in[c];
    Out o;
#pragma unroll
    for (int j = 0; j < kVec; ++j)
      o.h[j] = static_cast<__half>(
          geglu_value(static_cast<float>(v.h[2 * j]),
                      static_cast<float>(v.h[2 * j + 1])));
    out[c] = o;
  }
}

// ---------------------------------------------------------------------------
// Weighted scatter-add (fp16 only):
//   output[token_ids[i], j] += weights[i] * expert_out[i, j]
//
// Safe when experts are processed serially (no concurrent writes to same row).
// ---------------------------------------------------------------------------
__global__ void scatter_add_kernel(
    __half* __restrict__ output,
    const __half* __restrict__ expert_out,
    const int32_t* __restrict__ token_ids,
    const __half* __restrict__ weights,
    int64_t width,
    int64_t count) {
  int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= count * width) return;

  int64_t row = idx / width;
  int64_t col = idx % width;
  int64_t dst_row = static_cast<int64_t>(token_ids[row]);

  float w = static_cast<float>(weights[row]);
  float val = static_cast<float>(expert_out[idx]);
  float out = static_cast<float>(output[dst_row * width + col]);

  output[dst_row * width + col] = static_cast<__half>(out + w * val);
}

// ---------------------------------------------------------------------------
// GPU-side expert bucketing (Phase 2 foundation).
//
// Replaces the host-side bucket loop in wrap_qmoe that today requires a D2H
// readback of expert_indices + expert_weights followed by hipStreamSynchronize
// (24 stalls/inference for gpt-oss-20b). With this kernel, the data is
// reorganized on the device into per-expert contiguous slices that downstream
// expert dispatch can consume directly via expert_counts / expert_offsets.
//
// Inputs:
//   expert_indices [num_tokens * k] int32 (output of topk_routing)
//   expert_weights [num_tokens * k] fp16
// Outputs:
//   expert_counts    [num_experts]      int32 — count per expert
//   expert_offsets   [num_experts + 1]  int32 — exclusive prefix sum
//   sorted_token_ids [num_tokens * k]   int32 — token ids grouped by expert
//   sorted_weights   [num_tokens * k]   fp16  — weights aligned with sorted ids
//
// One block per expert. Every block builds the whole expert histogram in LDS,
// so block e derives its own offset (pairs routed below e) and row-group base
// without a second launch or a grid-wide barrier. The in-expert order is the
// host loop's token-major pair order, which keeps the downstream reductions
// reproducible: threads own contiguous pair slices, and an exclusive scan of
// their match counts places each thread's writes in ascending pair order.
// Pairs naming no expert in [0, num_experts) are dropped, and the unused tail
// of sorted_token_ids is zeroed so fixed-size gathers stay in bounds.
// ---------------------------------------------------------------------------
static constexpr int kBucketBlock = 256;

__global__ void __launch_bounds__(kBucketBlock) bucket_tokens_kernel(
    const int32_t* __restrict__ expert_indices,
    const __half* __restrict__ expert_weights,
    int32_t* __restrict__ expert_counts,
    int32_t* __restrict__ expert_offsets,
    int32_t* __restrict__ sorted_token_ids,
    __half* __restrict__ sorted_weights,
    int32_t* __restrict__ pair_to_sorted,
    int32_t* __restrict__ row_groups,
    int32_t* __restrict__ row_group_count,
    uint32_t* __restrict__ fc1_queue_head,
    uint32_t* __restrict__ fc2_queue_head,
    int num_tokens,
    int k,
    int num_experts,
    int row_group_size) {
  extern __shared__ int32_t s_hist[];  // [num_experts]
  __shared__ int32_t s_scan[kBucketBlock];
  __shared__ int32_t s_below[kBucketBlock];
  __shared__ int32_t s_groups_below[kBucketBlock];

  const int e = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int total_pairs = num_tokens * k;
  for (int x = tid; x < num_experts; x += kBucketBlock) s_hist[x] = 0;
  __syncthreads();

  const int chunk = (total_pairs + kBucketBlock - 1) / kBucketBlock;
  const int lo = min(tid * chunk, total_pairs);
  const int hi = min(lo + chunk, total_pairs);
  int mine = 0;
  for (int i = lo; i < hi; ++i) {
    const int x = expert_indices[i];
    if (x >= 0 && x < num_experts) {
      atomicAdd(&s_hist[x], 1);
      mine += x == e;
    }
  }
  s_scan[tid] = mine;
  __syncthreads();

  const bool emit_groups =
      row_groups && row_group_count && fc1_queue_head && fc2_queue_head;
  int below = 0;
  int groups_below = 0;
  for (int x = tid; x < e; x += kBucketBlock) {
    const int c = s_hist[x];
    below += c;
    if (emit_groups) groups_below += (c + row_group_size - 1) / row_group_size;
  }
  s_below[tid] = below;
  s_groups_below[tid] = groups_below;
  __syncthreads();
  for (int off = kBucketBlock / 2; off > 0; off >>= 1) {
    if (tid < off) {
      s_below[tid] += s_below[tid + off];
      s_groups_below[tid] += s_groups_below[tid + off];
    }
    __syncthreads();
  }
  for (int off = 1; off < kBucketBlock; off <<= 1) {
    const int v = tid >= off ? s_scan[tid - off] : 0;
    __syncthreads();
    s_scan[tid] += v;
    __syncthreads();
  }

  const int offset = s_below[0];
  const int count = s_hist[e];
  int w = offset + s_scan[tid] - mine;
  for (int i = lo; i < hi && w < offset + s_scan[tid]; ++i) {
    if (expert_indices[i] == e) {
      sorted_token_ids[w] = i / k;
      sorted_weights[w] = expert_weights[i];
      if (pair_to_sorted) pair_to_sorted[i] = w;
      ++w;
    }
  }

  const bool last = e == num_experts - 1;
  if (tid == 0) {
    expert_counts[e] = count;
    expert_offsets[e] = offset;
    if (last) expert_offsets[num_experts] = offset + count;
  }
  if (last) {
    for (int i = offset + count + tid; i < total_pairs; i += kBucketBlock)
      sorted_token_ids[i] = 0;
  }

  // The ragged path additionally emits adaptive row groups and resets both
  // persistent work queues. Descriptors are
  // {expert,row_begin,row_count,reserved}; the ragged MatMul selects its
  // stage-specific task kind so FC1 and FC2 are not coupled here.
  if (emit_groups) {
    const int base = s_groups_below[0];
    const int groups = (count + row_group_size - 1) / row_group_size;
    for (int g = tid; g < groups; g += kBucketBlock) {
      int32_t* d = row_groups + 4 * (base + g);
      d[0] = e;
      d[1] = offset + g * row_group_size;
      d[2] = min(row_group_size, count - g * row_group_size);
      d[3] = 0;
    }
    if (last && tid == 0) *row_group_count = base + groups;
    if (e == 0 && tid == 0) {
      *fc1_queue_head = 0;
      *fc2_queue_head = 0;
    }
  }
}

// ===== Host launchers (extern "C") — pure kernel launches, no alloc/sync ====

extern "C" int hip_qmoe_topk_routing(
    void* stream,
    const void* router_probs,
    const void* router_weights,
    void* expert_indices,
    void* expert_weights,
    int64_t num_tokens,
    int64_t num_experts,
    int64_t k,
    int64_t normalize,
    int64_t element_size_bytes) {
  if (num_tokens <= 0) return 0;

  hipStream_t s = static_cast<hipStream_t>(stream);

  // Only fp16 (__half, element_size_bytes==2) is supported. All QMoE sub-
  // kernels assume fp16 I/O; the target models use fp16 for router logits,
  // expert weights, and activations throughout the MoE layer.
  if (element_size_bytes != 2) {
    fprintf(stderr,
            "[custom_kernels] hip_qmoe_topk_routing: only fp16 supported, "
            "got element_size %lld\n",
            (long long)element_size_bytes);
    return -1;
  }
  if (k > HIP_QMOE_MAX_TOP_K) {
    fprintf(stderr,
            "[custom_kernels] hip_qmoe_topk_routing: k=%lld > %d not "
            "supported\n",
            (long long)k, HIP_QMOE_MAX_TOP_K);
    return -1;
  }
  (void)hipGetLastError();
  if (num_experts <= 512 && k <= num_experts) {
    // One 32-lane group per token, up to 16 experts per lane. With
    // k > num_experts the argmax would pick padding lanes, whose indices lie
    // past num_experts; the block kernel keeps every index in range.
    const auto* probs = static_cast<const __half*>(router_probs);
    const auto* rw = static_cast<const __half*>(router_weights);
    auto* idx = static_cast<int32_t*>(expert_indices);
    auto* w = static_cast<__half*>(expert_weights);
    const int ne = static_cast<int>(num_experts), ik = static_cast<int>(k);
    const int nz = normalize ? 1 : 0;
    const dim3 grid(static_cast<unsigned>(num_tokens)), block(32);
    if (num_experts <= 32)
      hipLaunchKernelGGL(HIP_KERNEL_NAME(topk_routing_wave_kernel<1>), grid,
                         block, 0, s, probs, rw, idx, w, ne, ik, nz);
    else if (num_experts <= 64)
      hipLaunchKernelGGL(HIP_KERNEL_NAME(topk_routing_wave_kernel<2>), grid,
                         block, 0, s, probs, rw, idx, w, ne, ik, nz);
    else if (num_experts <= 128)
      hipLaunchKernelGGL(HIP_KERNEL_NAME(topk_routing_wave_kernel<4>), grid,
                         block, 0, s, probs, rw, idx, w, ne, ik, nz);
    else if (num_experts <= 256)
      hipLaunchKernelGGL(HIP_KERNEL_NAME(topk_routing_wave_kernel<8>), grid,
                         block, 0, s, probs, rw, idx, w, ne, ik, nz);
    else
      hipLaunchKernelGGL(HIP_KERNEL_NAME(topk_routing_wave_kernel<16>), grid,
                         block, 0, s, probs, rw, idx, w, ne, ik, nz);
  } else {
    // One block per token, kRoutingBlock threads cooperating over experts.
    // Dynamic shared memory holds num_experts fp32 exp values (no expert cap).
    const size_t shmem = static_cast<size_t>(num_experts) * sizeof(float);
    hipLaunchKernelGGL(topk_routing_kernel,
                       dim3(static_cast<unsigned>(num_tokens)),
                       dim3(kRoutingBlock), shmem, s,
                       static_cast<const __half*>(router_probs),
                       static_cast<const __half*>(router_weights),
                       static_cast<int32_t*>(expert_indices),
                       static_cast<__half*>(expert_weights), num_tokens,
                       num_experts, k, normalize);
  }

  hipError_t err = hipGetLastError();
  if (err != hipSuccess)
    fprintf(stderr, "[custom_kernels] hip_qmoe_topk_routing failed: %s\n",
            hipGetErrorString(err));
  return static_cast<int>(err);
}

extern "C" int hip_qmoe_sigmoid_bias_routing(
    void* stream,
    const void* logits,
    const void* correction_bias,
    void* expert_indices,
    void* expert_weights,
    int64_t num_tokens,
    int64_t num_experts,
    int64_t k,
    int64_t normalize,
    float scale,
    float norm_eps,
    int64_t element_size_bytes) {
  if (num_tokens <= 0) return 0;
  if (element_size_bytes != 2 || !logits || !correction_bias || k <= 0 ||
      k > HIP_QMOE_MAX_TOP_K || k > num_experts) {
    fprintf(stderr,
            "[custom_kernels] hip_qmoe_sigmoid_bias_routing: unsupported "
            "element_size=%lld k=%lld experts=%lld\n",
            (long long)element_size_bytes, (long long)k,
            (long long)num_experts);
    return -1;
  }
  hipStream_t s = static_cast<hipStream_t>(stream);
  const auto* lg = static_cast<const float*>(logits);
  const auto* cb = static_cast<const float*>(correction_bias);
  auto* idx = static_cast<int32_t*>(expert_indices);
  auto* w = static_cast<__half*>(expert_weights);
  (void)hipGetLastError();
  if (num_experts <= 256) {
    const dim3 grid(static_cast<unsigned>(num_tokens)), block(32);
    const int ne = static_cast<int>(num_experts), ik = static_cast<int>(k);
    const int nz = normalize ? 1 : 0;
    if (num_experts <= 32)
      hipLaunchKernelGGL(HIP_KERNEL_NAME(qmoe_sigmoid_bias_route_wave_kernel<1>),
                         grid, block, 0, s, lg, cb, idx, w, ne, ik, nz, scale,
                         norm_eps);
    else if (num_experts <= 64)
      hipLaunchKernelGGL(HIP_KERNEL_NAME(qmoe_sigmoid_bias_route_wave_kernel<2>),
                         grid, block, 0, s, lg, cb, idx, w, ne, ik, nz, scale,
                         norm_eps);
    else if (num_experts <= 128)
      hipLaunchKernelGGL(HIP_KERNEL_NAME(qmoe_sigmoid_bias_route_wave_kernel<4>),
                         grid, block, 0, s, lg, cb, idx, w, ne, ik, nz, scale,
                         norm_eps);
    else
      hipLaunchKernelGGL(HIP_KERNEL_NAME(qmoe_sigmoid_bias_route_wave_kernel<8>),
                         grid, block, 0, s, lg, cb, idx, w, ne, ik, nz, scale,
                         norm_eps);
  } else {
    // s_prob, s_sel and s_taken, one 4-byte slot per expert each.
    const size_t shmem = 3 * static_cast<size_t>(num_experts) * sizeof(float);
    hipLaunchKernelGGL(qmoe_sigmoid_bias_route_kernel,
                       dim3(static_cast<unsigned>(num_tokens)),
                       dim3(kRoutingBlock), shmem, s, lg, cb, idx, w,
                       num_tokens, num_experts, k, normalize, scale, norm_eps);
  }
  hipError_t err = hipGetLastError();
  if (err != hipSuccess)
    fprintf(stderr,
            "[custom_kernels] hip_qmoe_sigmoid_bias_routing failed: %s\n",
            hipGetErrorString(err));
  return static_cast<int>(err);
}

extern "C" int hip_moe_route(void* stream, const float* logits,
                             float* weights, int32_t* expert_ids,
                             int64_t row_count, int64_t expert_count,
                             int64_t selected_count, int gate,
                             float denominator_floor, int delayed_softmax,
                             float scale, int additive_floor,
                             const float* bias) {
  const bool softmax = gate == HIP_MOE_ROUTE_GATE_SOFTMAX;
  const bool sigmoid = gate == HIP_MOE_ROUTE_GATE_SIGMOID;
  if (row_count < 0 || row_count > INT32_MAX || expert_count <= 0 ||
      expert_count > HIP_MOE_ROUTE_MAX_EXPERTS || selected_count <= 0 ||
      selected_count > HIP_MOE_ROUTE_MAX_SELECTED ||
      selected_count > expert_count ||
      (!softmax && !sigmoid && gate != HIP_MOE_ROUTE_GATE_NONE) ||
      sigmoid != (bias != nullptr) ||
      !std::isfinite(denominator_floor) || denominator_floor < 0.0f ||
      !std::isfinite(scale) ||
      (delayed_softmax && (softmax || sigmoid || denominator_floor > 0.0f))) {
    fprintf(stderr, "[custom_kernels] hip_moe_route: invalid dimensions, "
                    "gate, floor or scale\n");
    return static_cast<int>(hipErrorInvalidValue);
  }
  if (row_count == 0) return static_cast<int>(hipSuccess);
  if (!logits || !weights || !expert_ids) {
    fprintf(stderr, "[custom_kernels] hip_moe_route: null tensor\n");
    return static_cast<int>(hipErrorInvalidValue);
  }
  const MoeRouteWeights weighting{denominator_floor, scale,
                                  additive_floor != 0, delayed_softmax != 0};
  const dim3 grid(static_cast<unsigned>(row_count)), block(32);
  const int ne = static_cast<int>(expert_count);
  const int ik = static_cast<int>(selected_count);
  hipStream_t s = static_cast<hipStream_t>(stream);
  (void)hipGetLastError();
  // The fewest experts a lane that hold every expert.
  const auto launch = [&](auto epl) {
    constexpr int kEpl = decltype(epl)::value;
    if (sigmoid)
      hipLaunchKernelGGL(HIP_KERNEL_NAME(moe_route_sigmoid_wave_kernel<kEpl>),
                         grid, block, 0, s, logits, bias, expert_ids, weights,
                         ne, ik, weighting);
    else if (softmax)
      hipLaunchKernelGGL(HIP_KERNEL_NAME(moe_route_wave_kernel<kEpl, true>),
                         grid, block, 0, s, logits, expert_ids, weights, ne,
                         ik, weighting);
    else
      hipLaunchKernelGGL(HIP_KERNEL_NAME(moe_route_wave_kernel<kEpl, false>),
                         grid, block, 0, s, logits, expert_ids, weights, ne,
                         ik, weighting);
  };
  if (expert_count <= 32)
    launch(std::integral_constant<int, 1>{});
  else if (expert_count <= 64)
    launch(std::integral_constant<int, 2>{});
  else if (expert_count <= 128)
    launch(std::integral_constant<int, 4>{});
  else if (expert_count <= 256)
    launch(std::integral_constant<int, 8>{});
  else
    launch(std::integral_constant<int, 16>{});
  const hipError_t err = hipGetLastError();
  if (err != hipSuccess)
    fprintf(stderr, "[custom_kernels] hip_moe_route failed: %s\n",
            hipGetErrorString(err));
  return static_cast<int>(err);
}

extern "C" int hip_qmoe_gather_tokens(
    void* stream,
    const void* input,
    void* gathered,
    const void* token_ids,
    int64_t width,
    int64_t count,
    int64_t element_size_bytes) {
  if (count <= 0 || width <= 0) return 0;

  hipStream_t s = static_cast<hipStream_t>(stream);
  int64_t total = count * width;
  int grid = static_cast<int>((total + kBlock - 1) / kBlock);

  // fp16 only — see hip_qmoe_topk_routing for rationale.
  if (element_size_bytes != 2) {
    fprintf(stderr,
            "[custom_kernels] hip_qmoe_gather_tokens: only fp16 supported, "
            "got element_size %lld\n",
            (long long)element_size_bytes);
    return -1;
  }

  (void)hipGetLastError();
  if (half_vec_width(width, input, gathered) == 8) {
    const int64_t vec_total = total / 8;
    hipLaunchKernelGGL(gather_tokens_kernel<8>,
                       dim3(static_cast<unsigned>((vec_total + kBlock - 1) /
                                                  kBlock)),
                       dim3(kBlock), 0, s, static_cast<const __half*>(input),
                       static_cast<__half*>(gathered),
                       static_cast<const int32_t*>(token_ids), width, count);
  } else {
    hipLaunchKernelGGL(gather_tokens_kernel<1>, dim3(grid), dim3(kBlock), 0, s,
                       static_cast<const __half*>(input),
                       static_cast<__half*>(gathered),
                       static_cast<const int32_t*>(token_ids), width, count);
  }

  hipError_t err = hipGetLastError();
  if (err != hipSuccess)
    fprintf(stderr, "[custom_kernels] hip_qmoe_gather_tokens failed: %s\n",
            hipGetErrorString(err));
  return static_cast<int>(err);
}

extern "C" int hip_qmoe_add_bias(
    void* stream,
    void* data,
    const void* bias,
    int64_t n,
    int64_t width,
    int64_t element_size_bytes) {
  if (n <= 0 || width <= 0 || !bias) return 0;

  hipStream_t s = static_cast<hipStream_t>(stream);
  int64_t total = n * width;
  int grid = static_cast<int>((total + kBlock - 1) / kBlock);

  // fp16 only — see hip_qmoe_topk_routing for rationale.
  if (element_size_bytes != 2) {
    fprintf(stderr,
            "[custom_kernels] hip_qmoe_add_bias: only fp16 supported, "
            "got element_size %lld\n",
            (long long)element_size_bytes);
    return -1;
  }

  hipLaunchKernelGGL(add_bias_kernel, dim3(grid), dim3(kBlock), 0, s,
                     static_cast<__half*>(data),
                     static_cast<const __half*>(bias), n, width);

  hipError_t err = hipGetLastError();
  if (err != hipSuccess)
    fprintf(stderr, "[custom_kernels] hip_qmoe_add_bias failed: %s\n",
            hipGetErrorString(err));
  return static_cast<int>(err);
}

extern "C" int hip_qmoe_swiglu(
    void* stream,
    const void* input,
    void* output,
    void* row_scale,
    int64_t n,
    int64_t inter_size,
    float alpha,
    float beta,
    float limit,
    int64_t element_size_bytes) {
  if (n <= 0 || inter_size <= 0) return 0;

  hipStream_t s = static_cast<hipStream_t>(stream);

  // fp16 only — see hip_qmoe_topk_routing for rationale.
  if (element_size_bytes != 2) {
    fprintf(stderr,
            "[custom_kernels] hip_qmoe_swiglu: only fp16 supported, "
            "got element_size %lld\n",
            (long long)element_size_bytes);
    return -1;
  }

  (void)hipGetLastError();
  // Four outputs per thread: a 16-byte load of interleaved gate/up pairs.
  // Rows keep that alignment since their strides are multiples of 16 / 8 bytes.
  const dim3 grid(static_cast<unsigned>(n));
  if (inter_size % 4 == 0 &&
      ((reinterpret_cast<uintptr_t>(input) & 15) |
       (reinterpret_cast<uintptr_t>(output) & 7)) == 0) {
    hipLaunchKernelGGL(swiglu_kernel<4>, grid, dim3(kSwigluBlock), 0, s,
                       static_cast<const __half*>(input),
                       static_cast<__half*>(output),
                       static_cast<float*>(row_scale), inter_size, alpha,
                       beta, limit);
  } else {
    hipLaunchKernelGGL(swiglu_kernel<1>, grid, dim3(kSwigluBlock), 0, s,
                       static_cast<const __half*>(input),
                       static_cast<__half*>(output),
                       static_cast<float*>(row_scale), inter_size, alpha,
                       beta, limit);
  }

  hipError_t err = hipGetLastError();
  if (err != hipSuccess)
    fprintf(stderr, "[custom_kernels] hip_qmoe_swiglu failed: %s\n",
            hipGetErrorString(err));
  return static_cast<int>(err);
}

extern "C" int hip_qmoe_geglu(
    void* stream,
    const void* input,
    void* output,
    int64_t n,
    int64_t inter_size,
    float /*alpha*/,
    float /*beta*/,
    float /*limit*/,
    int64_t element_size_bytes) {
  if (n <= 0 || inter_size <= 0) return 0;

  hipStream_t s = static_cast<hipStream_t>(stream);
  if (element_size_bytes != 2) {
    fprintf(stderr,
            "[custom_kernels] hip_qmoe_geglu: only fp16 supported, "
            "got element_size %lld\n",
            (long long)element_size_bytes);
    return -1;
  }

  (void)hipGetLastError();
  const dim3 grid(static_cast<unsigned>(n));
  if (inter_size % 4 == 0 &&
      ((reinterpret_cast<uintptr_t>(input) & 15) |
       (reinterpret_cast<uintptr_t>(output) & 7)) == 0) {
    hipLaunchKernelGGL(geglu_kernel<4>, grid, dim3(kSwigluBlock), 0, s,
                       static_cast<const __half*>(input),
                       static_cast<__half*>(output), inter_size);
  } else {
    hipLaunchKernelGGL(geglu_kernel<1>, grid, dim3(kSwigluBlock), 0, s,
                       static_cast<const __half*>(input),
                       static_cast<__half*>(output), inter_size);
  }

  hipError_t err = hipGetLastError();
  if (err != hipSuccess)
    fprintf(stderr, "[custom_kernels] hip_qmoe_geglu failed: %s\n",
            hipGetErrorString(err));
  return static_cast<int>(err);
}

extern "C" int hip_qmoe_scatter_add(
    void* stream,
    void* output,
    const void* expert_out,
    const void* token_ids,
    const void* weights,
    int64_t width,
    int64_t count,
    int64_t element_size_bytes) {
  if (count <= 0 || width <= 0) return 0;

  hipStream_t s = static_cast<hipStream_t>(stream);
  int64_t total = count * width;
  int grid = static_cast<int>((total + kBlock - 1) / kBlock);

  // fp16 only — see hip_qmoe_topk_routing for rationale.
  if (element_size_bytes != 2) {
    fprintf(stderr,
            "[custom_kernels] hip_qmoe_scatter_add: only fp16 supported, "
            "got element_size %lld\n",
            (long long)element_size_bytes);
    return -1;
  }

  hipLaunchKernelGGL(scatter_add_kernel, dim3(grid), dim3(kBlock), 0,
                     s, static_cast<__half*>(output),
                     static_cast<const __half*>(expert_out),
                     static_cast<const int32_t*>(token_ids),
                     static_cast<const __half*>(weights), width, count);

  hipError_t err = hipGetLastError();
  if (err != hipSuccess)
    fprintf(stderr, "[custom_kernels] hip_qmoe_scatter_add failed: %s\n",
            hipGetErrorString(err));
  return static_cast<int>(err);
}

extern "C" int hip_qmoe_bucket_tokens(
    void* stream,
    const void* expert_indices,
    const void* expert_weights,
    void* expert_counts,
    void* expert_offsets,
    void* sorted_token_ids,
    void* sorted_weights,
    int64_t num_tokens,
    int64_t num_experts,
    int64_t k,
    int64_t element_size_bytes) {
  if (num_tokens <= 0 || num_experts <= 0 || k <= 0) return 0;

  hipStream_t s = static_cast<hipStream_t>(stream);

  // fp16 only — see hip_qmoe_topk_routing for rationale.
  if (element_size_bytes != 2) {
    fprintf(stderr,
            "[custom_kernels] hip_qmoe_bucket_tokens: only fp16 supported, "
            "got element_size %lld\n",
            (long long)element_size_bytes);
    return -1;
  }

  // One block per expert, each holding a num_experts-entry LDS histogram.
  if (num_experts > 1024) {
    fprintf(stderr,
            "[custom_kernels] hip_qmoe_bucket_tokens: num_experts=%lld > 1024 "
            "not supported\n",
            (long long)num_experts);
    return -1;
  }
  (void)hipGetLastError();
  hipLaunchKernelGGL(bucket_tokens_kernel, dim3(static_cast<unsigned>(num_experts)),
                     dim3(kBucketBlock), num_experts * sizeof(int32_t), s,
                     static_cast<const int32_t*>(expert_indices),
                     static_cast<const __half*>(expert_weights),
                     static_cast<int32_t*>(expert_counts),
                     static_cast<int32_t*>(expert_offsets),
                     static_cast<int32_t*>(sorted_token_ids),
                     static_cast<__half*>(sorted_weights), nullptr, nullptr,
                     nullptr, nullptr, nullptr,
                     static_cast<int>(num_tokens), static_cast<int>(k),
                     static_cast<int>(num_experts), 0);

  hipError_t err = hipGetLastError();
  if (err != hipSuccess)
    fprintf(stderr, "[custom_kernels] hip_qmoe_bucket_tokens failed: %s\n",
            hipGetErrorString(err));
  return static_cast<int>(err);
}

extern "C" int hip_qmoe_bucket_tokens_ragged(
    void* stream,
    const void* expert_indices,
    const void* expert_weights,
    void* expert_counts,
    void* expert_offsets,
    void* sorted_token_ids,
    void* sorted_weights,
    void* pair_to_sorted,
    void* row_groups,
    void* row_group_count,
    void* fc1_queue_head,
    void* fc2_queue_head,
    int64_t num_tokens,
    int64_t num_experts,
    int64_t k,
    int64_t row_group_size,
    int64_t element_size_bytes) {
  if (!stream || !expert_indices || !expert_weights || !expert_counts ||
      !expert_offsets || !sorted_token_ids || !sorted_weights ||
      !pair_to_sorted || !row_groups || !row_group_count || !fc1_queue_head ||
      !fc2_queue_head) {
    fprintf(stderr,
            "[custom_kernels] hip_qmoe_bucket_tokens_ragged: null required "
            "argument\n");
    return -1;
  }
  if (num_tokens <= 0 || num_experts <= 0 || num_experts > 1024 || k <= 0 ||
      k > HIP_QMOE_MAX_TOP_K || row_group_size != 64 || element_size_bytes != 2) {
    fprintf(stderr,
            "[custom_kernels] hip_qmoe_bucket_tokens_ragged: invalid shape, "
            "dtype, or row_group_size\n");
    return -1;
  }

  hipStream_t s = static_cast<hipStream_t>(stream);
  (void)hipGetLastError();
  hipLaunchKernelGGL(
      bucket_tokens_kernel, dim3(static_cast<unsigned>(num_experts)),
      dim3(kBucketBlock), num_experts * sizeof(int32_t), s,
      static_cast<const int32_t*>(expert_indices),
      static_cast<const __half*>(expert_weights),
      static_cast<int32_t*>(expert_counts),
      static_cast<int32_t*>(expert_offsets),
      static_cast<int32_t*>(sorted_token_ids),
      static_cast<__half*>(sorted_weights),
      static_cast<int32_t*>(pair_to_sorted),
      static_cast<int32_t*>(row_groups),
      static_cast<int32_t*>(row_group_count),
      static_cast<uint32_t*>(fc1_queue_head),
      static_cast<uint32_t*>(fc2_queue_head), static_cast<int>(num_tokens),
      static_cast<int>(k), static_cast<int>(num_experts),
      static_cast<int>(row_group_size));

  hipError_t err = hipGetLastError();
  if (err != hipSuccess)
    fprintf(stderr, "[custom_kernels] hip_qmoe_bucket_tokens_ragged failed: %s\n",
            hipGetErrorString(err));
  return static_cast<int>(err);
}

// ---------------------------------------------------------------------------
// Device-side row tiles for the grouped expert GEMMs. Class c takes the
// experts with lo[c] < count <= hi[c] (hi[c] < 0: no upper bound) and cuts
// each into tiles of rows[c] rows, written as (expert, row0, rows) in
// ascending expert order. Classes may overlap, so one launch can tile the
// same experts at two heights for two GEMMs. Counts are staged in LDS, and
// thread c runs class c's serial scan so the classes scan concurrently.
// ---------------------------------------------------------------------------
static constexpr int kMaxRowTileClasses = HIP_QMOE_MAX_ROW_TILE_CLASSES;

struct RowTileClasses {
  int n;
  int lo[kMaxRowTileClasses];
  int hi[kMaxRowTileClasses];
  int rows[kMaxRowTileClasses];
  int32_t* tiles[kMaxRowTileClasses];
  int32_t* num[kMaxRowTileClasses];
};

__device__ __forceinline__ bool row_tile_class_has(const RowTileClasses& rc,
                                                   int cls, int count) {
  return count > rc.lo[cls] && (rc.hi[cls] < 0 || count <= rc.hi[cls]);
}

__global__ void qmoe_build_row_tiles_kernel(
    const int32_t* __restrict__ expert_counts, int num_experts,
    RowTileClasses rc) {
  extern __shared__ int32_t tile_base[];  // [rc.n][num_experts], then counts
  int32_t* counts = tile_base + rc.n * num_experts;
  for (int e = threadIdx.x; e < num_experts; e += blockDim.x) {
    const int c = expert_counts[e];
    counts[e] = c;
    for (int cls = 0; cls < rc.n; cls++)
      tile_base[cls * num_experts + e] =
          row_tile_class_has(rc, cls, c) ? (c + rc.rows[cls] - 1) / rc.rows[cls]
                                         : 0;
  }
  __syncthreads();
  if (static_cast<int>(threadIdx.x) < rc.n) {
    int32_t* base = tile_base + threadIdx.x * num_experts;
    int total = 0;
    for (int e = 0; e < num_experts; e++) {
      const int nt = base[e];
      base[e] = total;
      total += nt;
    }
    *rc.num[threadIdx.x] = total;
  }
  __syncthreads();
  for (int e = threadIdx.x; e < num_experts; e += blockDim.x) {
    const int c = counts[e];
    for (int cls = 0; cls < rc.n; cls++) {
      if (!row_tile_class_has(rc, cls, c)) continue;
      const int rows = rc.rows[cls];
      int32_t* out = rc.tiles[cls] + 3 * tile_base[cls * num_experts + e];
      for (int r0 = 0; r0 < c; r0 += rows, out += 3) {
        out[0] = e;
        out[1] = r0;
        out[2] = min(rows, c - r0);
      }
    }
  }
}

extern "C" int hip_qmoe_build_row_tile_classes(
    void* stream, const void* expert_counts, int64_t num_experts,
    int64_t num_classes, const int64_t* lo, const int64_t* hi,
    const int64_t* rows, void* const* tiles, void* num_tiles) {
  if (num_experts <= 0 || num_classes <= 0 ||
      num_classes > kMaxRowTileClasses || !lo || !hi || !rows || !tiles ||
      !num_tiles)
    return -1;
  RowTileClasses rc{};
  rc.n = static_cast<int>(num_classes);
  for (int c = 0; c < rc.n; c++) {
    if (lo[c] < 0 || rows[c] <= 0 || (hi[c] >= 0 && hi[c] <= lo[c]) ||
        !tiles[c])
      return -1;
    rc.lo[c] = static_cast<int>(lo[c]);
    rc.hi[c] = static_cast<int>(hi[c]);
    rc.rows[c] = static_cast<int>(rows[c]);
    rc.tiles[c] = static_cast<int32_t*>(tiles[c]);
    rc.num[c] = static_cast<int32_t*>(num_tiles) + c;
  }
  hipStream_t s = static_cast<hipStream_t>(stream);
  const size_t shmem =
      (num_classes + 1) * static_cast<size_t>(num_experts) * sizeof(int32_t);
  if (shmem > 65536) return -1;
  (void)hipGetLastError();
  hipLaunchKernelGGL(qmoe_build_row_tiles_kernel, dim3(1), dim3(kBlock), shmem,
                     s, static_cast<const int32_t*>(expert_counts),
                     static_cast<int>(num_experts), rc);
  hipError_t err = hipGetLastError();
  if (err != hipSuccess)
    fprintf(stderr,
            "[custom_kernels] hip_qmoe_build_row_tile_classes failed: %s\n",
            hipGetErrorString(err));
  return static_cast<int>(err);
}

// ===========================================================================
// Fused decode QMoE: three kernels (FC1 + activation, FC2, reduce).
// Directly gathers selected experts instead of materializing per-expert rows.
// No host-side expert loop or stream synchronization. Decode-only.
//
// Inner GEMV ported from matmul_nbits_gemv_kernel:
//   - Cooperative LDS preload of input/activation vector (one global read
//     per element, then BLOCK_SIZE threads share access)
//   - Vectorized loads of packed quantized weights
//   - Factored dequant: (dot - a_sum * zp) * scale  saves ~40% FLOPs
//   - Warp shuffle reduction across BLOCK_SIZE threads
//
// Grid: (N/TILE_N, k). Each block computes TILE_N output elements for one
// (slot) -- looking up the expert id from expert_indices[slot]. This gives
// (5760/8) * 4 = 2880 blocks for FC1 at gpt-oss decode -- 720x more
// parallelism than the per-(token, slot) layout my first attempt used.
//
// FP16 only. Packed weights and zero points match MatMulNBits conventions.
// ===========================================================================

template <bool GeGLU>
__device__ __forceinline__ float qmoe_decode_activation(
    float gate, float up, float alpha, float beta, float limit) {
  if constexpr (GeGLU) {
    // Match the general path's FP16 FC1 and activation boundaries.
    gate = static_cast<float>(__float2half(gate));
    up = static_cast<float>(__float2half(up));
    return static_cast<float>(__float2half(geglu_value(gate, up)));
  } else {
    const float g = fminf(gate, limit);
    const float u = fmaxf(fminf(up, limit), -limit);
    const float sig = 1.0f / (1.0f + expf(-alpha * g));
    return g * sig * (u + beta);
  }
}

template <bool GeGLU>
__device__ __forceinline__ float qmoe_decode_fc2_slot(float value, float weight) {
  if constexpr (GeGLU)
    return static_cast<float>(__float2half(value));
  else
    return weight * value;
}

// FC1 + gated activation: input [hidden] -> act_out [k, inter]. Per (slot,
// output-tile). Each block computes TILE_N gate/linear matmul outputs
// (TILE_N must be even), then pair-wise activation into TILE_N/2 act_out
// elements at indices [n_base/2 .. n_base/2 + TILE_N/2). Skips the
// separate qmoe_decode_swiglu_kernel launch and the [k, fusion_inter]
// fc1_out scratch round-trip. GeGLU preserves the general path's FP16
// boundaries; the default SwiGLU policy retains its existing FP32 arithmetic.
template <int BLOCK_SIZE, int TILE_N, bool GeGLU = false>
__global__ void qmoe_decode_fc1_kernel(
    const __half*  __restrict__ input,           // [hidden]
    const int32_t* __restrict__ expert_indices,  // [k]
    const uint8_t* __restrict__ fc1_w,           // [E, fusion_inter, hidden/2]
    const __half*  __restrict__ fc1_s,           // [E, fusion_inter, n_blk_in]
    const uint8_t* __restrict__ fc1_zp_packed,   // [E, fusion_inter, packed blocks] or null
    const __half*  __restrict__ fc1_b,           // [E, fusion_inter] or null
    float*         __restrict__ act_out,         // [k, inter]
    int hidden,
    int fusion_inter,
    int n_blk_in,
    int block_size, int bits,
    float swiglu_alpha,
    float swiglu_beta,
    float swiglu_limit) {
  const int n_base = blockIdx.x * TILE_N;
  const int slot   = blockIdx.y;
  const int tid    = threadIdx.x;
  const int E      = expert_indices[slot];

  // No LDS preload of the input vector: each input element is read exactly
  // once per block (threads stride through K-tiles uniquely), so an LDS
  // copy just adds a __syncthreads + duplicated traffic without
  // amortization. The 5760-byte input is shared across all 720 blocks of
  // this slot via L2/MALL cache instead.

  // Per-expert weight slice.
  const size_t  W_row_bytes = (static_cast<size_t>(hidden) * static_cast<size_t>(bits)) / 8;
  const uint8_t* W = fc1_w + static_cast<size_t>(E) * fusion_inter * W_row_bytes;
  const __half*  S = fc1_s + static_cast<size_t>(E) * fusion_inter * n_blk_in;
  const int      packed_zp_stride = (n_blk_in * bits + 7) / 8;
  const uint8_t* Z = fc1_zp_packed
                       ? fc1_zp_packed + static_cast<size_t>(E) * fusion_inter * packed_zp_stride
                       : nullptr;
  const __half*  Bv = fc1_b ? fc1_b + static_cast<size_t>(E) * fusion_inter : nullptr;

  const int bs_shift = __builtin_ctz(static_cast<unsigned>(block_size));

  float partial[TILE_N];
  #pragma unroll
  for (int t = 0; t < TILE_N; t++) partial[t] = 0.0f;

  // Pre-cache row pointers / scale rows for each output column in tile.
  const uint8_t* W_rows[TILE_N];
  const __half*  S_rows[TILE_N];
  const uint8_t* Z_rows[TILE_N];
  int            n_idx[TILE_N];
  #pragma unroll
  for (int t = 0; t < TILE_N; t++) {
    int n = n_base + t;
    int sn = (n < fusion_inter) ? n : 0;
    n_idx[t]  = sn;
    W_rows[t] = W + static_cast<size_t>(sn) * W_row_bytes;
    S_rows[t] = S + static_cast<size_t>(sn) * n_blk_in;
    Z_rows[t] = Z ? Z + static_cast<size_t>(sn) * packed_zp_stride : nullptr;
  }
  const bool has_zp = (Z != nullptr);

  // ---- Phase 1: 32-nibble (uint4 = 128-bit) main loop ----
  const int num_u128 = hidden / 32;
  for (int idx = tid; idx < num_u128; idx += BLOCK_SIZE) {
    const int k32 = idx * 32;

    float a_vals[32];
    float a_sum = 0.0f;
    #pragma unroll
    for (int i = 0; i < 32; i++) {
      a_vals[i] = static_cast<float>(input[k32 + i]);
      a_sum += a_vals[i];
    }
    const int   grp = k32 >> bs_shift;
    const float default_zp = bits == 2 ? 2.0f : 8.0f;

    uint4 b_pk_u4[TILE_N];
    uint2 b_pk_u2[TILE_N];
    float sv[TILE_N];
    #pragma unroll
    for (int t = 0; t < TILE_N; t++) {
      if (bits == 2)
        b_pk_u2[t] = *reinterpret_cast<const uint2 *>(&W_rows[t][idx * 8]);
      else
        b_pk_u4[t] = *reinterpret_cast<const uint4*>(&W_rows[t][idx * 16]);
      sv[t]   = static_cast<float>(S_rows[t][grp]);
    }

    #pragma unroll
    for (int t = 0; t < TILE_N; t++) {
      float dot = 0.0f;
      if (bits == 2) {
#pragma unroll
        for (int i = 0; i < 16; i++)
          dot = __fmaf_rn(a_vals[i],
                          static_cast<float>((b_pk_u2[t].x >> (i * 2)) & 0x3),
                          dot);
#pragma unroll
        for (int i = 0; i < 16; i++)
          dot = __fmaf_rn(a_vals[16 + i],
                          static_cast<float>((b_pk_u2[t].y >> (i * 2)) & 0x3),
                          dot);
      } else {
#pragma unroll
      for (int i = 0; i < 8; i++)
        dot = __fmaf_rn(a_vals[i],
                        static_cast<float>((b_pk_u4[t].x >> (i * 4)) & 0xF), dot);
      #pragma unroll
      for (int i = 0; i < 8; i++)
        dot = __fmaf_rn(a_vals[8 + i],
                        static_cast<float>((b_pk_u4[t].y >> (i * 4)) & 0xF), dot);
      #pragma unroll
      for (int i = 0; i < 8; i++)
        dot = __fmaf_rn(a_vals[16 + i],
                        static_cast<float>((b_pk_u4[t].z >> (i * 4)) & 0xF), dot);
      #pragma unroll
      for (int i = 0; i < 8; i++)
        dot = __fmaf_rn(a_vals[24 + i],
                        static_cast<float>((b_pk_u4[t].w >> (i * 4)) & 0xF), dot);

      }

      if (has_zp) {
        uint8_t zp_byte = Z_rows[t][(grp * bits) / 8];
        unsigned zp_shift = static_cast<unsigned>((grp * bits) & 7);
        float   zp = static_cast<float>(
                       (zp_byte >> zp_shift) &
                                      static_cast<uint8_t>((1u << bits) - 1u));
        partial[t] += (dot - a_sum * zp) * sv[t];
      } else {
        partial[t] += (dot - a_sum * default_zp) * sv[t];
      }
    }
  }

  // ---- Reduction: warp shuffle then LDS for cross-warp ----
  // After reduction we pair (gate, linear) outputs at indices (2*i, 2*i+1)
  // within the TILE_N matmul outputs and write the SwiGLU result directly to
  // act_out[slot, sw_base+i] where sw_base = n_base/2. This eliminates the
  // separate qmoe_decode_swiglu_kernel launch (saves 1 launch per layer).
  // Requires TILE_N to be even and n_base to be even (callers ensure both).
  // Wave size is 32 on RDNA and 64 on CDNA/MI350 (HIPDNN_WAVE_SIZE).
  // __shfl_down defaults to the full hardware-wave width, so warp_id / lane /
  // NUM_WARPS must all be expressed in terms of the real wave size to keep the
  // shuffle reduction from crossing wave boundaries.
  constexpr int WARP_SIZE = HIPDNN_WAVE_SIZE;
  const int warp_id = tid / WARP_SIZE;
  const int lane    = tid % WARP_SIZE;
  constexpr int NUM_WARPS = BLOCK_SIZE > WARP_SIZE ? BLOCK_SIZE / WARP_SIZE : 1;
  // When BLOCK_SIZE < WARP_SIZE (e.g. a 32-thread config on a 64-lane wave)
  // only the first BLOCK_SIZE lanes are active; cap the reduction span so we
  // never shuffle in an inactive lane.
  constexpr int RED_SPAN = BLOCK_SIZE < WARP_SIZE ? BLOCK_SIZE : WARP_SIZE;
  static_assert((TILE_N & 1) == 0, "TILE_N must be even for gate/up pairing");
  constexpr int TILE_OUT = TILE_N / 2;
  const int sw_base = n_base / 2;
  const int inter   = fusion_inter / 2;

  #pragma unroll
  for (int t = 0; t < TILE_N; t++) {
    for (int off = RED_SPAN >> 1; off > 0; off >>= 1)
      partial[t] += __shfl_down(partial[t], off);
  }

  if constexpr (BLOCK_SIZE <= WARP_SIZE) {
    if (lane == 0) {
      #pragma unroll
      for (int p = 0; p < TILE_OUT; p++) {
        int n_g = n_base + 2 * p;
        int n_l = n_g + 1;
        if (n_g < fusion_inter && n_l < fusion_inter) {
          float g = partial[2 * p];
          float l = partial[2 * p + 1];
          if (Bv) {
            g += static_cast<float>(Bv[n_g]);
            l += static_cast<float>(Bv[n_l]);
          }
          act_out[slot * inter + sw_base + p] = qmoe_decode_activation<GeGLU>(
              g, l, swiglu_alpha, swiglu_beta, swiglu_limit);
        }
      }
    }
  } else {
    __shared__ float warp_sums[TILE_N * NUM_WARPS];
    if (lane == 0) {
      #pragma unroll
      for (int t = 0; t < TILE_N; t++)
        warp_sums[t * NUM_WARPS + warp_id] = partial[t];
    }
    __syncthreads();
    if (warp_id == 0) {
      float reduced[TILE_N];
      #pragma unroll
      for (int t = 0; t < TILE_N; t++) {
        float v = (lane < NUM_WARPS) ? warp_sums[t * NUM_WARPS + lane] : 0.0f;
        for (int off = WARP_SIZE >> 1; off > 0; off >>= 1)
          v += __shfl_down(v, off);
        reduced[t] = v;
      }
      if (lane == 0) {
        #pragma unroll
        for (int p = 0; p < TILE_OUT; p++) {
          int n_g = n_base + 2 * p;
          int n_l = n_g + 1;
          if (n_g < fusion_inter && n_l < fusion_inter) {
            float g = reduced[2 * p];
            float l = reduced[2 * p + 1];
            if (Bv) {
              g += static_cast<float>(Bv[n_g]);
              l += static_cast<float>(Bv[n_l]);
            }
            act_out[slot * inter + sw_base + p] = qmoe_decode_activation<GeGLU>(
                g, l, swiglu_alpha, swiglu_beta, swiglu_limit);
          }
        }
      }
    }
  }
}

// FC2: act_out [k, inter] -> slot_buf [k, hidden]. SwiGLU pre-multiplies
// routing weights; GeGLU rounds to FP16 and defers weighting to its ordered
// reduction. Per (slot, output-tile).
template <int BLOCK_SIZE, int TILE_N, bool GeGLU = false>
__global__ void qmoe_decode_fc2_kernel(
    const float*   __restrict__ act_out,         // [k, inter]
    const int32_t* __restrict__ expert_indices,  // [k]
    const __half*  __restrict__ expert_weights,  // [k]
    const uint8_t* __restrict__ fc2_w,           // [E, hidden, inter/2]
    const __half*  __restrict__ fc2_s,           // [E, hidden, n_blk_mid]
    const uint8_t* __restrict__ fc2_zp_packed,   // [E, hidden, ceil(n_blk_mid/2)] or null
    const __half*  __restrict__ fc2_b,           // [E, hidden] or null
    float*         __restrict__ slot_buf,        // [k, hidden]
    int inter,
    int hidden,
    int n_blk_mid,
    int block_size, int bits) {
  const int n_base = blockIdx.x * TILE_N;
  const int slot   = blockIdx.y;
  const int tid    = threadIdx.x;
  const int E      = expert_indices[slot];
  const float wt   = static_cast<float>(expert_weights[slot]);

  // No LDS preload of the activation vector: each element is read once per
  // block (threads stride uniquely through K-tiles); LDS would just add a
  // __syncthreads + duplicated traffic. The 5760-byte slot activation is
  // shared across the (hidden/TILE_N) blocks of this slot via L2/MALL cache.
  const float* a_in = act_out + slot * inter;

  const size_t  W_row_bytes = (static_cast<size_t>(inter) * static_cast<size_t>(bits)) / 8;
  const uint8_t* W = fc2_w + static_cast<size_t>(E) * hidden * W_row_bytes;
  const __half*  S = fc2_s + static_cast<size_t>(E) * hidden * n_blk_mid;
  const int      packed_zp_stride = (n_blk_mid * bits + 7) / 8;
  const uint8_t* Z = fc2_zp_packed
                       ? fc2_zp_packed + static_cast<size_t>(E) * hidden * packed_zp_stride
                       : nullptr;
  const __half*  Bv = fc2_b ? fc2_b + static_cast<size_t>(E) * hidden : nullptr;

  const int bs_shift = __builtin_ctz(static_cast<unsigned>(block_size));

  float partial[TILE_N];
  #pragma unroll
  for (int t = 0; t < TILE_N; t++) partial[t] = 0.0f;

  const uint8_t* W_rows[TILE_N];
  const __half*  S_rows[TILE_N];
  const uint8_t* Z_rows[TILE_N];
  int            n_idx[TILE_N];
  #pragma unroll
  for (int t = 0; t < TILE_N; t++) {
    int n = n_base + t;
    int sn = (n < hidden) ? n : 0;
    n_idx[t]  = sn;
    W_rows[t] = W + static_cast<size_t>(sn) * W_row_bytes;
    S_rows[t] = S + static_cast<size_t>(sn) * n_blk_mid;
    Z_rows[t] = Z ? Z + static_cast<size_t>(sn) * packed_zp_stride : nullptr;
  }
  const bool has_zp = (Z != nullptr);

  const int num_u128 = inter / 32;
  for (int idx = tid; idx < num_u128; idx += BLOCK_SIZE) {
    const int k32 = idx * 32;

    float a_vals[32];
    float a_sum = 0.0f;
    #pragma unroll
    for (int i = 0; i < 32; i++) {
      a_vals[i] = static_cast<float>(a_in[k32 + i]);
      a_sum += a_vals[i];
    }
    const int   grp = k32 >> bs_shift;
    const float default_zp = bits == 2 ? 2.0f : 8.0f;

    uint4 b_pk_u4[TILE_N];
    uint2 b_pk_u2[TILE_N];
    float sv[TILE_N];
    #pragma unroll
    for (int t = 0; t < TILE_N; t++) {
      if (bits == 2)
        b_pk_u2[t] = *reinterpret_cast<const uint2 *>(&W_rows[t][idx * 8]);
      else
        b_pk_u4[t] = *reinterpret_cast<const uint4*>(&W_rows[t][idx * 16]);
      sv[t]   = static_cast<float>(S_rows[t][grp]);
    }

    #pragma unroll
    for (int t = 0; t < TILE_N; t++) {
      float dot = 0.0f;
      if (bits == 2) {
#pragma unroll
        for (int i = 0; i < 16; i++)
          dot = __fmaf_rn(a_vals[i],
                          static_cast<float>((b_pk_u2[t].x >> (i * 2)) & 0x3),
                          dot);
#pragma unroll
        for (int i = 0; i < 16; i++)
          dot = __fmaf_rn(a_vals[16 + i],
                          static_cast<float>((b_pk_u2[t].y >> (i * 2)) & 0x3),
                          dot);
      } else {
#pragma unroll
      for (int i = 0; i < 8; i++)
        dot = __fmaf_rn(a_vals[i],
                        static_cast<float>((b_pk_u4[t].x >> (i * 4)) & 0xF), dot);
      #pragma unroll
      for (int i = 0; i < 8; i++)
        dot = __fmaf_rn(a_vals[8 + i],
                        static_cast<float>((b_pk_u4[t].y >> (i * 4)) & 0xF), dot);
      #pragma unroll
      for (int i = 0; i < 8; i++)
        dot = __fmaf_rn(a_vals[16 + i],
                        static_cast<float>((b_pk_u4[t].z >> (i * 4)) & 0xF), dot);
      #pragma unroll
      for (int i = 0; i < 8; i++)
        dot = __fmaf_rn(a_vals[24 + i],
                        static_cast<float>((b_pk_u4[t].w >> (i * 4)) & 0xF), dot);

      }

      if (has_zp) {
        uint8_t zp_byte = Z_rows[t][(grp * bits) / 8];
        unsigned zp_shift = static_cast<unsigned>((grp * bits) & 7);
        float   zp = static_cast<float>(
                       (zp_byte >> zp_shift) &
                                      static_cast<uint8_t>((1u << bits) - 1u));
        partial[t] += (dot - a_sum * zp) * sv[t];
      } else {
        partial[t] += (dot - a_sum * default_zp) * sv[t];
      }
    }
  }

  // See the SwiGLU kernel above: express the warp geometry in terms of the real
  // hardware wave size (32 on RDNA, 64 on CDNA/MI350) and cap the shuffle span
  // so a sub-wave block never reduces across inactive lanes.
  constexpr int WARP_SIZE = HIPDNN_WAVE_SIZE;
  const int warp_id = tid / WARP_SIZE;
  const int lane    = tid % WARP_SIZE;
  constexpr int NUM_WARPS = BLOCK_SIZE > WARP_SIZE ? BLOCK_SIZE / WARP_SIZE : 1;
  constexpr int RED_SPAN = BLOCK_SIZE < WARP_SIZE ? BLOCK_SIZE : WARP_SIZE;

  #pragma unroll
  for (int t = 0; t < TILE_N; t++) {
    for (int off = RED_SPAN >> 1; off > 0; off >>= 1)
      partial[t] += __shfl_down(partial[t], off);
  }

  if constexpr (BLOCK_SIZE <= WARP_SIZE) {
    if (lane == 0) {
      #pragma unroll
      for (int t = 0; t < TILE_N; t++) {
        int n = n_base + t;
        if (n < hidden) {
          float v = partial[t];
          if (Bv) v += static_cast<float>(Bv[n]);
          slot_buf[slot * hidden + n] = qmoe_decode_fc2_slot<GeGLU>(v, wt);
        }
      }
    }
  } else {
    __shared__ float warp_sums[TILE_N * NUM_WARPS];
    if (lane == 0) {
      #pragma unroll
      for (int t = 0; t < TILE_N; t++)
        warp_sums[t * NUM_WARPS + warp_id] = partial[t];
    }
    __syncthreads();
    if (warp_id == 0) {
      #pragma unroll
      for (int t = 0; t < TILE_N; t++) {
        float v = (lane < NUM_WARPS) ? warp_sums[t * NUM_WARPS + lane] : 0.0f;
        for (int off = WARP_SIZE >> 1; off > 0; off >>= 1)
          v += __shfl_down(v, off);
        if (lane == 0) {
          int n = n_base + t;
          if (n < hidden) {
            if (Bv) v += static_cast<float>(Bv[n]);
            slot_buf[slot * hidden + n] = qmoe_decode_fc2_slot<GeGLU>(v, wt);
          }
        }
      }
    }
  }
}

// Reduce: output[n] = sum over slot of slot_buf[slot, n]. Pure sum.
__global__ void qmoe_decode_reduce_kernel(
    const float*  __restrict__ slot_buf,  // [tokens, k, hidden]
    __half*       __restrict__ output,    // [tokens, hidden]
    int hidden,
    int k) {
  int n = blockIdx.x * blockDim.x + threadIdx.x;
  if (n >= hidden) return;
  slot_buf += static_cast<size_t>(blockIdx.y) * k * hidden;
  output   += static_cast<size_t>(blockIdx.y) * hidden;
  float acc = 0.0f;
  #pragma unroll 4
  for (int s = 0; s < k; s++) {
    acc += slot_buf[s * hidden + n];
  }
  output[n] = static_cast<__half>(acc);
}

// ---------------------------------------------------------------------------
// Decode launchers. Hand-picked BLOCK_SIZE=256, TILE_N=8 (a strong default
// for matmul_nbits autotune at gpt-oss-20b shapes; can later wrap in a
// tiny per-shape autotune like matmul_nbits if needed).
// ---------------------------------------------------------------------------

// Candidate (BLOCK_SIZE, TILE_N) configs for the decode fc1/fc2 GEMV kernels.
// num_u128 = K/32 work units split across BLOCK_SIZE threads; TILE_N output
// columns per block (must be even for fc1 SwiGLU pairing). Used by the runtime
// dispatch below to pick a config per shape.
#define QMOE_CFG_LIST(X)                                                        \
  X(32, 4) \
  X(32, 8) \
  X(32, 16) X(64, 4) X(64, 8) X(64, 16) X(128, 4)            X(128, 8) X(128, 16) \
      X(256, 4) X(256, 8) X(256, 16)

template <int BS, int TN, bool GeGLU = false>
static hipError_t launch_qmoe_fc1(
    hipStream_t s, int k, int fusion_inter, const void* input,
    const void* expert_indices, const void* fc1_weights, const void* fc1_scales,
    const void* fc1_zero_points, const void* fc1_bias, void* act_out,
    int hidden_size, int n_blk_in, int block_size, int bits, float swiglu_alpha,
    float swiglu_beta, float swiglu_limit) {
  dim3 grid(static_cast<unsigned>((fusion_inter + TN - 1) / TN),
            static_cast<unsigned>(k));
  (void)hipGetLastError();
  hipLaunchKernelGGL(HIP_KERNEL_NAME(qmoe_decode_fc1_kernel<BS, TN, GeGLU>), grid,
                     dim3(BS), 0, s, static_cast<const __half*>(input),
                     static_cast<const int32_t*>(expert_indices),
                     static_cast<const uint8_t*>(fc1_weights),
                     static_cast<const __half*>(fc1_scales),
                     static_cast<const uint8_t*>(fc1_zero_points),
                     static_cast<const __half*>(fc1_bias),
                     static_cast<float*>(act_out), hidden_size, fusion_inter,
                     n_blk_in, block_size, bits, swiglu_alpha, swiglu_beta,
                     swiglu_limit);
  return hipGetLastError();
}

template <int BS, int TN, bool GeGLU = false>
static hipError_t launch_qmoe_fc2(
    hipStream_t s, int k, const void* act_out, const void* expert_indices,
    const void* expert_weights, const void* fc2_weights, const void* fc2_scales,
    const void* fc2_zero_points, const void* fc2_bias, void* slot_buf,
    int inter_size, int hidden_size, int n_blk_mid, int block_size, int bits) {
  dim3 grid(static_cast<unsigned>((hidden_size + TN - 1) / TN),
            static_cast<unsigned>(k));
  (void)hipGetLastError();
  hipLaunchKernelGGL(HIP_KERNEL_NAME(qmoe_decode_fc2_kernel<BS, TN, GeGLU>), grid,
                     dim3(BS), 0, s, static_cast<const float*>(act_out),
                     static_cast<const int32_t*>(expert_indices),
                     static_cast<const __half*>(expert_weights),
                     static_cast<const uint8_t*>(fc2_weights),
                     static_cast<const __half*>(fc2_scales),
                     static_cast<const uint8_t*>(fc2_zero_points),
                     static_cast<const __half*>(fc2_bias),
                     static_cast<float*>(slot_buf), inter_size, hidden_size,
                     n_blk_mid, block_size, bits);
  return hipGetLastError();
}

static hipError_t dispatch_qmoe_fc1(
    int bs, int tn, hipStream_t s, int k, int fusion_inter, const void* input,
    const void* expert_indices, const void* fc1_weights, const void* fc1_scales,
    const void* fc1_zero_points, const void* fc1_bias, void* act_out,
    int hidden_size, int n_blk_in, int block_size, int bits, float swiglu_alpha,
    float swiglu_beta, float swiglu_limit) {
#define X(B, T)                                                                \
  if (bs == (B) && tn == (T))                                                  \
    return launch_qmoe_fc1<B, T>(                                              \
        s, k, fusion_inter, input, expert_indices, fc1_weights, fc1_scales,    \
        fc1_zero_points, fc1_bias, act_out, hidden_size, n_blk_in, block_size, \
        bits, swiglu_alpha, swiglu_beta, swiglu_limit);
  QMOE_CFG_LIST(X)
#undef X
  return launch_qmoe_fc1<64, 8>(
      s, k, fusion_inter, input, expert_indices, fc1_weights, fc1_scales,
      fc1_zero_points, fc1_bias, act_out, hidden_size, n_blk_in, block_size,
      bits,
      swiglu_alpha, swiglu_beta, swiglu_limit);
}

static hipError_t dispatch_qmoe_fc2(
    int bs, int tn, hipStream_t s, int k, const void* act_out,
    const void* expert_indices, const void* expert_weights,
    const void* fc2_weights, const void* fc2_scales,
    const void* fc2_zero_points, const void* fc2_bias, void* slot_buf,
    int inter_size, int hidden_size, int n_blk_mid, int block_size, int bits) {
#define X(B, T)                                                                \
  if (bs == (B) && tn == (T))                                                  \
    return launch_qmoe_fc2<B, T>(\
        s, k, act_out, expert_indices,                expert_weights, fc2_weights, \
        fc2_scales,      fc2_zero_points, fc2_bias, slot_buf,          inter_size, \
        hidden_size, n_blk_mid,           block_size, bits);
  QMOE_CFG_LIST(X)
#undef X
  return launch_qmoe_fc2<64, 8>(s, k, act_out, expert_indices, expert_weights,
                                fc2_weights, fc2_scales, fc2_zero_points,
                                fc2_bias, slot_buf, inter_size, hidden_size,
                                n_blk_mid, block_size, bits);
}

// GeGLU slots hold FP16-rounded FC2 results in float storage. Sort the
// slots by expert ID, then round after every weighted contribution, exactly
// as qmoe_reduce_sorted_pairs_kernel does. Never pre-multiply the weight.
__global__ void qmoe_decode_geglu_reduce_kernel(
    const float* slots, const int32_t* ids, const __half* weights,
    __half* output, int hidden, int k) {
  __shared__ int order[HIP_QMOE_MAX_TOP_K];
  if (threadIdx.x < k) {
    const int slot = threadIdx.x;
    int rank = 0;
    for (int j = 0; j < k; ++j)
      rank += ids[j] < ids[slot] || (ids[j] == ids[slot] && j < slot);
    order[rank] = slot;
  }
  __syncthreads();
  const int n = blockIdx.x * blockDim.x + threadIdx.x;
  if (n >= hidden) return;
  __half acc = __float2half(0.0f);
  for (int j = 0; j < k; ++j) {
    const int slot = order[j];
    acc = __float2half(static_cast<float>(acc) +
                      static_cast<float>(weights[slot]) * slots[slot * hidden + n]);
  }
  output[n] = acc;
}

extern "C" int hip_qmoe_decode_geglu(
    void* stream, const void* input, const void* expert_indices,
    const void* expert_weights, const void* fc1_weights, const void* fc1_scales,
    const void* fc2_weights, const void* fc2_scales, void* slot_buf,
    void* act_out, void* output, int64_t hidden_size, int64_t inter_size,
    int64_t k, float /*alpha*/, float /*beta*/, float /*limit*/) {
  if (!hip_qmoe_decode_geglu_supports_shape(hidden_size, inter_size, k))
    return -1;
  // Offline-tuned on gfx1151 at H2816/I704, with changing expert sets.
  // Static launches are capture-friendly and do not synchronize the stream.
  hipStream_t s = static_cast<hipStream_t>(stream);
  hipError_t e = launch_qmoe_fc1<32, 4, true>(
      s, k, 2 * inter_size, input, expert_indices, fc1_weights,
      fc1_scales, nullptr, nullptr, act_out, hidden_size, hidden_size / 32,
      32, 4, 1.0f, 0.0f, 0.0f);
  if (e != hipSuccess) return static_cast<int>(e);
  e = launch_qmoe_fc2<32, 4, true>(
      s, k, act_out, expert_indices, expert_weights, fc2_weights,
      fc2_scales, nullptr, nullptr, slot_buf, inter_size, hidden_size,
      inter_size / 32, 32, 4);
  if (e != hipSuccess) return static_cast<int>(e);
  (void)hipGetLastError();
  hipLaunchKernelGGL(qmoe_decode_geglu_reduce_kernel,
      dim3((hidden_size + kBlock - 1) / kBlock), dim3(kBlock), 0, s,
      static_cast<const float*>(slot_buf), static_cast<const int32_t*>(expert_indices),
      static_cast<const __half*>(expert_weights), static_cast<__half*>(output),
      static_cast<int>(hidden_size), static_cast<int>(k));
  return static_cast<int>(hipGetLastError());
}

// Online per-shape autotune for the decode fc1/fc2 GEMV kernels. The optimal
// (BLOCK_SIZE, TILE_N) depends on K/32 (work units per block) and N (grid
// width): the hand-picked BS=64/TN=8 suits gpt-oss-20b (K=2880) but is slower
// than BS=32 on Qwen3.5 (K=2048/512, fewer work units → BS=64 leaves threads
// idle). A synthetic tight-loop benchmark mis-ranks TILE_N: it reuses one
// expert set across all timed iters (hot cache), while in steady state each
// layer reads cold weights, flipping the memory-bound ranking. So tune ONLINE
// — sample each candidate on real decode calls (true cache regime), accumulate
// GPU time, lock in the fastest after enough samples. Keyed by
// (N, K, block_size, has_zp); dims are model-static so one tuning window per
// shape. State/lock have process lifetime (kernels are stateless).
struct QmoeCfg {
  int bs;
  int tn;
};

static constexpr QmoeCfg kQmoeCfgs[] = {
#define X(B, T) {B, T},
    QMOE_CFG_LIST(X)
#undef X
};
static constexpr int kNumQmoeCfgs =
    static_cast<int>(sizeof(kQmoeCfgs) / sizeof(kQmoeCfgs[0]));
static constexpr int kQmoeDefaultCfg = 4;  // index of {64, 8}

// One round = one full sweep of all candidates (one sample each, round-robin,
// one per decode call). First kWarmupRounds sweeps are discarded (cold start);
// the next kSampleRounds accumulate; then best = min mean and done.
static constexpr int kQmoeWarmupRounds = 1;
static constexpr int kQmoeSampleRounds = 8;

struct QmoeTuneState {
  bool done = false;
  QmoeCfg best = kQmoeCfgs[kQmoeDefaultCfg];
  double ms[kNumQmoeCfgs] = {};
  int n[kNumQmoeCfgs] = {};
  int cursor = 0;
  int rounds = 0;
};

static std::unordered_map<uint64_t, QmoeTuneState> g_qmoe_fc1_state;
static std::unordered_map<uint64_t, QmoeTuneState> g_qmoe_fc2_state;
static std::mutex g_qmoe_tune_mutex;

static uint64_t qmoe_cfg_key(int n, int k, int bits, int block_size, bool has_zp) {
  return (static_cast<uint64_t>(static_cast<uint32_t>(n)) << 40) ^
         (static_cast<uint64_t>(static_cast<uint32_t>(k)) << 16) ^
         (static_cast<uint64_t>(static_cast<uint32_t>(block_size)) << 3) ^
         (static_cast<uint64_t>(static_cast<uint32_t>(bits)) << 1) ^
         (has_zp ? 1ull : 0ull);
}


// Pick the config for this call. While tuning, returns the candidate being
// sampled and sets *sample_idx >= 0 (caller times this launch and reports via
// qmoe_tune_record). Once done, returns best and *sample_idx = -1.
static QmoeCfg qmoe_tune_pick(
    std::unordered_map<uint64_t, QmoeTuneState>& states, uint64_t key,
    int* sample_idx) {
  std::lock_guard<std::mutex> lk(g_qmoe_tune_mutex);
  QmoeTuneState& st = states[key];
  if (st.done) {
    *sample_idx = -1;
    return st.best;
  }
  *sample_idx = st.cursor;
  return kQmoeCfgs[st.cursor];
}

// Record one measured sample (real-call GPU time) for the candidate at
// sample_idx, advance the round-robin cursor, and finalize once enough sample
// rounds have completed. Warmup rounds are discarded (cold-start noise).
static void qmoe_tune_record(
    std::unordered_map<uint64_t, QmoeTuneState>& states, uint64_t key,
    int sample_idx, float ms, const char* tag, int n, int kdim,
    int block_size) {
  std::lock_guard<std::mutex> lk(g_qmoe_tune_mutex);
  QmoeTuneState& st = states[key];
  if (st.done || sample_idx != st.cursor)
    return;  // stale sample (shape raced to done)
  if (st.rounds >= kQmoeWarmupRounds) {
    st.ms[sample_idx] += ms;
    st.n[sample_idx] += 1;
  }
  if (++st.cursor >= kNumQmoeCfgs) {
    st.cursor = 0;
    if (++st.rounds >= kQmoeWarmupRounds + kQmoeSampleRounds) {
      double best_mean = 1e30;
      int best = kQmoeDefaultCfg;
      for (int i = 0; i < kNumQmoeCfgs; i++) {
        if (st.n[i] == 0)
          continue;
        double mean = st.ms[i] / st.n[i];
        if (mean < best_mean) {
          best_mean = mean;
          best = i;
        }
      }
      st.best = kQmoeCfgs[best];
      st.done = true;
      CUSTOM_KERNELS_DEBUG_LOG(
          "[custom_kernels] qmoe %s online-autotune N=%d K=%d block=%d -> "
          "BS=%d TN=%d (%.1f us)\n",
          tag, n, kdim, block_size, st.best.bs, st.best.tn, best_mean * 1000.0);
    }
  }
}

extern "C" int hip_qmoe_decode_fused(
    void* stream,
    const void* input,
    const void* expert_indices,
    const void* expert_weights,
    const void* fc1_weights, const void* fc1_scales,
    const void* fc1_zero_points, const void* fc1_bias,
    const void* fc2_weights, const void* fc2_scales,
    const void* fc2_zero_points, const void* fc2_bias,
    void* slot_buf,
    void* act_out,
    void* output,
    int64_t hidden_size, int64_t inter_size,
    int64_t k, int64_t expert_weight_bits,
    int64_t block_size,
    float swiglu_alpha, float swiglu_beta, float swiglu_limit,
    int64_t element_size_bytes) {
  if (element_size_bytes != 2) {
    fprintf(stderr, "[custom_kernels] hip_qmoe_decode_fused: only fp16 "
                    "supported (got element_size %lld)\n",
            (long long)element_size_bytes);
    return -1;
  }
  if (expert_weight_bits != 2 && expert_weight_bits != 4) {
    fprintf(stderr,
            "[custom_kernels] hip_qmoe_decode_fused: bits must be 2 or 4\n");
    return -1;
  }
  if (block_size < 32 || (block_size & (block_size - 1)) != 0) {
    fprintf(stderr, "[custom_kernels] hip_qmoe_decode_fused: block_size must "
                    "be a power of two and at least 32 (got %lld)\n",
            (long long)block_size);
    return -1;
  }
  if (hidden_size <= 0 || inter_size <= 0 || k <= 0) {
    fprintf(stderr, "[custom_kernels] hip_qmoe_decode_fused: invalid sizes\n");
    return -1;
  }
  if ((hidden_size % 32) != 0 || (inter_size % 32) != 0) {
    fprintf(stderr, "[custom_kernels] hip_qmoe_decode_fused: requires "
                    "hidden_size %% 32 == 0 and inter_size %% 32 == 0 "
                    "(got %lld, %lld)\n",
            (long long)hidden_size, (long long)inter_size);
    return -1;
  }

  hipStream_t s = static_cast<hipStream_t>(stream);
  const int fusion_inter = static_cast<int>(2 * inter_size);
  const int n_blk_in  = static_cast<int>((hidden_size + block_size - 1) / block_size);
  const int n_blk_mid = static_cast<int>((inter_size  + block_size - 1) / block_size);

  // FC1 config: N=fusion_inter, K=hidden. Online per-shape autotune.
  int s1 = -1;
  const uint64_t key1 =
      qmoe_cfg_key(fusion_inter, static_cast<int>(hidden_size),
                   static_cast<int>(expert_weight_bits),
                   static_cast<int>(block_size), fc1_zero_points != nullptr);
  const QmoeCfg c1 = qmoe_tune_pick(g_qmoe_fc1_state, key1, &s1);

  // FC1 + SwiGLU fused: grid (fusion_inter/TN, k). Each block produces TN
  // matmul outputs internally and pair-wise SwiGLUs them down to TN/2
  // act_out elements. No dynamic LDS (input read straight from L2/MALL).
  // While s1 >= 0 the shape is still tuning: bracket this real launch with
  // events and feed its GPU time back to the online tuner.
  {
    hipEvent_t me0 = nullptr, me1 = nullptr;
    if (s1 >= 0) {
      hipEventCreate(&me0);
      hipEventCreate(&me1);
      hipEventRecord(me0, s);
    }
    hipError_t e = dispatch_qmoe_fc1(
        c1.bs, c1.tn, s, static_cast<int>(k), fusion_inter, input,
        expert_indices, fc1_weights, fc1_scales, fc1_zero_points, fc1_bias,
        act_out, static_cast<int>(hidden_size), n_blk_in,
        static_cast<int>(block_size), static_cast<int>(expert_weight_bits),
        swiglu_alpha, swiglu_beta, swiglu_limit);
    if (e != hipSuccess) {
      fprintf(stderr, "[custom_kernels] qmoe_decode_fc1 failed: %s\n",
              hipGetErrorString(e));
      return static_cast<int>(e);
    }
    if (s1 >= 0) {
      hipEventRecord(me1, s);
      hipEventSynchronize(me1);
      float ms = 0;
      hipEventElapsedTime(&ms, me0, me1);
      hipEventDestroy(me0);
      hipEventDestroy(me1);
      qmoe_tune_record(g_qmoe_fc1_state, key1, s1, ms, "fc1", fusion_inter,
                       static_cast<int>(hidden_size),
                       static_cast<int>(block_size));
    }
  }

  // FC2 config: N=hidden, K=inter. Online per-shape autotune.
  int s2 = -1;
  const uint64_t key2 =
      qmoe_cfg_key(static_cast<int>(hidden_size), static_cast<int>(inter_size),
                   static_cast<int>(expert_weight_bits),
                   static_cast<int>(block_size), fc2_zero_points != nullptr);
  const QmoeCfg c2 = qmoe_tune_pick(g_qmoe_fc2_state, key2, &s2);

  // FC2 + weighted write to slot_buf: grid (hidden/TN, k). No LDS preload.
  {
    hipEvent_t me0 = nullptr, me1 = nullptr;
    if (s2 >= 0) {
      hipEventCreate(&me0);
      hipEventCreate(&me1);
      hipEventRecord(me0, s);
    }
    hipError_t e = dispatch_qmoe_fc2(
        c2.bs, c2.tn, s, static_cast<int>(k), act_out, expert_indices,
        expert_weights, fc2_weights, fc2_scales, fc2_zero_points, fc2_bias,
        slot_buf, static_cast<int>(inter_size), static_cast<int>(hidden_size),
        n_blk_mid, static_cast<int>(block_size),
        static_cast<int>(expert_weight_bits));
    if (e != hipSuccess) {
      fprintf(stderr, "[custom_kernels] qmoe_decode_fc2 failed: %s\n",
              hipGetErrorString(e));
      return static_cast<int>(e);
    }
    if (s2 >= 0) {
      hipEventRecord(me1, s);
      hipEventSynchronize(me1);
      float ms = 0;
      hipEventElapsedTime(&ms, me0, me1);
      hipEventDestroy(me0);
      hipEventDestroy(me1);
      qmoe_tune_record(g_qmoe_fc2_state, key2, s2, ms, "fc2",
                       static_cast<int>(hidden_size),
                       static_cast<int>(inter_size),
                       static_cast<int>(block_size));
    }
  }

  // Reduce: grid (hidden/kBlock).
  {
    int grid = static_cast<int>((hidden_size + kBlock - 1) / kBlock);
    hipLaunchKernelGGL(qmoe_decode_reduce_kernel, dim3(grid), dim3(kBlock), 0, s,
                       static_cast<const float*>(slot_buf),
                       static_cast<__half*>(output),
                       static_cast<int>(hidden_size), static_cast<int>(k));
    hipError_t e = hipGetLastError();
    if (e != hipSuccess) {
      fprintf(stderr, "[custom_kernels] qmoe_decode_reduce failed: %s\n",
              hipGetErrorString(e));
      return static_cast<int>(e);
    }
  }

  return 0;
}

// ===========================================================================
// W4A8 dp4a decode path (env-gated via HIPDNN_EP_MATMUL_DP4A; wired in
// lib/Runtime/real/qmoe.cpp). Mirrors the fp fc1/fc2 decode kernels above but
// replaces the per-element int4->float dequant + fp32-FMA chain with the gfx11
// integer dot builtin v_dot4_i32_iu8 (__builtin_amdgcn_sudot4): 8 nibbles cost
// 2 sudot4 + a few mask ops instead of 8 float-converts + 8 fp32 FMAs (same
// idea + layout as matmul_nbits_gemv_dp4a_kernel).
//
// The activation is dynamically quantized to per-group int8 ONCE per decode
// (fc1: the shared [hidden] input; fc2: each of the k [inter] expert-slot
// activations) by qmoe_quant_act_i8_kernel, and reused across all output-tile
// blocks -- fusing the quant into the GEMV re-quantizes the activation in
// every block, a measured net loss (same finding as the matmul_nbits dp4a
// path). SwiGLU pairing (fc1) and the routing-weighted write (fc2) stay in
// fp32 exactly as the fp kernels; only the dot-product inner loop changes.
//
// Factored integer dequant (per group g, a[k] ~= a_scale[g] * aq[k], int8):
//   out = sum_k a[k]*(w[k]-zp)*scale[g]
//       = a_scale[g]*scale[g]*( dot_int(aq,w) - zp*sum(aq) )
// with dot_int / sum(aq) accumulated as int32 (sum via sudot4 vs 0x01010101).
// ===========================================================================

// Batched per-group int8 quant of activations, deinterleaved to match the
// weight nibble split (b & 0x0F0F0F0F = even lanes, (b>>4)&0x0F0F0F0F = odd).
// grid = (n_blk groups, rows); row r activation = A + r*row_len, quantized
// into a_qb + r*row_len (int8) with per-group scale a_scale[r*n_blk + grp].
// Requires row_len % 8 == 0 (guaranteed: block_size is a power of two >= 32).
// TIn is __half for the fc1 input and float for the fc2 slot activations.
template <int BLOCK_SIZE, typename TIn>
__global__ void qmoe_quant_act_i8_kernel(
    const TIn*    __restrict__ A,
    int8_t*       __restrict__ a_qb,
    float*        __restrict__ a_scale,
    int row_len, int block_size, int n_blk) {
  const int grp = blockIdx.x;
  const int row = blockIdx.y;
  const int tid = threadIdx.x;
  const int g0  = grp * block_size;
  const int g1  = min(g0 + block_size, row_len);
  const TIn* Arow = A + static_cast<size_t>(row) * row_len;
  int8_t*       qrow = a_qb + static_cast<size_t>(row) * row_len;

  float local_max = 0.0f;
  for (int k = g0 + tid; k < g1; k += BLOCK_SIZE)
    local_max = fmaxf(local_max, fabsf(static_cast<float>(Arow[k])));

  // Wave-portable (32 on RDNA, 64 on CDNA/MI350). RED_SPAN caps the shuffle to
  // the active lanes when BLOCK_SIZE is smaller than a hardware wave, and the
  // per-wave fan-in index uses tid / WARP_SIZE rather than a hard-coded /32.
  constexpr int WARP_SIZE = HIPDNN_WAVE_SIZE;
  constexpr int NUM_WARPS = BLOCK_SIZE > WARP_SIZE ? BLOCK_SIZE / WARP_SIZE : 1;
  constexpr int RED_SPAN = BLOCK_SIZE < WARP_SIZE ? BLOCK_SIZE : WARP_SIZE;
  for (int off = RED_SPAN >> 1; off > 0; off >>= 1)
    local_max = fmaxf(local_max, __shfl_down(local_max, off));
  __shared__ float smax[NUM_WARPS];
  if ((tid & (WARP_SIZE - 1)) == 0)
    smax[tid / WARP_SIZE] = local_max;
  __syncthreads();
  if (tid == 0) {
    float m = 0.0f;
#pragma unroll
    for (int i = 0; i < NUM_WARPS; i++)
      m = fmaxf(m, smax[i]);
    smax[0] = m;
  }
  __syncthreads();

  const float gmax      = smax[0];
  const float scale     = (gmax > 0.0f) ? (gmax * (1.0f / 127.0f)) : 1.0f;
  const float inv_scale = (gmax > 0.0f) ? (127.0f / gmax) : 0.0f;
  if (tid == 0)
    a_scale[static_cast<size_t>(row) * n_blk + grp] = scale;

  for (int k = g0 + tid; k < g1; k += BLOCK_SIZE) {
    int q = __float2int_rn(static_cast<float>(Arow[k]) * inv_scale);
    q = max(-127, min(127, q));
    const int c = k >> 3;
    const int p = k & 7;
    const int off = (p & 1) ? (c * 8 + 4 + (p >> 1)) : (c * 8 + (p >> 1));
    qrow[off] = static_cast<int8_t>(q);
  }
}

// FC1 + SwiGLU, dp4a. a_qb/a_scale are the quantized [hidden] input (shared
// across slots). Output/SwiGLU/reduction logic is identical to
// qmoe_decode_fc1_kernel; only the dot loop uses sudot4.
template <int BLOCK_SIZE, int TILE_N>
__global__ void qmoe_decode_fc1_dp4a_kernel(
    const int8_t*  __restrict__ a_qb,            // [hidden] deinterleaved int8
    const float*   __restrict__ a_scale,         // [n_blk_in]
    const int32_t* __restrict__ expert_indices,  // [k]
    const uint8_t* __restrict__ fc1_w,           // [E, fusion_inter, hidden/2]
    const __half*  __restrict__ fc1_s,           // [E, fusion_inter, n_blk_in]
    const uint8_t* __restrict__ fc1_zp_packed,   // [E, fusion_inter, ceil/2] or null
    const __half*  __restrict__ fc1_b,           // [E, fusion_inter] or null
    float*         __restrict__ act_out,         // [k, inter]
    int hidden, int fusion_inter, int n_blk_in, int block_size,
    float swiglu_alpha, float swiglu_beta, float swiglu_limit,
    int k_per_tok) {
  const int n_base = blockIdx.x * TILE_N;
  const int slot   = blockIdx.y;
  const int tid    = threadIdx.x;
  const int E      = expert_indices[slot];
  // Burst mode: slot = token * k_per_tok + j, each token has its own
  // quantized input row.
  const int tok    = slot / k_per_tok;
  a_qb    += static_cast<size_t>(tok) * hidden;
  a_scale += static_cast<size_t>(tok) * n_blk_in;

  const size_t   W_row_bytes = static_cast<size_t>(hidden) / 2;
  const uint8_t* W = fc1_w + static_cast<size_t>(E) * fusion_inter * W_row_bytes;
  const __half*  S = fc1_s + static_cast<size_t>(E) * fusion_inter * n_blk_in;
  const int      packed_zp_stride = (n_blk_in + 1) / 2;
  const uint8_t* Z = fc1_zp_packed
                       ? fc1_zp_packed + static_cast<size_t>(E) * fusion_inter * packed_zp_stride
                       : nullptr;
  const __half*  Bv = fc1_b ? fc1_b + static_cast<size_t>(E) * fusion_inter : nullptr;
  const int bs_shift = __builtin_ctz(static_cast<unsigned>(block_size));

  float partial[TILE_N];
#pragma unroll
  for (int t = 0; t < TILE_N; t++) partial[t] = 0.0f;

  const uint8_t* W_rows[TILE_N];
  const __half*  S_rows[TILE_N];
  const uint8_t* Z_rows[TILE_N];
#pragma unroll
  for (int t = 0; t < TILE_N; t++) {
    int n  = n_base + t;
    int sn = (n < fusion_inter) ? n : 0;
    W_rows[t] = W + static_cast<size_t>(sn) * W_row_bytes;
    S_rows[t] = S + static_cast<size_t>(sn) * n_blk_in;
    Z_rows[t] = Z ? Z + static_cast<size_t>(sn) * packed_zp_stride : nullptr;
  }
  const bool has_zp = (Z != nullptr);

  const int num_u128 = hidden / 32;
  for (int idx = tid; idx < num_u128; idx += BLOCK_SIZE) {
    const int   k32  = idx * 32;
    const int   grp  = k32 >> bs_shift;
    const float a_sc = a_scale[grp];

    const int8_t* aq = a_qb + static_cast<size_t>(idx) * 32;
    int a_lo[4], a_hi[4];
#pragma unroll
    for (int j = 0; j < 4; j++) {
      a_lo[j] = *reinterpret_cast<const int*>(aq + j * 8);
      a_hi[j] = *reinterpret_cast<const int*>(aq + j * 8 + 4);
    }
    int a_sum_q = 0;
#pragma unroll
    for (int j = 0; j < 4; j++) {
      a_sum_q = hipdnn_sudot4(a_lo[j], 0x01010101, a_sum_q);
      a_sum_q = hipdnn_sudot4(a_hi[j], 0x01010101, a_sum_q);
    }

#pragma unroll
    for (int t = 0; t < TILE_N; t++) {
      uint4 b = *reinterpret_cast<const uint4*>(&W_rows[t][idx * 16]);
      const unsigned comp[4] = {b.x, b.y, b.z, b.w};
      int dot = 0;
#pragma unroll
      for (int j = 0; j < 4; j++) {
        const int lo_w = static_cast<int>(comp[j] & 0x0F0F0F0Fu);
        const int hi_w = static_cast<int>((comp[j] >> 4) & 0x0F0F0F0Fu);
        dot = hipdnn_sudot4(a_lo[j], lo_w, dot);
        dot = hipdnn_sudot4(a_hi[j], hi_w, dot);
      }
      const float sv = static_cast<float>(S_rows[t][grp]);
      int zv = 8;
      if (has_zp) {
        uint8_t zp_byte = Z_rows[t][grp >> 1];
        zv = static_cast<int>((grp & 1) ? (zp_byte >> 4) : (zp_byte & 0x0F));
      }
      partial[t] += a_sc * sv * static_cast<float>(dot - a_sum_q * zv);
    }
  }

  // Wave-portable warp geometry (32 on RDNA, 64 on CDNA/MI350); see the fp16
  // SwiGLU kernel above for the RED_SPAN / NUM_WARPS rationale.
  constexpr int WARP_SIZE = HIPDNN_WAVE_SIZE;
  const int warp_id = tid / WARP_SIZE;
  const int lane    = tid % WARP_SIZE;
  constexpr int NUM_WARPS = BLOCK_SIZE > WARP_SIZE ? BLOCK_SIZE / WARP_SIZE : 1;
  constexpr int RED_SPAN = BLOCK_SIZE < WARP_SIZE ? BLOCK_SIZE : WARP_SIZE;
  static_assert((TILE_N & 1) == 0, "TILE_N must be even for SwiGLU pairing");
  constexpr int TILE_OUT = TILE_N / 2;
  const int sw_base = n_base / 2;
  const int inter   = fusion_inter / 2;

#pragma unroll
  for (int t = 0; t < TILE_N; t++) {
    for (int off = RED_SPAN >> 1; off > 0; off >>= 1)
      partial[t] += __shfl_down(partial[t], off);
  }

  if constexpr (BLOCK_SIZE <= WARP_SIZE) {
    if (lane == 0) {
#pragma unroll
      for (int p = 0; p < TILE_OUT; p++) {
        int n_g = n_base + 2 * p;
        int n_l = n_g + 1;
        if (n_g < fusion_inter && n_l < fusion_inter) {
          float g = partial[2 * p];
          float l = partial[2 * p + 1];
          if (Bv) { g += static_cast<float>(Bv[n_g]); l += static_cast<float>(Bv[n_l]); }
          float G = fminf(g, swiglu_limit);
          float L = fmaxf(fminf(l, swiglu_limit), -swiglu_limit);
          float sig = 1.0f / (1.0f + expf(-swiglu_alpha * G));
          act_out[slot * inter + sw_base + p] = G * sig * (L + swiglu_beta);
        }
      }
    }
  } else {
    __shared__ float warp_sums[TILE_N * NUM_WARPS];
    if (lane == 0) {
#pragma unroll
      for (int t = 0; t < TILE_N; t++)
        warp_sums[t * NUM_WARPS + warp_id] = partial[t];
    }
    __syncthreads();
    if (warp_id == 0) {
      float reduced[TILE_N];
#pragma unroll
      for (int t = 0; t < TILE_N; t++) {
        float v = (lane < NUM_WARPS) ? warp_sums[t * NUM_WARPS + lane] : 0.0f;
        for (int off = WARP_SIZE >> 1; off > 0; off >>= 1)
          v += __shfl_down(v, off);
        reduced[t] = v;
      }
      if (lane == 0) {
#pragma unroll
        for (int p = 0; p < TILE_OUT; p++) {
          int n_g = n_base + 2 * p;
          int n_l = n_g + 1;
          if (n_g < fusion_inter && n_l < fusion_inter) {
            float g = reduced[2 * p];
            float l = reduced[2 * p + 1];
            if (Bv) { g += static_cast<float>(Bv[n_g]); l += static_cast<float>(Bv[n_l]); }
            float G = fminf(g, swiglu_limit);
            float L = fmaxf(fminf(l, swiglu_limit), -swiglu_limit);
            float sig = 1.0f / (1.0f + expf(-swiglu_alpha * G));
            act_out[slot * inter + sw_base + p] = G * sig * (L + swiglu_beta);
          }
        }
      }
    }
  }
}

// One lane's share of a dp4a row dot product at block_size 32: groups
// u0 .. u0+G-1, then the same run `stride` groups on, and so on. A run's
// weights are one G*16-byte load sequence and its G scales one vector load.
// W/S/Z point at the weight row, aq/as at the quantized activation row.
template <int G>
__device__ __forceinline__ float qmoe_dp4a_row_lane(
    const uint8_t* __restrict__ W, const __half* __restrict__ S,
    const uint8_t* __restrict__ Z, const int8_t* __restrict__ aq,
    const float* __restrict__ as, int u0, int stride, int num_u) {
  static_assert(G == 4 || G == 8, "G scales load as one vector");
  float part = 0.0f;
  for (; u0 < num_u; u0 += stride) {
    uint4 w[G];
#pragma unroll
    for (int g = 0; g < G; g++)
      w[g] = *reinterpret_cast<const uint4*>(W + static_cast<size_t>(u0 + g) * 16);
    __half sv[G];
    float asc[G];
    if constexpr (G == 8) {
      const uint4 sraw = *reinterpret_cast<const uint4*>(S + u0);
      __builtin_memcpy(sv, &sraw, sizeof(sraw));
      const float4 a0 = *reinterpret_cast<const float4*>(as + u0);
      const float4 a1 = *reinterpret_cast<const float4*>(as + u0 + 4);
      asc[0] = a0.x; asc[1] = a0.y; asc[2] = a0.z; asc[3] = a0.w;
      asc[4] = a1.x; asc[5] = a1.y; asc[6] = a1.z; asc[7] = a1.w;
    } else {
      const uint2 sraw = *reinterpret_cast<const uint2*>(S + u0);
      __builtin_memcpy(sv, &sraw, sizeof(sraw));
      const float4 araw = *reinterpret_cast<const float4*>(as + u0);
      asc[0] = araw.x; asc[1] = araw.y; asc[2] = araw.z; asc[3] = araw.w;
    }
#pragma unroll
    for (int g = 0; g < G; g++) {
      const int u = u0 + g;
      const int4* ap = reinterpret_cast<const int4*>(aq + static_cast<size_t>(u) * 32);
      const int4 x0 = ap[0], x1 = ap[1];
      const int a_lo[4] = {x0.x, x0.z, x1.x, x1.z};
      const int a_hi[4] = {x0.y, x0.w, x1.y, x1.w};
      const unsigned comp[4] = {w[g].x, w[g].y, w[g].z, w[g].w};
      int a_sum = 0, dot = 0;
#pragma unroll
      for (int j = 0; j < 4; j++) {
        a_sum = hipdnn_sudot4(a_lo[j], 0x01010101, a_sum);
        a_sum = hipdnn_sudot4(a_hi[j], 0x01010101, a_sum);
        dot = hipdnn_sudot4(a_lo[j], static_cast<int>(comp[j] & 0x0F0F0F0Fu), dot);
        dot = hipdnn_sudot4(a_hi[j], static_cast<int>((comp[j] >> 4) & 0x0F0F0F0Fu), dot);
      }
      int zv = 8;
      if (Z) {
        const uint8_t zb = Z[u >> 1];
        zv = static_cast<int>((u & 1) ? (zb >> 4) : (zb & 0x0F));
      }
      part += asc[g] * static_cast<float>(sv[g]) * static_cast<float>(dot - a_sum * zv);
    }
  }
  return part;
}

// FC1 + SwiGLU, dp4a, row-major lanes: kFc1RowLanes lanes share one weight
// row and each walks runs of G consecutive groups (qmoe_dp4a_row_lane). The
// column-major kernel above spreads a row's groups over the whole block and
// issues a 2-byte scale load per row per lane; on cold weights those small
// loads and the cross-wave reduction hold it well below the weight-only
// bandwidth. Requires block_size == 32 and hidden % (32 * G) == 0. The gate
// row 2p and linear row 2p+1 are adjacent lane groups of one wave, so SwiGLU
// pairs them with a shuffle.
//
// With mid_counters, the kernel also quantizes the slot activations for FC2,
// replacing a qmoe_quant_act_i8_kernel launch with the same bytes. A 32-wide
// group of activations spans several blocks; each block counts itself in on
// the group's counter after its writes, and the last one quantizes the group
// and puts the counter back to zero for the next call.
constexpr int kFc1RowLanes = 16;

template <int BS, int G>
__global__ void __launch_bounds__(BS) qmoe_decode_fc1_dp4a_rows_kernel(
    const int8_t*  __restrict__ a_qb,            // [T, hidden] deinterleaved int8
    const float*   __restrict__ a_scale,         // [T, n_blk_in]
    const int32_t* __restrict__ expert_indices,  // [T*k]
    const uint8_t* __restrict__ fc1_w,           // [E, fusion_inter, hidden/2]
    const __half*  __restrict__ fc1_s,           // [E, fusion_inter, n_blk_in]
    const uint8_t* __restrict__ fc1_zp_packed,   // [E, fusion_inter, ceil/2] or null
    const __half*  __restrict__ fc1_b,           // [E, fusion_inter] or null
    float*         __restrict__ act_out,         // [T*k, inter]
    int8_t*        __restrict__ a_qb_mid,        // [T*k, inter] or null
    float*         __restrict__ a_scale_mid,     // [T*k, inter / 32] or null
    uint32_t*      __restrict__ mid_counters,    // [T*k, inter / 32] or null
    int hidden, int fusion_inter, int n_blk_in,
    float swiglu_alpha, float swiglu_beta, float swiglu_limit,
    int k_per_tok) {
  constexpr int TPR = kFc1RowLanes;
  constexpr int RPB = BS / TPR;
  static_assert(BS % (2 * TPR) == 0, "gate/linear rows share a wave");
  static_assert(32 % (RPB / 2) == 0, "a block's outputs stay in one group");
  const int slot = blockIdx.y;
  const int tid = threadIdx.x;
  const int r = tid / TPR;
  const int l = tid % TPR;
  const int n = blockIdx.x * RPB + r;
  const int E = expert_indices[slot];
  const int tok = slot / k_per_tok;
  a_qb += static_cast<size_t>(tok) * hidden;
  a_scale += static_cast<size_t>(tok) * n_blk_in;

  const int sn = n < fusion_inter ? n : 0;
  const size_t row = static_cast<size_t>(E) * fusion_inter + sn;
  const uint8_t* Wr = fc1_w + row * (static_cast<size_t>(hidden) / 2);
  const __half*  Sr = fc1_s + row * n_blk_in;
  const uint8_t* Zr = fc1_zp_packed
                          ? fc1_zp_packed + row * ((n_blk_in + 1) / 2)
                          : nullptr;

  float part = qmoe_dp4a_row_lane<G>(Wr, Sr, Zr, a_qb, a_scale, l * G,
                                     TPR * G, hidden / 32);
#pragma unroll
  for (int off = TPR >> 1; off > 0; off >>= 1)
    part += __shfl_down(part, off, TPR);
  const float lin = __shfl_down(part, TPR);
  if (l == 0 && (r & 1) == 0 && n + 1 < fusion_inter) {
    float g = part, lv = lin;
    if (fc1_b) {
      const __half* Bv = fc1_b + static_cast<size_t>(E) * fusion_inter;
      g += static_cast<float>(Bv[n]);
      lv += static_cast<float>(Bv[n + 1]);
    }
    act_out[static_cast<size_t>(slot) * (fusion_inter / 2) + n / 2] =
        swiglu_value(g, lv, swiglu_alpha, swiglu_beta, swiglu_limit);
  }
  if (!mid_counters)
    return;

  constexpr int kBlocksPerGroup = 32 / (RPB / 2);
  const int inter = fusion_inter / 2;
  const int n_blk_mid = inter / 32;
  const int grp = blockIdx.x / kBlocksPerGroup;
  __shared__ bool last;
  __threadfence();
  __syncthreads();
  if (tid == 0) {
    uint32_t* cnt = mid_counters + static_cast<size_t>(slot) * n_blk_mid + grp;
    last = __hip_atomic_fetch_add(cnt, 1u, __ATOMIC_ACQ_REL,
                                  __HIP_MEMORY_SCOPE_AGENT) ==
           kBlocksPerGroup - 1;
    if (last)
      __hip_atomic_store(cnt, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
  }
  __syncthreads();
  if (!last || tid >= 32)
    return;
  // Agent-scope loads read the other blocks' outputs from L2.
  const int e = grp * 32 + tid;
  const float v = __hip_atomic_load(
      act_out + static_cast<size_t>(slot) * inter + e, __ATOMIC_RELAXED,
      __HIP_MEMORY_SCOPE_AGENT);
  float gmax = fabsf(v);
#pragma unroll
  for (int off = 16; off > 0; off >>= 1)
    gmax = fmaxf(gmax, __shfl_xor(gmax, off, 32));
  const float scale = gmax > 0.0f ? gmax * (1.0f / 127.0f) : 1.0f;
  const float inv_scale = gmax > 0.0f ? 127.0f / gmax : 0.0f;
  int q = __float2int_rn(v * inv_scale);
  q = max(-127, min(127, q));
  const int c = e >> 3;
  const int p = e & 7;
  const int off = (p & 1) ? (c * 8 + 4 + (p >> 1)) : (c * 8 + (p >> 1));
  a_qb_mid[static_cast<size_t>(slot) * inter + off] = static_cast<int8_t>(q);
  if (tid == 0)
    a_scale_mid[static_cast<size_t>(slot) * n_blk_mid + grp] = scale;
}

// FC2, dp4a. a_qb/a_scale are the quantized [k, inter] slot activations
// (per-slot). Weighted write to slot_buf is identical to qmoe_decode_fc2_kernel.
template <int BLOCK_SIZE, int TILE_N>
__global__ void qmoe_decode_fc2_dp4a_kernel(
    const int8_t*  __restrict__ a_qb,            // [k, inter] deinterleaved int8
    const float*   __restrict__ a_scale,         // [k, n_blk_mid]
    const int32_t* __restrict__ expert_indices,  // [k]
    const __half*  __restrict__ expert_weights,  // [k]
    const uint8_t* __restrict__ fc2_w,           // [E, hidden, inter/2]
    const __half*  __restrict__ fc2_s,           // [E, hidden, n_blk_mid]
    const uint8_t* __restrict__ fc2_zp_packed,   // [E, hidden, ceil/2] or null
    const __half*  __restrict__ fc2_b,           // [E, hidden] or null
    float*         __restrict__ slot_buf,        // [k, hidden]
    int inter, int hidden, int n_blk_mid, int block_size) {
  const int n_base = blockIdx.x * TILE_N;
  const int slot   = blockIdx.y;
  const int tid    = threadIdx.x;
  const int E      = expert_indices[slot];
  const float wt   = static_cast<float>(expert_weights[slot]);

  const int8_t* aq_slot = a_qb + static_cast<size_t>(slot) * inter;
  const float*  as_slot = a_scale + static_cast<size_t>(slot) * n_blk_mid;

  const size_t   W_row_bytes = static_cast<size_t>(inter) / 2;
  const uint8_t* W = fc2_w + static_cast<size_t>(E) * hidden * W_row_bytes;
  const __half*  S = fc2_s + static_cast<size_t>(E) * hidden * n_blk_mid;
  const int      packed_zp_stride = (n_blk_mid + 1) / 2;
  const uint8_t* Z = fc2_zp_packed
                       ? fc2_zp_packed + static_cast<size_t>(E) * hidden * packed_zp_stride
                       : nullptr;
  const __half*  Bv = fc2_b ? fc2_b + static_cast<size_t>(E) * hidden : nullptr;
  const int bs_shift = __builtin_ctz(static_cast<unsigned>(block_size));

  float partial[TILE_N];
#pragma unroll
  for (int t = 0; t < TILE_N; t++) partial[t] = 0.0f;

  const uint8_t* W_rows[TILE_N];
  const __half*  S_rows[TILE_N];
  const uint8_t* Z_rows[TILE_N];
#pragma unroll
  for (int t = 0; t < TILE_N; t++) {
    int n  = n_base + t;
    int sn = (n < hidden) ? n : 0;
    W_rows[t] = W + static_cast<size_t>(sn) * W_row_bytes;
    S_rows[t] = S + static_cast<size_t>(sn) * n_blk_mid;
    Z_rows[t] = Z ? Z + static_cast<size_t>(sn) * packed_zp_stride : nullptr;
  }
  const bool has_zp = (Z != nullptr);

  const int num_u128 = inter / 32;
  for (int idx = tid; idx < num_u128; idx += BLOCK_SIZE) {
    const int   k32  = idx * 32;
    const int   grp  = k32 >> bs_shift;
    const float a_sc = as_slot[grp];

    const int8_t* aq = aq_slot + static_cast<size_t>(idx) * 32;
    int a_lo[4], a_hi[4];
#pragma unroll
    for (int j = 0; j < 4; j++) {
      a_lo[j] = *reinterpret_cast<const int*>(aq + j * 8);
      a_hi[j] = *reinterpret_cast<const int*>(aq + j * 8 + 4);
    }
    int a_sum_q = 0;
#pragma unroll
    for (int j = 0; j < 4; j++) {
      a_sum_q = hipdnn_sudot4(a_lo[j], 0x01010101, a_sum_q);
      a_sum_q = hipdnn_sudot4(a_hi[j], 0x01010101, a_sum_q);
    }

#pragma unroll
    for (int t = 0; t < TILE_N; t++) {
      uint4 b = *reinterpret_cast<const uint4*>(&W_rows[t][idx * 16]);
      const unsigned comp[4] = {b.x, b.y, b.z, b.w};
      int dot = 0;
#pragma unroll
      for (int j = 0; j < 4; j++) {
        const int lo_w = static_cast<int>(comp[j] & 0x0F0F0F0Fu);
        const int hi_w = static_cast<int>((comp[j] >> 4) & 0x0F0F0F0Fu);
        dot = hipdnn_sudot4(a_lo[j], lo_w, dot);
        dot = hipdnn_sudot4(a_hi[j], hi_w, dot);
      }
      const float sv = static_cast<float>(S_rows[t][grp]);
      int zv = 8;
      if (has_zp) {
        uint8_t zp_byte = Z_rows[t][grp >> 1];
        zv = static_cast<int>((grp & 1) ? (zp_byte >> 4) : (zp_byte & 0x0F));
      }
      partial[t] += a_sc * sv * static_cast<float>(dot - a_sum_q * zv);
    }
  }

  // Wave-portable warp geometry (32 on RDNA, 64 on CDNA/MI350); see above.
  constexpr int WARP_SIZE = HIPDNN_WAVE_SIZE;
  const int warp_id = tid / WARP_SIZE;
  const int lane    = tid % WARP_SIZE;
  constexpr int NUM_WARPS = BLOCK_SIZE > WARP_SIZE ? BLOCK_SIZE / WARP_SIZE : 1;
  constexpr int RED_SPAN = BLOCK_SIZE < WARP_SIZE ? BLOCK_SIZE : WARP_SIZE;

#pragma unroll
  for (int t = 0; t < TILE_N; t++) {
    for (int off = RED_SPAN >> 1; off > 0; off >>= 1)
      partial[t] += __shfl_down(partial[t], off);
  }

  if constexpr (BLOCK_SIZE <= WARP_SIZE) {
    if (lane == 0) {
#pragma unroll
      for (int t = 0; t < TILE_N; t++) {
        int n = n_base + t;
        if (n < hidden) {
          float v = partial[t];
          if (Bv) v += static_cast<float>(Bv[n]);
          slot_buf[slot * hidden + n] = wt * v;
        }
      }
    }
  } else {
    __shared__ float warp_sums[TILE_N * NUM_WARPS];
    if (lane == 0) {
#pragma unroll
      for (int t = 0; t < TILE_N; t++)
        warp_sums[t * NUM_WARPS + warp_id] = partial[t];
    }
    __syncthreads();
    if (warp_id == 0) {
#pragma unroll
      for (int t = 0; t < TILE_N; t++) {
        float v = (lane < NUM_WARPS) ? warp_sums[t * NUM_WARPS + lane] : 0.0f;
        for (int off = WARP_SIZE >> 1; off > 0; off >>= 1)
          v += __shfl_down(v, off);
        if (lane == 0) {
          int n = n_base + t;
          if (n < hidden) {
            if (Bv) v += static_cast<float>(Bv[n]);
            slot_buf[slot * hidden + n] = wt * v;
          }
        }
      }
    }
  }
}

// Partial dp4a dot products of TN consecutive rows of one expert against one
// quantized activation row, for lane `sl` of an LPR-lane segment, reduced
// across the segment (lane 0 holds the row sums).
template <int TN, int LPR>
__device__ __forceinline__ void qmoe_dp4a_segment_rows(
    const int8_t* __restrict__ aq, const float* __restrict__ as,
    const uint8_t* __restrict__ W, const __half* __restrict__ S,
    const uint8_t* __restrict__ Z, int row0, int N, int K, int n_blk,
    int bs_shift, int sl, float (&part)[TN]) {
  const size_t row_bytes = static_cast<size_t>(K) / 2;
  const int zp_stride = (n_blk + 1) / 2;
  const uint8_t* Wr[TN];
  const __half*  Sr[TN];
  const uint8_t* Zr[TN];
#pragma unroll
  for (int t = 0; t < TN; t++) {
    const int n  = row0 + t;
    const int sn = (n < N) ? n : 0;
    Wr[t] = W + static_cast<size_t>(sn) * row_bytes;
    Sr[t] = S + static_cast<size_t>(sn) * n_blk;
    Zr[t] = Z ? Z + static_cast<size_t>(sn) * zp_stride : nullptr;
    part[t] = 0.0f;
  }
  const int num_u = K / 32;
  for (int u = sl; u < num_u; u += LPR) {
    const int grp = (u * 32) >> bs_shift;
    const float a_sc = as[grp];
    const int8_t* ap = aq + static_cast<size_t>(u) * 32;
    int a_lo[4], a_hi[4];
    int a_sum = 0;
#pragma unroll
    for (int j = 0; j < 4; j++) {
      a_lo[j] = *reinterpret_cast<const int*>(ap + j * 8);
      a_hi[j] = *reinterpret_cast<const int*>(ap + j * 8 + 4);
      a_sum = hipdnn_sudot4(a_lo[j], 0x01010101, a_sum);
      a_sum = hipdnn_sudot4(a_hi[j], 0x01010101, a_sum);
    }
#pragma unroll
    for (int t = 0; t < TN; t++) {
      const uint4 b = *reinterpret_cast<const uint4*>(Wr[t] + static_cast<size_t>(u) * 16);
      const unsigned comp[4] = {b.x, b.y, b.z, b.w};
      int dot = 0;
#pragma unroll
      for (int j = 0; j < 4; j++) {
        dot = hipdnn_sudot4(a_lo[j], static_cast<int>(comp[j] & 0x0F0F0F0Fu), dot);
        dot = hipdnn_sudot4(a_hi[j], static_cast<int>((comp[j] >> 4) & 0x0F0F0F0Fu), dot);
      }
      const float sv = static_cast<float>(Sr[t][grp]);
      int zv = 8;
      if (Zr[t]) {
        const uint8_t zb = Zr[t][grp >> 1];
        zv = static_cast<int>((grp & 1) ? (zb >> 4) : (zb & 0x0F));
      }
      part[t] += a_sc * sv * static_cast<float>(dot - a_sum * zv);
    }
  }
#pragma unroll
  for (int t = 0; t < TN; t++)
    for (int off = LPR >> 1; off > 0; off >>= 1)
      part[t] += __shfl_down(part[t], off, LPR);
}

// FC2 (dp4a) fused with the k-slot reduction. A block owns TN output rows of
// one token (blockIdx.y); its BS/LPR segments of LPR lanes (LPR <= 32, so a
// segment never spans waves) split that token's k expert slots, each segment
// walking K = inter in LPR-unit strides, and the segments sum wt * (dot + b)
// through LDS before one fp16 store per row. Against fc2_dp4a + reduce this
// drops the fp32 slot_buf round trip and one launch. The per-slot math
// matches qmoe_decode_fc2_dp4a_kernel.
template <int BS, int TN, int LPR>
__global__ void __launch_bounds__(BS) qmoe_decode_fc2_reduce_dp4a_kernel(
    const int8_t*  __restrict__ a_qb,            // [T*k, inter] deinterleaved int8
    const float*   __restrict__ a_scale,         // [T*k, n_blk_mid]
    const int32_t* __restrict__ expert_indices,  // [T*k]
    const __half*  __restrict__ expert_weights,  // [T*k]
    const uint8_t* __restrict__ fc2_w,           // [E, hidden, inter/2]
    const __half*  __restrict__ fc2_s,           // [E, hidden, n_blk_mid]
    const uint8_t* __restrict__ fc2_zp_packed,   // [E, hidden, ceil/2] or null
    const __half*  __restrict__ fc2_b,           // [E, hidden] or null
    __half*        __restrict__ output,          // [T, hidden]
    int inter, int hidden, int n_blk_mid, int block_size, int k) {
  static_assert(LPR == 16 || LPR == 32, "segment is 16 or 32 lanes");
  static_assert(BS % LPR == 0, "block is whole segments");
  constexpr int NSEG = BS / LPR;
  const int tid  = threadIdx.x;
  const int seg  = tid / LPR;
  const int sl   = tid % LPR;
  const int tok  = blockIdx.y;
  const int row0 = blockIdx.x * TN;
  const int bs_shift = __builtin_ctz(static_cast<unsigned>(block_size));
  const size_t expert_w = static_cast<size_t>(hidden) * (inter / 2);
  const size_t expert_s = static_cast<size_t>(hidden) * n_blk_mid;
  const size_t expert_z = static_cast<size_t>(hidden) * ((n_blk_mid + 1) / 2);

  float acc[TN];
#pragma unroll
  for (int t = 0; t < TN; t++) acc[t] = 0.0f;
  for (int j = seg; j < k; j += NSEG) {
    const int slot = tok * k + j;
    const int E = expert_indices[slot];
    float part[TN];
    qmoe_dp4a_segment_rows<TN, LPR>(
        a_qb + static_cast<size_t>(slot) * inter,
        a_scale + static_cast<size_t>(slot) * n_blk_mid, fc2_w + E * expert_w,
        fc2_s + E * expert_s, fc2_zp_packed ? fc2_zp_packed + E * expert_z : nullptr,
        row0, hidden, inter, n_blk_mid, bs_shift, sl, part);
    if (sl == 0) {
      const float wt = static_cast<float>(expert_weights[slot]);
#pragma unroll
      for (int t = 0; t < TN; t++) {
        const int n = row0 + t;
        float v = part[t];
        if (fc2_b && n < hidden) v += static_cast<float>(fc2_b[static_cast<size_t>(E) * hidden + n]);
        acc[t] += wt * v;
      }
    }
  }
  __shared__ float seg_sums[NSEG * TN];
  if (sl == 0) {
#pragma unroll
    for (int t = 0; t < TN; t++) seg_sums[seg * TN + t] = acc[t];
  }
  __syncthreads();
  if (tid < TN && row0 + tid < hidden) {
    float v = 0.0f;
#pragma unroll
    for (int g = 0; g < NSEG; g++) v += seg_sums[g * TN + tid];
    output[static_cast<size_t>(tok) * hidden + row0 + tid] = static_cast<__half>(v);
  }
}

// ---------------------------------------------------------------------------
// Expert-major dp4a FC1 / FC2 for a multi-token burst (speculative verify).
//
// The slot-major kernels above give every (token, expert) slot its own blocks,
// so an expert that several tokens route to is streamed once per token: the
// repeats come from the Infinity Cache, not DRAM, but they still cost about
// 3 us per slot and layer at 256 experts top-8, hidden 2048, FFN 512 (40
// slots, 23 distinct experts at 5 tokens). Here a block owns one
// distinct expert and walks its weights once, every weight word feeding the
// dot products of all tokens routed to it (at most one per token, so <= T
// rows), as the GEMV-M dp4a kernels do for dense rows.
//
// uniq layout (int32): [0] distinct experts n, [1, 1 + S) their ids,
// [1 + S, 1 + 2S) their slot counts, [1 + 2S, 1 + 10S) up to 8 slots each.
// ---------------------------------------------------------------------------
static constexpr int kQmoeMaxBurstRows = 8;

static int qmoeEnvInt(const char* name, int fallback) {
  const char* v = std::getenv(name);
  return (v && *v) ? atoi(v) : fallback;
}

__global__ void __launch_bounds__(64) qmoe_dedup_slots_kernel(
    const int32_t* __restrict__ expert_indices, int S, int32_t* __restrict__ uniq) {
  __shared__ int e_s[64];
  __shared__ int first_s[64];
  __shared__ int uid_s[64];
  const int t = threadIdx.x;
  if (t < S) e_s[t] = expert_indices[t];
  __syncthreads();
  int rank = 0, j0 = t;
  if (t < S) {
    const int e = e_s[t];
    for (int j = t - 1; j >= 0; j--)
      if (e_s[j] == e) { rank++; j0 = j; }
    first_s[t] = (rank == 0);
  }
  __syncthreads();
  if (t == 0) {
    int n = 0;
    for (int j = 0; j < S; j++) uid_s[j] = first_s[j] ? n++ : -1;
    uniq[0] = n;
  }
  __syncthreads();
  // The routing gives a token distinct experts, so an expert has at most T <= 8
  // slots. The cap keeps a repeated id (malformed routing) from overwriting the
  // next expert's list; the slots past it are then not computed.
  if (t < S) {
    const int id = uid_s[j0];
    if (rank == 0) {
      int c = 0;
      for (int j = 0; j < S; j++) c += (e_s[j] == e_s[t]);
      uniq[1 + id] = e_s[t];
      uniq[1 + S + id] = c < kQmoeMaxBurstRows ? c : kQmoeMaxBurstRows;
    }
    if (rank < kQmoeMaxBurstRows)
      uniq[1 + 2 * S + id * kQmoeMaxBurstRows + rank] = t;
  }
}

template <int BLOCK_SIZE, int TILE_N, int TILE_M>
__global__ void __launch_bounds__(BLOCK_SIZE) qmoe_fc1_dp4a_experts_kernel(
    const int8_t*  __restrict__ a_qb,      // [T, hidden] deinterleaved int8
    const float*   __restrict__ a_scale,   // [T, n_blk_in]
    const int32_t* __restrict__ uniq, int S,
    const uint8_t* __restrict__ fc1_w, const __half* __restrict__ fc1_s,
    const uint8_t* __restrict__ fc1_zp_packed, const __half* __restrict__ fc1_b,
    float* __restrict__ act_out,           // [S, inter]
    int hidden, int fusion_inter, int n_blk_in, int block_size,
    float swiglu_alpha, float swiglu_beta, float swiglu_limit, int k_per_tok) {
  const int u = blockIdx.y;
  if (u >= uniq[0]) return;
  const int E   = uniq[1 + u];
  const int cnt = uniq[1 + S + u];
  const int32_t* us = uniq + 1 + 2 * S + u * kQmoeMaxBurstRows;
  const int n_base = blockIdx.x * TILE_N;
  const int tid = threadIdx.x;

  const size_t   W_row_bytes = static_cast<size_t>(hidden) / 2;
  const uint8_t* W = fc1_w + static_cast<size_t>(E) * fusion_inter * W_row_bytes;
  const __half*  Sc = fc1_s + static_cast<size_t>(E) * fusion_inter * n_blk_in;
  const int      packed_zp_stride = (n_blk_in + 1) / 2;
  const uint8_t* Z = fc1_zp_packed
                       ? fc1_zp_packed + static_cast<size_t>(E) * fusion_inter * packed_zp_stride
                       : nullptr;
  const __half*  Bv = fc1_b ? fc1_b + static_cast<size_t>(E) * fusion_inter : nullptr;
  const int bs_shift = __builtin_ctz(static_cast<unsigned>(block_size));

  const uint8_t* W_rows[TILE_N];
  const __half*  S_rows[TILE_N];
  const uint8_t* Z_rows[TILE_N];
#pragma unroll
  for (int t = 0; t < TILE_N; t++) {
    const int n  = n_base + t;
    const int sn = (n < fusion_inter) ? n : 0;
    W_rows[t] = W + static_cast<size_t>(sn) * W_row_bytes;
    S_rows[t] = Sc + static_cast<size_t>(sn) * n_blk_in;
    Z_rows[t] = Z ? Z + static_cast<size_t>(sn) * packed_zp_stride : nullptr;
  }

  constexpr int WARP_SIZE = HIPDNN_WAVE_SIZE;
  constexpr int NUM_WARPS = BLOCK_SIZE > WARP_SIZE ? BLOCK_SIZE / WARP_SIZE : 1;
  constexpr int RED_SPAN = BLOCK_SIZE < WARP_SIZE ? BLOCK_SIZE : WARP_SIZE;
  static_assert((TILE_N & 1) == 0, "TILE_N must be even for SwiGLU pairing");
  __shared__ float warp_sums[TILE_M * TILE_N * NUM_WARPS];
  const int warp_id = tid / WARP_SIZE;
  const int lane    = tid % WARP_SIZE;
  const int inter   = fusion_inter / 2;
  const int sw_base = n_base / 2;

  // An expert holds at most T slots; more than TILE_M of them take a second
  // pass over its weights, from the cache.
  for (int r0 = 0; r0 < cnt; r0 += TILE_M) {
  int slot[TILE_M];
  const int8_t* aq_row[TILE_M];
  const float*  as_row[TILE_M];
#pragma unroll
  for (int tm = 0; tm < TILE_M; tm++) {
    slot[tm] = us[r0 + tm < cnt ? r0 + tm : r0];
    const int tok = slot[tm] / k_per_tok;
    aq_row[tm] = a_qb + static_cast<size_t>(tok) * hidden;
    as_row[tm] = a_scale + static_cast<size_t>(tok) * n_blk_in;
  }

  float partial[TILE_M][TILE_N];
#pragma unroll
  for (int tm = 0; tm < TILE_M; tm++)
#pragma unroll
    for (int t = 0; t < TILE_N; t++) partial[tm][t] = 0.0f;

  const int num_u128 = hidden / 32;
  for (int idx = tid; idx < num_u128; idx += BLOCK_SIZE) {
    const int grp = (idx * 32) >> bs_shift;
    int   a_lo[TILE_M][4], a_hi[TILE_M][4];
    int   a_sum[TILE_M];
    float a_sc[TILE_M];
#pragma unroll
    for (int tm = 0; tm < TILE_M; tm++) {
      const int8_t* aq = aq_row[tm] + static_cast<size_t>(idx) * 32;
      a_sc[tm] = as_row[tm][grp];
      int s = 0;
#pragma unroll
      for (int j = 0; j < 4; j++) {
        a_lo[tm][j] = *reinterpret_cast<const int*>(aq + j * 8);
        a_hi[tm][j] = *reinterpret_cast<const int*>(aq + j * 8 + 4);
        s = hipdnn_sudot4(a_lo[tm][j], 0x01010101, s);
        s = hipdnn_sudot4(a_hi[tm][j], 0x01010101, s);
      }
      a_sum[tm] = s;
    }
#pragma unroll
    for (int t = 0; t < TILE_N; t++) {
      const uint4 b = *reinterpret_cast<const uint4*>(&W_rows[t][idx * 16]);
      const unsigned comp[4] = {b.x, b.y, b.z, b.w};
      int dot[TILE_M];
#pragma unroll
      for (int tm = 0; tm < TILE_M; tm++) dot[tm] = 0;
#pragma unroll
      for (int j = 0; j < 4; j++) {
        const int lo_w = static_cast<int>(comp[j] & 0x0F0F0F0Fu);
        const int hi_w = static_cast<int>((comp[j] >> 4) & 0x0F0F0F0Fu);
#pragma unroll
        for (int tm = 0; tm < TILE_M; tm++) {
          dot[tm] = hipdnn_sudot4(a_lo[tm][j], lo_w, dot[tm]);
          dot[tm] = hipdnn_sudot4(a_hi[tm][j], hi_w, dot[tm]);
        }
      }
      const float sv = static_cast<float>(S_rows[t][grp]);
      int zv = 8;
      if (Z_rows[t]) {
        const uint8_t zb = Z_rows[t][grp >> 1];
        zv = static_cast<int>((grp & 1) ? (zb >> 4) : (zb & 0x0F));
      }
#pragma unroll
      for (int tm = 0; tm < TILE_M; tm++)
        partial[tm][t] += a_sc[tm] * sv * static_cast<float>(dot[tm] - a_sum[tm] * zv);
    }
  }

#pragma unroll
  for (int tm = 0; tm < TILE_M; tm++)
#pragma unroll
    for (int t = 0; t < TILE_N; t++)
      for (int off = RED_SPAN >> 1; off > 0; off >>= 1)
        partial[tm][t] += __shfl_down(partial[tm][t], off);
  if constexpr (NUM_WARPS > 1) {
    if (lane == 0) {
#pragma unroll
      for (int tm = 0; tm < TILE_M; tm++)
#pragma unroll
        for (int t = 0; t < TILE_N; t++)
          warp_sums[(tm * TILE_N + t) * NUM_WARPS + warp_id] = partial[tm][t];
    }
    __syncthreads();
    if (tid == 0) {
#pragma unroll
      for (int tm = 0; tm < TILE_M; tm++)
#pragma unroll
        for (int t = 0; t < TILE_N; t++) {
          float v = 0.0f;
#pragma unroll
          for (int w = 0; w < NUM_WARPS; w++) v += warp_sums[(tm * TILE_N + t) * NUM_WARPS + w];
          partial[tm][t] = v;
        }
    }
  }

  if (tid == 0) {
#pragma unroll
    for (int tm = 0; tm < TILE_M; tm++) {
      if (r0 + tm >= cnt) break;
#pragma unroll
      for (int p = 0; p < TILE_N / 2; p++) {
        const int n_g = n_base + 2 * p;
        if (n_g + 1 >= fusion_inter) continue;
        float g = partial[tm][2 * p];
        float l = partial[tm][2 * p + 1];
        if (Bv) { g += static_cast<float>(Bv[n_g]); l += static_cast<float>(Bv[n_g + 1]); }
        const float G = fminf(g, swiglu_limit);
        const float L = fmaxf(fminf(l, swiglu_limit), -swiglu_limit);
        const float sig = 1.0f / (1.0f + expf(-swiglu_alpha * G));
        act_out[static_cast<size_t>(slot[tm]) * inter + sw_base + p] = G * sig * (L + swiglu_beta);
      }
    }
  }
  if constexpr (NUM_WARPS > 1) __syncthreads();
  }
}

// FC2 of one distinct expert: LPR-lane segments each own TILE_N output rows and
// walk K = inter in LPR strides; every weight word feeds the expert's slots.
// Writes the routing-weighted rows to slot_buf (summed per token afterwards).
template <int BLOCK_SIZE, int TILE_N, int TILE_M, int LPR>
__global__ void __launch_bounds__(BLOCK_SIZE) qmoe_fc2_dp4a_experts_kernel(
    const int8_t*  __restrict__ a_qb,      // [S, inter] deinterleaved int8
    const float*   __restrict__ a_scale,   // [S, n_blk_mid]
    const int32_t* __restrict__ uniq, int S,
    const __half*  __restrict__ expert_weights,  // [S]
    const uint8_t* __restrict__ fc2_w, const __half* __restrict__ fc2_s,
    const uint8_t* __restrict__ fc2_zp_packed, const __half* __restrict__ fc2_b,
    float* __restrict__ slot_buf,          // [S, hidden]
    int inter, int hidden, int n_blk_mid, int block_size) {
  static_assert(BLOCK_SIZE % LPR == 0 && LPR <= 32, "whole segments within a wave");
  constexpr int NSEG = BLOCK_SIZE / LPR;
  const int u = blockIdx.y;
  if (u >= uniq[0]) return;
  const int E   = uniq[1 + u];
  const int cnt = uniq[1 + S + u];
  const int32_t* us = uniq + 1 + 2 * S + u * kQmoeMaxBurstRows;
  const int tid  = threadIdx.x;
  const int seg  = tid / LPR;
  const int sl   = tid % LPR;
  const int row0 = (blockIdx.x * NSEG + seg) * TILE_N;
  const int bs_shift = __builtin_ctz(static_cast<unsigned>(block_size));

  const size_t row_bytes = static_cast<size_t>(inter) / 2;
  const uint8_t* W = fc2_w + static_cast<size_t>(E) * hidden * row_bytes;
  const __half*  Sc = fc2_s + static_cast<size_t>(E) * hidden * n_blk_mid;
  const int zp_stride = (n_blk_mid + 1) / 2;
  const uint8_t* Z = fc2_zp_packed
                       ? fc2_zp_packed + static_cast<size_t>(E) * hidden * zp_stride
                       : nullptr;
  const uint8_t* Wr[TILE_N];
  const __half*  Sr[TILE_N];
  const uint8_t* Zr[TILE_N];
#pragma unroll
  for (int t = 0; t < TILE_N; t++) {
    const int n  = row0 + t;
    const int sn = (n < hidden) ? n : 0;
    Wr[t] = W + static_cast<size_t>(sn) * row_bytes;
    Sr[t] = Sc + static_cast<size_t>(sn) * n_blk_mid;
    Zr[t] = Z ? Z + static_cast<size_t>(sn) * zp_stride : nullptr;
  }

  for (int r0 = 0; r0 < cnt; r0 += TILE_M) {
  int slot[TILE_M];
#pragma unroll
  for (int tm = 0; tm < TILE_M; tm++) slot[tm] = us[r0 + tm < cnt ? r0 + tm : r0];

  float part[TILE_M][TILE_N];
#pragma unroll
  for (int tm = 0; tm < TILE_M; tm++)
#pragma unroll
    for (int t = 0; t < TILE_N; t++) part[tm][t] = 0.0f;

  const int num_u = inter / 32;
  for (int c = sl; c < num_u; c += LPR) {
    const int grp = (c * 32) >> bs_shift;
    int   a_lo[TILE_M][4], a_hi[TILE_M][4];
    int   a_sum[TILE_M];
    float a_sc[TILE_M];
#pragma unroll
    for (int tm = 0; tm < TILE_M; tm++) {
      const int8_t* ap = a_qb + static_cast<size_t>(slot[tm]) * inter + static_cast<size_t>(c) * 32;
      a_sc[tm] = a_scale[static_cast<size_t>(slot[tm]) * n_blk_mid + grp];
      int s = 0;
#pragma unroll
      for (int j = 0; j < 4; j++) {
        a_lo[tm][j] = *reinterpret_cast<const int*>(ap + j * 8);
        a_hi[tm][j] = *reinterpret_cast<const int*>(ap + j * 8 + 4);
        s = hipdnn_sudot4(a_lo[tm][j], 0x01010101, s);
        s = hipdnn_sudot4(a_hi[tm][j], 0x01010101, s);
      }
      a_sum[tm] = s;
    }
#pragma unroll
    for (int t = 0; t < TILE_N; t++) {
      const uint4 b = *reinterpret_cast<const uint4*>(Wr[t] + static_cast<size_t>(c) * 16);
      const unsigned comp[4] = {b.x, b.y, b.z, b.w};
      int dot[TILE_M];
#pragma unroll
      for (int tm = 0; tm < TILE_M; tm++) dot[tm] = 0;
#pragma unroll
      for (int j = 0; j < 4; j++) {
        const int lo_w = static_cast<int>(comp[j] & 0x0F0F0F0Fu);
        const int hi_w = static_cast<int>((comp[j] >> 4) & 0x0F0F0F0Fu);
#pragma unroll
        for (int tm = 0; tm < TILE_M; tm++) {
          dot[tm] = hipdnn_sudot4(a_lo[tm][j], lo_w, dot[tm]);
          dot[tm] = hipdnn_sudot4(a_hi[tm][j], hi_w, dot[tm]);
        }
      }
      const float sv = static_cast<float>(Sr[t][grp]);
      int zv = 8;
      if (Zr[t]) {
        const uint8_t zb = Zr[t][grp >> 1];
        zv = static_cast<int>((grp & 1) ? (zb >> 4) : (zb & 0x0F));
      }
#pragma unroll
      for (int tm = 0; tm < TILE_M; tm++)
        part[tm][t] += a_sc[tm] * sv * static_cast<float>(dot[tm] - a_sum[tm] * zv);
    }
  }
#pragma unroll
  for (int tm = 0; tm < TILE_M; tm++)
#pragma unroll
    for (int t = 0; t < TILE_N; t++)
      for (int off = LPR >> 1; off > 0; off >>= 1)
        part[tm][t] += __shfl_down(part[tm][t], off, LPR);
  if (sl == 0) {
#pragma unroll
    for (int tm = 0; tm < TILE_M; tm++) {
      if (r0 + tm >= cnt) break;
      const float wt = static_cast<float>(expert_weights[slot[tm]]);
#pragma unroll
      for (int t = 0; t < TILE_N; t++) {
        const int n = row0 + t;
        if (n >= hidden) continue;
        float v = part[tm][t];
        if (fc2_b) v += static_cast<float>(fc2_b[static_cast<size_t>(E) * hidden + n]);
        slot_buf[static_cast<size_t>(slot[tm]) * hidden + n] = wt * v;
      }
    }
  }
  }
}

// Output rows per block (FC1) and per 16-lane segment (FC2): 4 / 4. Per layer
// at 5 tokens (us, real routing, cold weights): 4 / 2 254, 8 / 2 285, 4 / 4
// 241, 8 / 4 279. Token tiles of 6 and 8 rows hold too many registers (5
// tokens: 351 us per layer against 278 for the slot-major kernels); an expert
// with more than 4 slots takes a second pass instead.
static constexpr int kQmoeExpertsTileN = 4;

template <int TM>
static void launch_qmoe_fc1_experts_dp4a(
    hipStream_t s, int S, const void* a_qb, const void* a_scale,
    const int32_t* uniq, const void* fc1_weights, const void* fc1_scales,
    const void* fc1_zero_points, const void* fc1_bias, float* act_out,
    int hidden, int fusion_inter, int n_blk_in, int block_size,
    float swiglu_alpha, float swiglu_beta, float swiglu_limit, int k) {
  constexpr int BS = 64, TN = kQmoeExpertsTileN;
  hipLaunchKernelGGL(HIP_KERNEL_NAME(qmoe_fc1_dp4a_experts_kernel<BS, TN, TM>),
                     dim3(static_cast<unsigned>((fusion_inter + TN - 1) / TN),
                          static_cast<unsigned>(S)),
                     dim3(BS), 0, s, static_cast<const int8_t*>(a_qb),
                     static_cast<const float*>(a_scale), uniq, S,
                     static_cast<const uint8_t*>(fc1_weights),
                     static_cast<const __half*>(fc1_scales),
                     static_cast<const uint8_t*>(fc1_zero_points),
                     static_cast<const __half*>(fc1_bias), act_out, hidden,
                     fusion_inter, n_blk_in, block_size, swiglu_alpha,
                     swiglu_beta, swiglu_limit, k);
}

template <int TM>
static void launch_qmoe_fc2_experts_dp4a(
    hipStream_t s, int S, const void* a_qb, const void* a_scale,
    const int32_t* uniq, const void* expert_weights, const void* fc2_weights,
    const void* fc2_scales, const void* fc2_zero_points, const void* fc2_bias,
    float* slot_buf, int inter, int hidden, int n_blk_mid, int block_size) {
  constexpr int BS = 64, LPR = 16, NSEG = BS / LPR, TN = kQmoeExpertsTileN;
  hipLaunchKernelGGL(HIP_KERNEL_NAME(qmoe_fc2_dp4a_experts_kernel<BS, TN, TM, LPR>),
                     dim3(static_cast<unsigned>((hidden + NSEG * TN - 1) / (NSEG * TN)),
                          static_cast<unsigned>(S)),
                     dim3(BS), 0, s, static_cast<const int8_t*>(a_qb),
                     static_cast<const float*>(a_scale), uniq, S,
                     static_cast<const __half*>(expert_weights),
                     static_cast<const uint8_t*>(fc2_weights),
                     static_cast<const __half*>(fc2_scales),
                     static_cast<const uint8_t*>(fc2_zero_points),
                     static_cast<const __half*>(fc2_bias), slot_buf, inter,
                     hidden, n_blk_mid, block_size);
}

// FC2 (dp4a) fused with the k-slot reduction, slot-major: each 32-lane group
// takes one expert slot (looping over slots when the block has fewer groups
// than k) and 32 / LPR consecutive output rows, LPR lanes per row, each lane
// walking G consecutive groups. A group's weights and scales are then
// contiguous runs of one expert, where spreading the slots across a group's
// lanes splits every load across k experts in pieces of a few dozen bytes.
// The groups' per-row sums of wt * (dot + b) meet in LDS. Requires
// block_size == 32 and inter % (32 * G) == 0.
template <int BS, int LPR, int G>
__global__ void __launch_bounds__(BS) qmoe_decode_fc2_reduce_dp4a_slots_kernel(
    const int8_t*  __restrict__ a_qb,            // [T*k, inter] deinterleaved int8
    const float*   __restrict__ a_scale,         // [T*k, n_blk_mid]
    const int32_t* __restrict__ expert_indices,  // [T*k]
    const __half*  __restrict__ expert_weights,  // [T*k]
    const uint8_t* __restrict__ fc2_w,           // [E, hidden, inter/2]
    const __half*  __restrict__ fc2_s,           // [E, hidden, n_blk_mid]
    const uint8_t* __restrict__ fc2_zp_packed,   // [E, hidden, ceil/2] or null
    const __half*  __restrict__ fc2_b,           // [E, hidden] or null
    __half*        __restrict__ output,          // [T, hidden]
    int inter, int hidden, int n_blk_mid, int k) {
  constexpr int RPG = 32 / LPR;
  constexpr int NG = BS / 32;
  static_assert(BS % 32 == 0 && 32 % LPR == 0, "whole lane groups");
  const int tid = threadIdx.x;
  const int grp = tid / 32;
  const int q = tid % 32;
  const int r = q / LPR;
  const int l = q % LPR;
  const int tok = blockIdx.y;
  const int row0 = blockIdx.x * RPG;
  const int n = row0 + r;
  const int sn = n < hidden ? n : 0;
  const int zp_stride = (n_blk_mid + 1) / 2;
  float acc = 0.0f;
  for (int j = grp; j < k; j += NG) {
    const int slot = tok * k + j;
    const int E = expert_indices[slot];
    const size_t row = static_cast<size_t>(E) * hidden + sn;
    float part = qmoe_dp4a_row_lane<G>(
        fc2_w + row * (static_cast<size_t>(inter) / 2), fc2_s + row * n_blk_mid,
        fc2_zp_packed ? fc2_zp_packed + row * zp_stride : nullptr,
        a_qb + static_cast<size_t>(slot) * inter,
        a_scale + static_cast<size_t>(slot) * n_blk_mid, l * G, LPR * G,
        inter / 32);
    if (l == 0 && fc2_b) part += static_cast<float>(fc2_b[row]);
    acc += static_cast<float>(expert_weights[slot]) * part;
  }
#pragma unroll
  for (int off = LPR >> 1; off > 0; off >>= 1)
    acc += __shfl_down(acc, off, LPR);
  __shared__ float grp_sums[NG * RPG];
  if (l == 0) grp_sums[grp * RPG + r] = acc;
  __syncthreads();
  if (tid < RPG && row0 + tid < hidden) {
    float v = 0.0f;
#pragma unroll
    for (int g = 0; g < NG; g++) v += grp_sums[g * RPG + tid];
    output[static_cast<size_t>(tok) * hidden + row0 + tid] = static_cast<__half>(v);
  }
}

template <int BS, int TN>
static hipError_t launch_qmoe_fc1_dp4a(
    hipStream_t s, int k, int fusion_inter, const void* a_qb,
    const void* a_scale, const void* expert_indices, const void* fc1_weights,
    const void* fc1_scales, const void* fc1_zero_points, const void* fc1_bias,
    void* act_out, int hidden_size, int n_blk_in, int block_size,
    float swiglu_alpha, float swiglu_beta, float swiglu_limit, int k_per_tok) {
  dim3 grid(static_cast<unsigned>((fusion_inter + TN - 1) / TN),
            static_cast<unsigned>(k));
  hipLaunchKernelGGL(HIP_KERNEL_NAME(qmoe_decode_fc1_dp4a_kernel<BS, TN>), grid,
                     dim3(BS), 0, s, static_cast<const int8_t*>(a_qb),
                     static_cast<const float*>(a_scale),
                     static_cast<const int32_t*>(expert_indices),
                     static_cast<const uint8_t*>(fc1_weights),
                     static_cast<const __half*>(fc1_scales),
                     static_cast<const uint8_t*>(fc1_zero_points),
                     static_cast<const __half*>(fc1_bias),
                     static_cast<float*>(act_out), hidden_size, fusion_inter,
                     n_blk_in, block_size, swiglu_alpha, swiglu_beta,
                     swiglu_limit, k_per_tok);
  return hipGetLastError();
}

template <int BS, int G>
static hipError_t launch_qmoe_fc1_dp4a_rows(
    hipStream_t s, int slots, int fusion_inter, const void* a_qb,
    const void* a_scale, const void* expert_indices, const void* fc1_weights,
    const void* fc1_scales, const void* fc1_zero_points, const void* fc1_bias,
    void* act_out, void* a_qb_mid, void* a_scale_mid, void* mid_counters,
    int hidden_size, int n_blk_in, float swiglu_alpha, float swiglu_beta,
    float swiglu_limit, int k_per_tok) {
  constexpr int RPB = BS / kFc1RowLanes;
  dim3 grid(static_cast<unsigned>((fusion_inter + RPB - 1) / RPB),
            static_cast<unsigned>(slots));
  (void)hipGetLastError();
  hipLaunchKernelGGL(HIP_KERNEL_NAME(qmoe_decode_fc1_dp4a_rows_kernel<BS, G>),
                     grid, dim3(BS), 0, s, static_cast<const int8_t*>(a_qb),
                     static_cast<const float*>(a_scale),
                     static_cast<const int32_t*>(expert_indices),
                     static_cast<const uint8_t*>(fc1_weights),
                     static_cast<const __half*>(fc1_scales),
                     static_cast<const uint8_t*>(fc1_zero_points),
                     static_cast<const __half*>(fc1_bias),
                     static_cast<float*>(act_out),
                     static_cast<int8_t*>(a_qb_mid),
                     static_cast<float*>(a_scale_mid),
                     static_cast<uint32_t*>(mid_counters), hidden_size,
                     fusion_inter, n_blk_in, swiglu_alpha, swiglu_beta,
                     swiglu_limit, k_per_tok);
  return hipGetLastError();
}

template <int BS, int TN>
static hipError_t launch_qmoe_fc2_dp4a(
    hipStream_t s, int k, const void* a_qb, const void* a_scale,
    const void* expert_indices, const void* expert_weights,
    const void* fc2_weights, const void* fc2_scales,
    const void* fc2_zero_points, const void* fc2_bias, void* slot_buf,
    int inter_size, int hidden_size, int n_blk_mid, int block_size) {
  dim3 grid(static_cast<unsigned>((hidden_size + TN - 1) / TN),
            static_cast<unsigned>(k));
  hipLaunchKernelGGL(HIP_KERNEL_NAME(qmoe_decode_fc2_dp4a_kernel<BS, TN>), grid,
                     dim3(BS), 0, s, static_cast<const int8_t*>(a_qb),
                     static_cast<const float*>(a_scale),
                     static_cast<const int32_t*>(expert_indices),
                     static_cast<const __half*>(expert_weights),
                     static_cast<const uint8_t*>(fc2_weights),
                     static_cast<const __half*>(fc2_scales),
                     static_cast<const uint8_t*>(fc2_zero_points),
                     static_cast<const __half*>(fc2_bias),
                     static_cast<float*>(slot_buf), inter_size, hidden_size,
                     n_blk_mid, block_size);
  return hipGetLastError();
}

static hipError_t dispatch_qmoe_fc1_dp4a(
    int bs, int tn, hipStream_t s, int k, int fusion_inter, const void* a_qb,
    const void* a_scale, const void* expert_indices, const void* fc1_weights,
    const void* fc1_scales, const void* fc1_zero_points, const void* fc1_bias,
    void* act_out, int hidden_size, int n_blk_in, int block_size,
    float swiglu_alpha, float swiglu_beta, float swiglu_limit, int k_per_tok) {
#define X(B, T)                                                                \
  if (bs == (B) && tn == (T))                                                  \
    return launch_qmoe_fc1_dp4a<B, T>(                                         \
        s, k, fusion_inter, a_qb, a_scale, expert_indices, fc1_weights,        \
        fc1_scales, fc1_zero_points, fc1_bias, act_out, hidden_size, n_blk_in, \
        block_size, swiglu_alpha, swiglu_beta, swiglu_limit, k_per_tok);
  QMOE_CFG_LIST(X)
#undef X
  return launch_qmoe_fc1_dp4a<64, 8>(
      s, k, fusion_inter, a_qb, a_scale, expert_indices, fc1_weights,
      fc1_scales, fc1_zero_points, fc1_bias, act_out, hidden_size, n_blk_in,
      block_size, swiglu_alpha, swiglu_beta, swiglu_limit, k_per_tok);
}

static hipError_t dispatch_qmoe_fc2_dp4a(
    int bs, int tn, hipStream_t s, int k, const void* a_qb,
    const void* a_scale, const void* expert_indices, const void* expert_weights,
    const void* fc2_weights, const void* fc2_scales,
    const void* fc2_zero_points, const void* fc2_bias, void* slot_buf,
    int inter_size, int hidden_size, int n_blk_mid, int block_size) {
#define X(B, T)                                                                \
  if (bs == (B) && tn == (T))                                                  \
    return launch_qmoe_fc2_dp4a<B, T>(                                         \
        s, k, a_qb, a_scale, expert_indices, expert_weights, fc2_weights,      \
        fc2_scales, fc2_zero_points, fc2_bias, slot_buf, inter_size,           \
        hidden_size, n_blk_mid, block_size);
  QMOE_CFG_LIST(X)
#undef X
  return launch_qmoe_fc2_dp4a<64, 8>(
      s, k, a_qb, a_scale, expert_indices, expert_weights, fc2_weights,
      fc2_scales, fc2_zero_points, fc2_bias, slot_buf, inter_size, hidden_size,
      n_blk_mid, block_size);
}

template <int BS, int LPR, int G>
static hipError_t launch_qmoe_fc2_reduce_dp4a_slots(
    hipStream_t s, int tokens, int k, const void* a_qb, const void* a_scale,
    const void* expert_indices, const void* expert_weights,
    const void* fc2_weights, const void* fc2_scales,
    const void* fc2_zero_points, const void* fc2_bias, void* output,
    int inter_size, int hidden_size, int n_blk_mid, int /*block_size*/) {
  constexpr int RPG = 32 / LPR;
  dim3 grid(static_cast<unsigned>((hidden_size + RPG - 1) / RPG),
            static_cast<unsigned>(tokens));
  (void)hipGetLastError();
  hipLaunchKernelGGL(
      HIP_KERNEL_NAME(qmoe_decode_fc2_reduce_dp4a_slots_kernel<BS, LPR, G>),
      grid, dim3(BS), 0, s, static_cast<const int8_t*>(a_qb),
      static_cast<const float*>(a_scale),
      static_cast<const int32_t*>(expert_indices),
      static_cast<const __half*>(expert_weights),
      static_cast<const uint8_t*>(fc2_weights),
      static_cast<const __half*>(fc2_scales),
      static_cast<const uint8_t*>(fc2_zero_points),
      static_cast<const __half*>(fc2_bias), static_cast<__half*>(output),
      inter_size, hidden_size, n_blk_mid, k);
  return hipGetLastError();
}

template <int BS, int TN, int LPR>
static hipError_t launch_qmoe_fc2_reduce_dp4a(
    hipStream_t s, int tokens, int k, const void* a_qb, const void* a_scale,
    const void* expert_indices, const void* expert_weights,
    const void* fc2_weights, const void* fc2_scales,
    const void* fc2_zero_points, const void* fc2_bias, void* output,
    int inter_size, int hidden_size, int n_blk_mid, int block_size) {
  dim3 grid(static_cast<unsigned>((hidden_size + TN - 1) / TN),
            static_cast<unsigned>(tokens));
  (void)hipGetLastError();
  hipLaunchKernelGGL(
      HIP_KERNEL_NAME(qmoe_decode_fc2_reduce_dp4a_kernel<BS, TN, LPR>), grid,
      dim3(BS), 0, s, static_cast<const int8_t*>(a_qb),
      static_cast<const float*>(a_scale),
      static_cast<const int32_t*>(expert_indices),
      static_cast<const __half*>(expert_weights),
      static_cast<const uint8_t*>(fc2_weights),
      static_cast<const __half*>(fc2_scales),
      static_cast<const uint8_t*>(fc2_zero_points),
      static_cast<const __half*>(fc2_bias), static_cast<__half*>(output),
      inter_size, hidden_size, n_blk_mid, block_size, k);
  return hipGetLastError();
}

// Separate online-autotune state for the dp4a kernels (their per-config
// ranking differs from the fp path; sharing keys would cross-contaminate).
static std::unordered_map<uint64_t, QmoeTuneState> g_qmoe_fc1_dp4a_state;
static std::unordered_map<uint64_t, QmoeTuneState> g_qmoe_fc2_dp4a_state;

// expert_scratch: the uniq lists of qmoe_dedup_slots_kernel (1 + 10 * T * k
// int32), or null for the slot-major kernels. expert_mode: 1 = expert-major
// FC1, 2 = expert-major FC1 and FC2 (multi-token calls only).
static int qmoe_decode_fused_dp4a_impl(
    void* stream,
    const void* input,
    const void* expert_indices,
    const void* expert_weights,
    const void* fc1_weights, const void* fc1_scales,
    const void* fc1_zero_points, const void* fc1_bias,
    const void* fc2_weights, const void* fc2_scales,
    const void* fc2_zero_points, const void* fc2_bias,
    void* slot_buf,
    void* act_out,
    void* output,
    void* a_qb_in, void* a_scale_in,    // scratch: quantized [hidden] input
    void* a_qb_mid, void* a_scale_mid,  // scratch: quantized [k, inter] acts
    void* mid_counters, int input_quantized,
    int64_t hidden_size, int64_t inter_size,
    int64_t k, int64_t block_size,
    float swiglu_alpha, float swiglu_beta, float swiglu_limit,
    int64_t element_size_bytes, int64_t num_tokens,
    void* expert_scratch, int expert_mode) {
  if (num_tokens < 1) {
    fprintf(stderr, "[custom_kernels] hip_qmoe_decode_fused_dp4a: num_tokens "
                    "must be >= 1 (got %lld)\n", (long long)num_tokens);
    return -1;
  }
  if (element_size_bytes != 2) {
    fprintf(stderr, "[custom_kernels] hip_qmoe_decode_fused_dp4a: only fp16 "
                    "supported (got element_size %lld)\n",
            (long long)element_size_bytes);
    return -1;
  }
  if (block_size <= 0 || (block_size & 31) != 0) {
    fprintf(stderr, "[custom_kernels] hip_qmoe_decode_fused_dp4a: block_size "
                    "must be a positive multiple of 32 (got %lld)\n",
            (long long)block_size);
    return -1;
  }
  if (hidden_size <= 0 || inter_size <= 0 || k <= 0 ||
      (hidden_size % 32) != 0 || (inter_size % 32) != 0) {
    fprintf(stderr, "[custom_kernels] hip_qmoe_decode_fused_dp4a: invalid "
                    "sizes (hidden=%lld inter=%lld k=%lld)\n",
            (long long)hidden_size, (long long)inter_size, (long long)k);
    return -1;
  }
  if (input_quantized && block_size != 32) {
    fprintf(stderr, "[custom_kernels] hip_qmoe_decode_fused_dp4a: a "
                    "quantized input needs block_size 32 (got %lld)\n",
            (long long)block_size);
    return -1;
  }

  hipStream_t s = static_cast<hipStream_t>(stream);
  const int fusion_inter = static_cast<int>(2 * inter_size);
  const int n_blk_in  = static_cast<int>((hidden_size + block_size - 1) / block_size);
  const int n_blk_mid = static_cast<int>((inter_size  + block_size - 1) / block_size);
  const int T = static_cast<int>(num_tokens);
  const int slots = T * static_cast<int>(k);
  // The best tile config depends on how many slots are in flight, so bursts
  // tune separately from single-token decode.
  const uint64_t burst_key = static_cast<uint64_t>(T - 1) << 58;

  (void)hipGetLastError();
  // Quantize each token's [hidden] input once (grid = n_blk_in groups x T rows).
  if (!input_quantized) {
    dim3 grid(static_cast<unsigned>(n_blk_in), static_cast<unsigned>(T));
    hipLaunchKernelGGL(HIP_KERNEL_NAME(qmoe_quant_act_i8_kernel<128, __half>),
                       grid, dim3(128), 0, s, static_cast<const __half*>(input),
                       static_cast<int8_t*>(a_qb_in),
                       static_cast<float*>(a_scale_in),
                       static_cast<int>(hidden_size),
                       static_cast<int>(block_size), n_blk_in);
    hipError_t e = hipGetLastError();
    if (e != hipSuccess) {
      fprintf(stderr, "[custom_kernels] qmoe quant_act(in) failed: %s\n",
              hipGetErrorString(e));
      return static_cast<int>(e);
    }
  }

  // Single-token calls run fixed configs: FC1 (128, 4) and the fused
  // FC2 + reduce kernel (128, 2, 32), the fastest or tied for fastest
  // in-model on the shapes measured. They skip the online tuner, which times
  // one call per sample and in-model locked FC1/FC2 configs that were slower
  // in steady state. Multi-token calls tune FC1 online unless the
  // expert-major kernels below take it.
  //
  // For even k that is not a multiple of 4, 4 segments leave some idle for
  // the last slot (k=10: 3/3/2/2 of 12) where 2 segments of a 64-thread block
  // keep every lane busy (5/5), at the cost of a longer per-segment chain (5
  // slots vs 3). Fewer idle lanes win while each slot's K walk is short; from
  // inter 1024 up the shorter chain of the 128-thread block wins at k=6 and 10.
  //
  // At block_size 32, rows of 64 or 128 groups (FC1) and 16 or 32 groups
  // (FC2) take the row- and slot-major kernels instead, sized so that each
  // lane covers its share of a row in one vector run. A lane that has to loop
  // over a second run serializes its loads and loses to the kernels above.
  const bool single = (T == 1);
  // Multi-token calls run FC2 fused with the reduce as well (fixed config, no
  // tuner); HIPDNN_EP_QMOE_BURST_FC2_FUSED=0 restores the tuned FC2 + slot
  // buffer + reduce, the A/B control.
  static const bool burst_fc2_fused =
      qmoeEnvInt("HIPDNN_EP_QMOE_BURST_FC2_FUSED", 1) != 0;

  const bool experts = !single && expert_scratch != nullptr && expert_mode > 0 &&
                       T <= kQmoeMaxBurstRows && slots <= 64;
  int32_t* uniq = static_cast<int32_t*>(expert_scratch);
  if (experts) {
    hipLaunchKernelGGL(qmoe_dedup_slots_kernel, dim3(1), dim3(64), 0, s,
                       static_cast<const int32_t*>(expert_indices), slots, uniq);
    auto fc1 = T <= 2 ? &launch_qmoe_fc1_experts_dp4a<2>
                      : &launch_qmoe_fc1_experts_dp4a<4>;
    fc1(s, slots, a_qb_in, a_scale_in, uniq, fc1_weights, fc1_scales,
        fc1_zero_points, fc1_bias, static_cast<float*>(act_out),
        static_cast<int>(hidden_size), fusion_inter, n_blk_in,
        static_cast<int>(block_size), swiglu_alpha, swiglu_beta, swiglu_limit,
        static_cast<int>(k));
    hipError_t e = hipGetLastError();
    if (e != hipSuccess) {
      fprintf(stderr, "[custom_kernels] qmoe_fc1_dp4a_experts failed: %s\n",
              hipGetErrorString(e));
      return static_cast<int>(e);
    }
  }
  const bool g32 = block_size == 32;

  // FC1 + SwiGLU (dp4a). N=fusion_inter, K=hidden.
  int s1 = -1;
  const uint64_t key1 =
      qmoe_cfg_key(fusion_inter, static_cast<int>(hidden_size),
                   4,
                   static_cast<int>(block_size), fc1_zero_points != nullptr) ^
      burst_key;
  const QmoeCfg c1 = (single || experts)
                         ? QmoeCfg{128, 4}
                         : qmoe_tune_pick(g_qmoe_fc1_dp4a_state, key1, &s1);
  // The row- and slot-major kernels load weights, scales and activations as
  // vectors of up to 16 bytes. Their row strides keep an aligned base aligned;
  // any other base takes the kernels above, which load scales and activations
  // one element or word at a time.
  auto aligned16 = [](auto... p) {
    return ((reinterpret_cast<uintptr_t>(p) | ...) & 15) == 0;
  };
  const auto fc1_rows = !single || !g32 ||
                                !aligned16(fc1_weights, fc1_scales, a_qb_in,
                                           a_scale_in)
                            ? nullptr
                        : n_blk_in == 64  ? &launch_qmoe_fc1_dp4a_rows<128, 4>
                        : n_blk_in == 128 ? &launch_qmoe_fc1_dp4a_rows<128, 8>
                                          : nullptr;
  // The row kernel quantizes the slot activations itself when it has room
  // for one counter per (slot, group).
  const bool quant_in_fc1 =
      fc1_rows && mid_counters &&
      static_cast<int64_t>(slots) * n_blk_mid <= HIP_QMOE_MID_COUNTERS;
  if (!experts) {
    hipEvent_t me0 = nullptr, me1 = nullptr;
    if (s1 >= 0) { hipEventCreate(&me0); hipEventCreate(&me1); hipEventRecord(me0, s); }
    const hipError_t e =
        fc1_rows
            ? fc1_rows(s, slots, fusion_inter, a_qb_in, a_scale_in,
                       expert_indices, fc1_weights, fc1_scales,
                       fc1_zero_points, fc1_bias, act_out,
                       quant_in_fc1 ? a_qb_mid : nullptr,
                       quant_in_fc1 ? a_scale_mid : nullptr,
                       quant_in_fc1 ? mid_counters : nullptr,
                       static_cast<int>(hidden_size), n_blk_in, swiglu_alpha,
                       swiglu_beta, swiglu_limit, static_cast<int>(k))
            : dispatch_qmoe_fc1_dp4a(
        c1.bs, c1.tn, s, slots, fusion_inter, a_qb_in,
        a_scale_in, expert_indices, fc1_weights, fc1_scales, fc1_zero_points,
        fc1_bias, act_out, static_cast<int>(hidden_size), n_blk_in,
        static_cast<int>(block_size), swiglu_alpha, swiglu_beta, swiglu_limit,
        static_cast<int>(k));
    if (e != hipSuccess) {
      fprintf(stderr, "[custom_kernels] qmoe_decode_fc1_dp4a failed: %s\n",
              hipGetErrorString(e));
      return static_cast<int>(e);
    }
    if (s1 >= 0) {
      hipEventRecord(me1, s); hipEventSynchronize(me1);
      float ms = 0; hipEventElapsedTime(&ms, me0, me1);
      hipEventDestroy(me0); hipEventDestroy(me1);
      qmoe_tune_record(g_qmoe_fc1_dp4a_state, key1, s1, ms, "fc1-dp4a",
                       fusion_inter, static_cast<int>(hidden_size),
                       static_cast<int>(block_size));
    }
  }

  // Quantize the T*k [inter] expert-slot activations (grid = n_blk_mid x slots).
  if (!quant_in_fc1) {
    dim3 grid(static_cast<unsigned>(n_blk_mid), static_cast<unsigned>(slots));
    hipLaunchKernelGGL(HIP_KERNEL_NAME(qmoe_quant_act_i8_kernel<128, float>),
                       grid, dim3(128), 0, s, static_cast<const float*>(act_out),
                       static_cast<int8_t*>(a_qb_mid),
                       static_cast<float*>(a_scale_mid),
                       static_cast<int>(inter_size),
                       static_cast<int>(block_size), n_blk_mid);
    hipError_t e = hipGetLastError();
    if (e != hipSuccess) {
      fprintf(stderr, "[custom_kernels] qmoe quant_act(mid) failed: %s\n",
              hipGetErrorString(e));
      return static_cast<int>(e);
    }
  }

  if (experts && expert_mode >= 2) {
    auto fc2 = T <= 2 ? &launch_qmoe_fc2_experts_dp4a<2>
                      : &launch_qmoe_fc2_experts_dp4a<4>;
    fc2(s, slots, a_qb_mid, a_scale_mid, uniq, expert_weights, fc2_weights,
        fc2_scales, fc2_zero_points, fc2_bias, static_cast<float*>(slot_buf),
        static_cast<int>(inter_size), static_cast<int>(hidden_size), n_blk_mid,
        static_cast<int>(block_size));
    int grid = static_cast<int>((hidden_size + kBlock - 1) / kBlock);
    hipLaunchKernelGGL(qmoe_decode_reduce_kernel,
                       dim3(grid, static_cast<unsigned>(T)), dim3(kBlock), 0, s,
                       static_cast<const float*>(slot_buf),
                       static_cast<__half*>(output),
                       static_cast<int>(hidden_size), static_cast<int>(k));
    hipError_t e = hipGetLastError();
    if (e != hipSuccess) {
      fprintf(stderr, "[custom_kernels] qmoe_fc2_dp4a_experts failed: %s\n",
              hipGetErrorString(e));
      return static_cast<int>(e);
    }
    return 0;
  }

  if (single || burst_fc2_fused) {
    // Single-token shapes past the generic kernels: slot-major kernels where
    // each lane covers its share of a row in one run. A K walk of at most 16
    // units leaves half of a 32-lane segment idle, so 16-lane segments take
    // one slot each.
    const bool fc2_slots =
        single && g32 &&
        aligned16(fc2_weights, fc2_scales, a_qb_mid, a_scale_mid);
    const auto fc2 =
        fc2_slots && n_blk_mid == 16
            ? &launch_qmoe_fc2_reduce_dp4a_slots<64, 2, 8>
        : fc2_slots && n_blk_mid == 32
            ? &launch_qmoe_fc2_reduce_dp4a_slots<64, 4, 8>
        : single && k % 8 == 0 && inter_size <= 512
            ? &launch_qmoe_fc2_reduce_dp4a<128, 2, 16>
        : k % 4 != 0 && k % 2 == 0 && inter_size <= 768
            ? &launch_qmoe_fc2_reduce_dp4a<64, 2, 32>
            : &launch_qmoe_fc2_reduce_dp4a<128, 2, 32>;
    hipError_t e = fc2(
        s, T, static_cast<int>(k), a_qb_mid, a_scale_mid, expert_indices,
        expert_weights, fc2_weights, fc2_scales, fc2_zero_points, fc2_bias,
        output, static_cast<int>(inter_size), static_cast<int>(hidden_size),
        n_blk_mid, static_cast<int>(block_size));
    if (e != hipSuccess) {
      fprintf(stderr, "[custom_kernels] qmoe_decode_fc2_reduce_dp4a failed: %s\n",
              hipGetErrorString(e));
      return static_cast<int>(e);
    }
    return 0;
  }

  // FC2 (dp4a) + routing-weighted write, online-autotuned. N=hidden, K=inter.
  int s2 = -1;
  const uint64_t key2 =
      qmoe_cfg_key(static_cast<int>(hidden_size), static_cast<int>(inter_size),
                   4, static_cast<int>(block_size), fc2_zero_points != nullptr) ^
      burst_key;
  const QmoeCfg c2 = qmoe_tune_pick(g_qmoe_fc2_dp4a_state, key2, &s2);
  {
    hipEvent_t me0 = nullptr, me1 = nullptr;
    if (s2 >= 0) { hipEventCreate(&me0); hipEventCreate(&me1); hipEventRecord(me0, s); }
    hipError_t e = dispatch_qmoe_fc2_dp4a(
        c2.bs, c2.tn, s, slots, a_qb_mid, a_scale_mid,
        expert_indices, expert_weights, fc2_weights, fc2_scales,
        fc2_zero_points, fc2_bias, slot_buf, static_cast<int>(inter_size),
        static_cast<int>(hidden_size), n_blk_mid, static_cast<int>(block_size));
    if (e != hipSuccess) {
      fprintf(stderr, "[custom_kernels] qmoe_decode_fc2_dp4a failed: %s\n",
              hipGetErrorString(e));
      return static_cast<int>(e);
    }
    if (s2 >= 0) {
      hipEventRecord(me1, s); hipEventSynchronize(me1);
      float ms = 0; hipEventElapsedTime(&ms, me0, me1);
      hipEventDestroy(me0); hipEventDestroy(me1);
      qmoe_tune_record(g_qmoe_fc2_dp4a_state, key2, s2, ms, "fc2-dp4a",
                       static_cast<int>(hidden_size),
                       static_cast<int>(inter_size),
                       static_cast<int>(block_size));
    }
  }

  // Reduce: output[t, n] = sum over token t's k slots of slot_buf[slot, n].
  {
    int grid = static_cast<int>((hidden_size + kBlock - 1) / kBlock);
    hipLaunchKernelGGL(qmoe_decode_reduce_kernel,
                       dim3(grid, static_cast<unsigned>(T)), dim3(kBlock), 0, s,
                       static_cast<const float*>(slot_buf),
                       static_cast<__half*>(output),
                       static_cast<int>(hidden_size), static_cast<int>(k));
    hipError_t e = hipGetLastError();
    if (e != hipSuccess) {
      fprintf(stderr, "[custom_kernels] qmoe_decode_reduce(dp4a) failed: %s\n",
              hipGetErrorString(e));
      return static_cast<int>(e);
    }
  }

  return 0;
}

extern "C" int hip_qmoe_decode_fused_dp4a(
    void* stream, const void* input, const void* expert_indices,
    const void* expert_weights, const void* fc1_weights, const void* fc1_scales,
    const void* fc1_zero_points, const void* fc1_bias, const void* fc2_weights,
    const void* fc2_scales, const void* fc2_zero_points, const void* fc2_bias,
    void* slot_buf, void* act_out, void* output, void* a_qb_in,
    void* a_scale_in, void* a_qb_mid, void* a_scale_mid, void* mid_counters,
    int input_quantized, int64_t hidden_size, int64_t inter_size, int64_t k,
    int64_t block_size, float swiglu_alpha, float swiglu_beta,
    float swiglu_limit, int64_t element_size_bytes, int64_t num_tokens) {
  return qmoe_decode_fused_dp4a_impl(
      stream, input, expert_indices, expert_weights, fc1_weights, fc1_scales,
      fc1_zero_points, fc1_bias, fc2_weights, fc2_scales, fc2_zero_points,
      fc2_bias, slot_buf, act_out, output, a_qb_in, a_scale_in, a_qb_mid,
      a_scale_mid, mid_counters, input_quantized, hidden_size, inter_size, k,
      block_size, swiglu_alpha, swiglu_beta, swiglu_limit, element_size_bytes,
      num_tokens, nullptr, 0);
}

extern "C" int hip_qmoe_decode_fused_dp4a_experts(
    void* stream, const void* input, const void* expert_indices,
    const void* expert_weights, const void* fc1_weights, const void* fc1_scales,
    const void* fc1_zero_points, const void* fc1_bias, const void* fc2_weights,
    const void* fc2_scales, const void* fc2_zero_points, const void* fc2_bias,
    void* slot_buf, void* act_out, void* output, void* a_qb_in,
    void* a_scale_in, void* a_qb_mid, void* a_scale_mid, int64_t hidden_size,
    int64_t inter_size, int64_t k, int64_t block_size, float swiglu_alpha,
    float swiglu_beta, float swiglu_limit, int64_t element_size_bytes,
    int64_t num_tokens, void* expert_scratch, int expert_mode) {
  return qmoe_decode_fused_dp4a_impl(
      stream, input, expert_indices, expert_weights, fc1_weights, fc1_scales,
      fc1_zero_points, fc1_bias, fc2_weights, fc2_scales, fc2_zero_points,
      fc2_bias, slot_buf, act_out, output, a_qb_in, a_scale_in, a_qb_mid,
      a_scale_mid, nullptr, 0, hidden_size, inter_size, k, block_size,
      swiglu_alpha, swiglu_beta, swiglu_limit, element_size_bytes, num_tokens,
      expert_scratch, expert_mode);
}

// ===========================================================================
// W2A8 dp4a fused decode for 2-bit experts.
//
// The fp fused kernels spend ~16 ALU ops per packed 2-bit byte (four
// shift/mask/convert/fma chains), which leaves them ALU-bound below memory
// bandwidth. Here the activations are int8 in the 2-bit weight order, so one
// packed word is four masks and four sudot4.
//
// A weight row is shared by LPR lanes, each taking every LPR-th 64-element
// chunk (16 packed bytes), and a 32-lane group holds 32/LPR rows. fc2 rows are
// only inter/4 bytes, which one-row-per-block layouts leave mostly idle.
// ===========================================================================

// int8 activations in the 2-bit weight order: inside every 16 elements,
// element e sits at (e & 3) * 4 + (e >> 2), so the four bytes that
// (w >> 2s) & 0x03030303 extracts from one packed word line up with one int.
// a_sum[c] is the sum of the quantized values of 64-element chunk c (the zero
// point correction is per chunk, not per group, because a lane's dot covers
// one chunk). grid = (n_blk groups, rows); block_size % 64 == 0, <= 512.
template <int BS, typename TIn>
__global__ void __launch_bounds__(BS) qmoe_quant_act_u2_kernel(
    const TIn* __restrict__ A, int8_t* __restrict__ a_qb,
    float* __restrict__ a_scale, int32_t* __restrict__ a_sum, int row_len,
    int block_size, int n_blk) {
  const int grp = blockIdx.x;
  const int row = blockIdx.y;
  const int tid = threadIdx.x;
  const int g0 = grp * block_size;
  const TIn* a = A + static_cast<size_t>(row) * row_len;
  __shared__ float red[BS / 32];
  __shared__ int csum[8];
  if (tid < block_size / 64) csum[tid] = 0;

  float m = 0.0f;
  for (int k = g0 + tid; k < g0 + block_size; k += BS)
    m = fmaxf(m, fabsf(static_cast<float>(a[k])));
  for (int off = 16; off > 0; off >>= 1)
    m = fmaxf(m, __shfl_xor(m, off));
  if ((tid & 31) == 0) red[tid / 32] = m;
  __syncthreads();
  m = 0.0f;
#pragma unroll
  for (int i = 0; i < BS / 32; i++) m = fmaxf(m, red[i]);
  const float inv = m > 0.0f ? 127.0f / m : 0.0f;
  if (tid == 0)
    a_scale[static_cast<size_t>(row) * n_blk + grp] = m > 0.0f ? m / 127.0f : 1.0f;

  int8_t* q = a_qb + static_cast<size_t>(row) * row_len;
  for (int k = g0 + tid; k < g0 + block_size; k += BS) {
    const int v =
        max(-127, min(127, __float2int_rn(static_cast<float>(a[k]) * inv)));
    q[(k & ~15) | ((k & 3) << 2) | ((k >> 2) & 3)] = static_cast<int8_t>(v);
    atomicAdd(&csum[(k - g0) >> 6], v);
  }
  __syncthreads();
  if (tid < block_size / 64)
    a_sum[static_cast<size_t>(row) * (row_len / 64) + grp * (block_size / 64) +
          tid] = csum[tid];
}

__device__ __forceinline__ int qmoe_dot16_u2(int4 a, unsigned w, int d) {
  d = hipdnn_sudot4(a.x, static_cast<int>(w & 0x03030303u), d);
  d = hipdnn_sudot4(a.y, static_cast<int>((w >> 2) & 0x03030303u), d);
  d = hipdnn_sudot4(a.z, static_cast<int>((w >> 4) & 0x03030303u), d);
  d = hipdnn_sudot4(a.w, static_cast<int>((w >> 6) & 0x03030303u), d);
  return d;
}

// Dot of one packed 2-bit row with the quantized activation, summed over the
// row's LPR lanes (every lane of the row ends with the total).
template <int LPR>
__device__ __forceinline__ float qmoe_row_dot_u2(
    const uint8_t* __restrict__ wrow, const __half* __restrict__ srow,
    const uint8_t* __restrict__ zrow, const int8_t* __restrict__ aq,
    const float* __restrict__ as, const int32_t* __restrict__ asum, int nch,
    int bs_shift, int sub) {
  float acc = 0.0f;
#pragma unroll 4
  for (int c = sub; c < nch; c += LPR) {
    const uint4 w = reinterpret_cast<const uint4*>(wrow)[c];
    const int4* ap = reinterpret_cast<const int4*>(aq + c * 64);
    int dot = qmoe_dot16_u2(ap[0], w.x, 0);
    dot = qmoe_dot16_u2(ap[1], w.y, dot);
    dot = qmoe_dot16_u2(ap[2], w.z, dot);
    dot = qmoe_dot16_u2(ap[3], w.w, dot);
    const int g = (c * 64) >> bs_shift;
    const int zv = zrow ? (zrow[g >> 2] >> ((g & 3) * 2)) & 3 : 2;
    acc += as[g] * __half2float(srow[g]) * static_cast<float>(dot - asum[c] * zv);
  }
#pragma unroll
  for (int off = LPR / 2; off > 0; off >>= 1) acc += __shfl_xor(acc, off);
  return acc;
}

// FC1 + SwiGLU. Gate/linear rows 2i/2i+1 land in one 32-lane group (LPR <=
// 16), so the pair meets through one shuffle. slot = token * k_per_tok + j.
template <int LPR, int WAVES>
__global__ void __launch_bounds__(WAVES * 32) qmoe_decode_fc1_dp4a_u2_kernel(
    const int8_t* __restrict__ a_qb, const float* __restrict__ a_scale,
    const int32_t* __restrict__ a_sum, const int32_t* __restrict__ expert_indices,
    const uint8_t* __restrict__ fc1_w, const __half* __restrict__ fc1_s,
    const uint8_t* __restrict__ fc1_zp, const __half* __restrict__ fc1_b,
    float* __restrict__ act_out, int hidden, int fusion_inter, int n_blk_in,
    int bs_shift, float swiglu_alpha, float swiglu_beta, float swiglu_limit,
    int k_per_tok) {
  static_assert(LPR <= 16, "the SwiGLU pair must share a 32-lane group");
  constexpr int RPG = 32 / LPR;
  const int slot = blockIdx.y;
  const int tok = slot / k_per_tok;
  const int E = expert_indices[slot];
  const int lane = threadIdx.x & 31;
  const int sub = lane & (LPR - 1);
  const int row = (blockIdx.x * WAVES + (threadIdx.x >> 5)) * RPG + lane / LPR;
  const size_t er = static_cast<size_t>(E) * fusion_inter + min(row, fusion_inter - 1);
  const float v = qmoe_row_dot_u2<LPR>(
      fc1_w + er * (hidden / 4), fc1_s + er * n_blk_in,
      fc1_zp ? fc1_zp + er * ((n_blk_in + 3) / 4) : nullptr,
      a_qb + static_cast<size_t>(tok) * hidden,
      a_scale + static_cast<size_t>(tok) * n_blk_in,
      a_sum + static_cast<size_t>(tok) * (hidden / 64), hidden / 64, bs_shift,
      sub);
  const float lin = __shfl_down(v, LPR);
  if (sub == 0 && (row & 1) == 0 && row + 1 < fusion_inter) {
    float g = v, l = lin;
    if (fc1_b) {
      g += __half2float(fc1_b[er]);
      l += __half2float(fc1_b[er + 1]);
    }
    const float G = fminf(g, swiglu_limit);
    const float L = fmaxf(fminf(l, swiglu_limit), -swiglu_limit);
    act_out[static_cast<size_t>(slot) * (fusion_inter / 2) + row / 2] =
        G / (1.0f + expf(-swiglu_alpha * G)) * (L + swiglu_beta);
  }
}

// FC2 + routing-weighted write to slot_buf (the reduce kernel then sums).
template <int LPR, int WAVES>
__global__ void __launch_bounds__(WAVES * 32) qmoe_decode_fc2_dp4a_u2_kernel(
    const int8_t* __restrict__ a_qb, const float* __restrict__ a_scale,
    const int32_t* __restrict__ a_sum, const int32_t* __restrict__ expert_indices,
    const __half* __restrict__ expert_weights, const uint8_t* __restrict__ fc2_w,
    const __half* __restrict__ fc2_s, const uint8_t* __restrict__ fc2_zp,
    const __half* __restrict__ fc2_b, float* __restrict__ slot_buf, int inter,
    int hidden, int n_blk_mid, int bs_shift) {
  constexpr int RPG = 32 / LPR;
  const int slot = blockIdx.y;
  const int E = expert_indices[slot];
  const int lane = threadIdx.x & 31;
  const int sub = lane & (LPR - 1);
  const int row = (blockIdx.x * WAVES + (threadIdx.x >> 5)) * RPG + lane / LPR;
  const size_t er = static_cast<size_t>(E) * hidden + min(row, hidden - 1);
  float v = qmoe_row_dot_u2<LPR>(
      fc2_w + er * (inter / 4), fc2_s + er * n_blk_mid,
      fc2_zp ? fc2_zp + er * ((n_blk_mid + 3) / 4) : nullptr,
      a_qb + static_cast<size_t>(slot) * inter,
      a_scale + static_cast<size_t>(slot) * n_blk_mid,
      a_sum + static_cast<size_t>(slot) * (inter / 64), inter / 64, bs_shift,
      sub);
  if (sub == 0 && row < hidden) {
    if (fc2_b) v += __half2float(fc2_b[er]);
    slot_buf[static_cast<size_t>(slot) * hidden + row] =
        __half2float(expert_weights[slot]) * v;
  }
}

extern "C" int hip_qmoe_decode_fused_dp4a_u2(
    void* stream, const void* input, const void* expert_indices,
    const void* expert_weights, const void* fc1_weights, const void* fc1_scales,
    const void* fc1_zero_points, const void* fc1_bias, const void* fc2_weights,
    const void* fc2_scales, const void* fc2_zero_points, const void* fc2_bias,
    void* slot_buf, void* act_out, void* output, void* a_qb_in,
    void* a_scale_in, void* a_sum_in, void* a_qb_mid, void* a_scale_mid,
    void* a_sum_mid, int64_t hidden_size, int64_t inter_size, int64_t k,
    int64_t block_size, float swiglu_alpha, float swiglu_beta,
    float swiglu_limit, int64_t num_tokens) {
  if (num_tokens < 1 || k < 1 || block_size < 64 || block_size > 512 ||
      (block_size & (block_size - 1)) != 0 || hidden_size % block_size != 0 ||
      inter_size % block_size != 0)
    return -1;
  constexpr int kFc1Lpr = 16, kFc2Lpr = 4, kWaves = 4;
  hipStream_t s = static_cast<hipStream_t>(stream);
  const int hidden = static_cast<int>(hidden_size);
  const int inter = static_cast<int>(inter_size);
  const int fusion_inter = 2 * inter;
  const int bs = static_cast<int>(block_size);
  const int bs_shift = __builtin_ctz(static_cast<unsigned>(bs));
  const int n_blk_in = hidden / bs;
  const int n_blk_mid = inter / bs;
  const int T = static_cast<int>(num_tokens);
  const int slots = T * static_cast<int>(k);
  (void)hipGetLastError();

  hipLaunchKernelGGL(HIP_KERNEL_NAME(qmoe_quant_act_u2_kernel<64, __half>),
                     dim3(n_blk_in, T), dim3(64), 0, s,
                     static_cast<const __half*>(input),
                     static_cast<int8_t*>(a_qb_in), static_cast<float*>(a_scale_in),
                     static_cast<int32_t*>(a_sum_in), hidden, bs, n_blk_in);
  {
    constexpr int rows = 32 / kFc1Lpr * kWaves;
    hipLaunchKernelGGL(
        HIP_KERNEL_NAME(qmoe_decode_fc1_dp4a_u2_kernel<kFc1Lpr, kWaves>),
        dim3((fusion_inter + rows - 1) / rows, slots), dim3(kWaves * 32), 0, s,
        static_cast<const int8_t*>(a_qb_in),
        static_cast<const float*>(a_scale_in),
        static_cast<const int32_t*>(a_sum_in),
        static_cast<const int32_t*>(expert_indices),
        static_cast<const uint8_t*>(fc1_weights),
        static_cast<const __half*>(fc1_scales),
        static_cast<const uint8_t*>(fc1_zero_points),
        static_cast<const __half*>(fc1_bias), static_cast<float*>(act_out),
        hidden, fusion_inter, n_blk_in, bs_shift, swiglu_alpha, swiglu_beta,
        swiglu_limit, static_cast<int>(k));
  }
  hipLaunchKernelGGL(HIP_KERNEL_NAME(qmoe_quant_act_u2_kernel<64, float>),
                     dim3(n_blk_mid, slots), dim3(64), 0, s,
                     static_cast<const float*>(act_out),
                     static_cast<int8_t*>(a_qb_mid),
                     static_cast<float*>(a_scale_mid),
                     static_cast<int32_t*>(a_sum_mid), inter, bs, n_blk_mid);
  {
    constexpr int rows = 32 / kFc2Lpr * kWaves;
    hipLaunchKernelGGL(
        HIP_KERNEL_NAME(qmoe_decode_fc2_dp4a_u2_kernel<kFc2Lpr, kWaves>),
        dim3((hidden + rows - 1) / rows, slots), dim3(kWaves * 32), 0, s,
        static_cast<const int8_t*>(a_qb_mid),
        static_cast<const float*>(a_scale_mid),
        static_cast<const int32_t*>(a_sum_mid),
        static_cast<const int32_t*>(expert_indices),
        static_cast<const __half*>(expert_weights),
        static_cast<const uint8_t*>(fc2_weights),
        static_cast<const __half*>(fc2_scales),
        static_cast<const uint8_t*>(fc2_zero_points),
        static_cast<const __half*>(fc2_bias), static_cast<float*>(slot_buf),
        inter, hidden, n_blk_mid, bs_shift);
  }
  hipLaunchKernelGGL(qmoe_decode_reduce_kernel,
                     dim3((hidden + kBlock - 1) / kBlock, T), dim3(kBlock), 0, s,
                     static_cast<const float*>(slot_buf),
                     static_cast<__half*>(output), hidden, static_cast<int>(k));
  hipError_t e = hipGetLastError();
  if (e != hipSuccess) {
    fprintf(stderr, "[custom_kernels] hip_qmoe_decode_fused_dp4a_u2 failed: %s\n",
            hipGetErrorString(e));
    return static_cast<int>(e);
  }
  return 0;
}
