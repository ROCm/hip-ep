// SPDX-License-Identifier: MIT
// Native FP16 adaptation of the METIS Ring implementations supplied by the
// contributor. WMMA score ownership and V swizzle derive from hip-ep v8x (MIT).

#include "hip_custom_kernels.h"
#include "hip_arch_compat.h"
#include <cmath>
#include <cstdint>
#include <cstring>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#pragma clang fp contract(off)

// Shared by workspace sizing and dispatch; measured for gfx1151 B1/H24/G4/D256.
static int ring_decode_partitions(int total) {
  if (total <= 32) return 1;
  if (total <= 128) return 4;
  if (total <= 1024) return 8;
  if (total <= 8192) return 24;
  if (total <= 65664) return 48;
  return 96;
}

#if HIP_EP_RING_DEVICE_ENABLED
namespace {
struct RingTensor {
  void *data;
  int64_t shape[4], stride[4];
};
struct RingCall {
  static constexpr bool stats = false, packed = false;
  RingTensor tensors[4];
  int64_t B, Q, P;
  void *workspace;
  hipStream_t stream;
};
template <bool Packed> struct RingStatsCall : RingCall {
  static constexpr bool stats = true, packed = Packed;
  float *lse;
  const float *cbk, *cbv;
  int capacity;
};
RingCall make_call(int heads, hipStream_t stream, const void *q, const void *k,
                   const void *v, void *o, int nq, int past, int capacity,
                   void *workspace) {
  RingCall c{};
  c.B = 1;
  c.Q = nq;
  c.P = past;
  c.workspace = workspace;
  c.stream = stream;
  const void *pointers[] = {q, k, v, o};
  for (int i = 0; i < 4; ++i) {
    auto &t = c.tensors[i];
    t.data = const_cast<void *>(pointers[i]);
    t.shape[0] = 1;
    t.shape[1] = (i == 1 || i == 2) ? 4 : heads;
    t.shape[2] = (i == 1 || i == 2) ? past + nq : nq;
    t.shape[3] = 256;
    t.stride[3] = 1;
    t.stride[2] = (i == 1 || i == 2) ? 256 : heads * 256;
    t.stride[1] = (i == 1 || i == 2) ? int64_t(capacity) * 256 : 256;
    t.stride[0] = (i == 1 || i == 2) ? int64_t(capacity) * 4 * 256
                                     : int64_t(nq) * heads * 256;
  }
  return c;
}
namespace prefill {
// KV-outer Ring: parallel Q-tile consumers share one LDS KV tile. FP16
// online attention, gfx1151 and gfx1201. Natural-log softmax and expf only. Transposed WMMA
// score ownership and V swizzle informed by hip-ep v8x (MIT).

constexpr int QT = 2;
using I = int64_t;
using U = uint16_t;
constexpr int Frag = HIPDNN_WMMA_FRAG_ELEMS;
using Input = short __attribute__((ext_vector_type(Frag)));
using F8 = float __attribute__((ext_vector_type(8)));
using Halves = _Float16 __attribute__((ext_vector_type(Frag)));
__device__ __forceinline__ F8 ring_fp16_wmma(Input a, Input b, F8 c) {
#if HIPDNN_HAS_WMMA
  return HIPDNN_WMMA_F32_16X16X16_F16(__builtin_bit_cast(Halves, a),
                                      __builtin_bit_cast(Halves, b), c);
#else
#if defined(__HIP_DEVICE_COMPILE__)
#error "Ring requires wave32 WMMA support"
#endif
  return c; // Host compilation pass.
#endif
}
using Pack = U __attribute__((ext_vector_type(16), aligned(16)));
constexpr int ND = 2, KV = 16, D = 256, HK = 4, DT = D / (16 * ND), KS = D + 8,
              VS = KV + 8, KT = KV / 16;
static_assert(D % (16 * ND) == 0 && KV % 16 == 0, "WMMA geometry");
__device__ U narrow(float x) { return __half_as_ushort(__float2half_rn(x)); }
__device__ I at(const RingTensor &t, int h, I r, int d) {
  return h * t.stride[1] + r * t.stride[2] + d * t.stride[3];
}
__device__ U raw(const RingTensor &t, int h, I r, int d) {
  return static_cast<const U *>(t.data)[at(t, h, r, d)];
}
__device__ int swizzle(int d, int k) {
  // gfx12 uses contiguous halves for both the accumulator and PV input.
  if constexpr (HIPDNN_WMMA_GFX12)
    return k;
  return (k & ~15) | (((k ^ d) & 1) << 3) | ((k & 15) >> 1);
}
template <int HB, typename Call>
__global__ __launch_bounds__(32 * ND * HB * QT) void ring_kv_outer_parallel(Call c) {
  constexpr int HQ = HK * HB, NT = 32 * ND * HB * QT;
  int tid = threadIdx.x,
      lh = __builtin_amdgcn_readfirstlane((tid / (32 * ND)) % HB),
      dw = __builtin_amdgcn_readfirstlane((tid / 32) % ND), lane = tid % 16,
      par = (tid % 32) / 16;
  const int koff = hipdnn_wmma_k_off(par);
  // Longest causal queries first, adjacent heads reuse one KV group in cache.
  int qi = __builtin_amdgcn_readfirstlane(tid / (32 * ND * HB));
  int nqtiles = (c.Q + 16 * QT - 1) / (16 * QT), bid = blockIdx.x;
  int group = bid / nqtiles, h = group * HB + lh;
  I base = (nqtiles - 1 - bid % nqtiles) * 16 * QT, q0 = base + qi * 16,
    q = q0 + lane, C = c.tensors[1].shape[2], end = C;
  I stop = C < c.P + base + 16 * QT ? C : c.P + base + 16 * QT;
  stop = Call::packed ? end : (stop < end ? stop : end);
  __shared__ __align__(16) U key[KV][KS], value[D][VS];
  __shared__ F8 partial[QT][HB][ND][KT][32];
  Input qr[DT];
  F8 out[DT];
  float maximum = -INFINITY, denom = 0;
  _Pragma("unroll") for (int t = 0; t < DT; ++t) {
    out[t] = F8{};
    qr[t] = Input{};
    if (q < c.Q) {
      const U *ptr = static_cast<const U *>(c.tensors[0].data) +
                     at(c.tensors[0], h, q, (dw * DT + t) * 16 + koff);
      if (c.tensors[0].stride[3] == 1 && uintptr_t(ptr) % alignof(Input) == 0)
        qr[t] = *reinterpret_cast<const Input *>(ptr);
      else
        _Pragma("unroll") for (int j = 0; j < Frag; ++j) qr[t][j] =
            short(raw(c.tensors[0], h, q, (dw * DT + t) * 16 + koff + j));
    }
  }

  constexpr int CHUNKS = KV * (D / 16), PER = (2 * CHUNKS + NT - 1) / NT,
                PF = PER < 2 ? PER : 2;
  Pack pending[PF];
  auto prefetch = [&](I k0, int base, int n) {
    _Pragma("unroll") for (int r = 0; r < n; ++r) {
      int z = tid + (base + r) * NT;
      bool isk = z < CHUNKS;
      int j = isk ? z : z - CHUNKS;
      int kr = isk ? j / (D / 16) : j % KV,
          d = (isk ? j % (D / 16) : j / KV) * 16;
      Pack pack{};
      if (z < 2 * CHUNKS && k0 + kr < C && k0 + kr < end) {
        const RingTensor &src = c.tensors[isk ? 1 : 2];

        if constexpr (Call::packed) {
          const auto *row = static_cast<const uint32_t *>(src.data) +
              (int64_t(group) * c.capacity + k0 + kr) * 33;
          // Match rotated-Q staging's power-of-two scaling. Restore the
          // QK factor below and V after inverse rotation in join_append.
          const float norm = __uint_as_float(row[0]) * 0.0625f;
          const float *book = isk ? c.cbk : c.cbv;
          _Pragma("unroll") for (int w = 0; w < 2; ++w) {
            uint32_t codes = row[1 + d / 8 + w];
            _Pragma("unroll") for (int e = 0; e < 8; ++e)
              pack[w * 8 + e] = narrow(norm * book[(codes >> (4 * e)) & 15]);
          }
        } else {
        const U *ptr =
            static_cast<const U *>(src.data) + at(src, group, k0 + kr, d);
        if (src.stride[3] == 1 && uintptr_t(ptr) % 16 == 0)
          pack = *reinterpret_cast<const Pack *>(ptr);
        else
          _Pragma("unroll") for (int e = 0; e < 16; ++e) pack[e] =
              raw(src, group, k0 + kr, d + e);
        }
      }
      pending[r] = pack;
    }
  };
  auto commit = [&](int base, int n) {
    _Pragma("unroll") for (int r = 0; r < n; ++r) {
      int z = tid + (base + r) * NT;
      if (z < CHUNKS) {
        _Pragma("unroll") for (int e = 0; e < 16; ++e)
            key[z / (D / 16)][(z % (D / 16)) * 16 + e] = pending[r][e];
      } else if (z < 2 * CHUNKS) {
        int j = z - CHUNKS;
        _Pragma("unroll") for (int e = 0; e < 16; ++e) {
          int d = (j / KV) * 16 + e;
          value[d][swizzle(d, j % KV)] = pending[r][e];
        }
      }
    }
  };
  if (0 < stop)
    prefetch(0, 0, PF);
  for (I k0 = 0; k0 < stop; k0 += KV) {
    commit(0, PF);
    _Pragma("unroll 1") for (int r = PF; r < PER; ++r) {
      prefetch(k0, r, 1);
      commit(r, 1);
    }
    __syncthreads();
    if (k0 + KV < stop)
      prefetch(k0 + KV, 0, PF);
    F8 s[KT];
    _Pragma("unroll") for (int kt = 0; kt < KT; ++kt) {
      s[kt] = F8{};
      _Pragma("unroll") for (int t = 0; t < DT; ++t) {
        Input kr;
        _Pragma("unroll") for (int j = 0; j < Frag; ++j) kr[j] =
            short(key[kt * 16 + lane][(dw * DT + t) * 16 + koff + j]);
        s[kt] = ring_fp16_wmma(kr, qr[t], s[kt]);
      }
      if constexpr (ND > 1)
        partial[qi][lh][dw][kt][tid % 32] = s[kt];
    }
    if constexpr (ND > 1) {
      __syncthreads();
      _Pragma("unroll") for (int w = 0; w < ND; ++w) if (w != dw) {
        _Pragma("unroll") for (int kt = 0; kt < KT; ++kt) s[kt] +=
            partial[qi][lh][w][kt][tid % 32];
      }
    }
    float m = -INFINITY;
    _Pragma("unroll") for (int kt = 0; kt < KT; ++kt)
        _Pragma("unroll") for (int e = 0; e < 8; ++e) {
      I k = k0 + kt * 16 + hipdnn_wmma_acc_row(par, e);
      float x = s[kt][e] * (Call::packed ? 16.f : 0.0625f);
      if (k >= end || k >= C || (!Call::packed && k > c.P + q))
        x = -INFINITY;
      s[kt][e] = x;
      m = fmaxf(m, x);
    }
    m = fmaxf(m, __shfl_xor(m, 16, 32));
    float next = fmaxf(maximum, m),
          alpha = next == maximum
                      ? 1.f
                      : (maximum == -INFINITY ? 0.f : expf(maximum - next)),
          sum = 0;
    // Scale the numerator by an exact power of two so small probabilities
    // remain normal FP16 inputs to WMMA. Contributions below that range use
    // FP32 PV below instead of being rounded away (or flushed by WMMA).
    constexpr float probability_scale = 32768.f;
    constexpr float min_normal_half = 0x1p-14f;
    bool has_tail = false;
    Input prob[KT];
    _Pragma("unroll") for (int kt = 0; kt < KT; ++kt) {
      U own[8];
      _Pragma("unroll") for (int e = 0; e < 8; ++e) {
        float p = next == -INFINITY ? 0.f : expf(s[kt][e] - next);
        sum += p;
        float scaled = p * probability_scale;
        float tail = scaled > 0.f && scaled < min_normal_half ? scaled : 0.f;
        has_tail |= tail != 0.f;
        s[kt][e] = tail;
        own[e] = narrow(tail != 0.f ? 0.f : scaled);
      }
#if HIPDNN_WMMA_GFX12
      _Pragma("unroll") for (int j = 0; j < Frag; ++j)
        prob[kt][j] = short(own[j]);
#else
      // Gfx11 WMMA: even/odd keys in separate half waves. Exchange packed
      // pairs.
      _Pragma("unroll") for (int j = 0; j < 4; ++j) {
        unsigned pack = unsigned(own[2 * j]) | (unsigned(own[2 * j + 1]) << 16);
        unsigned other = __shfl_xor(pack, 16, 32);
        prob[kt][2 * j] = short(pack);
        prob[kt][2 * j + 1] = short(pack >> 16);
        prob[kt][8 + 2 * j] = short(other);
        prob[kt][9 + 2 * j] = short(other >> 16);
      }
#endif
    }
    sum += __shfl_xor(sum, 16, 32);
    denom = denom * alpha + sum;
    maximum = next;
    if (__any(alpha != 1.f)) {
      _Pragma("unroll") for (int t = 0; t < DT; ++t) out[t] *= alpha;
    }
    _Pragma("unroll") for (int t = 0; t < DT; ++t) {
      _Pragma("unroll") for (int kt = 0; kt < KT; ++kt) {
        Input vr;
        _Pragma("unroll") for (int j = 0; j < Frag; ++j) vr[j] =
            short(value[(dw * DT + t) * 16 + lane][kt * 16 + koff + j]);
        out[t] = ring_fp16_wmma(vr, prob[kt], out[t]);
      }
    }
    if (__any(has_tail)) {
      _Pragma("unroll") for (int kt = 0; kt < KT; ++kt) {
        _Pragma("unroll") for (int k = 0; k < 16; ++k) {
          int owner = HIPDNN_WMMA_GFX12 ? k / 8 : k % 2;
          int index = HIPDNN_WMMA_GFX12 ? k % 8 : k / 2;
          float own = s[kt][index], other = __shfl_xor(own, 16, 32);
          float weight = owner == par ? own : other;
          if (__any(weight != 0.f)) {
            _Pragma("unroll") for (int t = 0; t < DT; ++t)
                _Pragma("unroll") for (int e = 0; e < 8; ++e) {
              int d = (dw * DT + t) * 16 + hipdnn_wmma_acc_row(par, e);
              float v = __half2float(__ushort_as_half(
                  value[d][kt * 16 + swizzle(d, k)]));
              out[t][e] = fmaf(weight, v, out[t][e]);
            }
          }
        }
      }
    }
    __syncthreads();
  }
  if (q < c.Q) {
    _Pragma("unroll") for (int t = 0; t < DT; ++t)
        _Pragma("unroll") for (int e = 0; e < 8; ++e) {
      int d = (dw * DT + t) * 16 + hipdnn_wmma_acc_row(par, e);

      if constexpr (Call::stats) {
        static_cast<float *>(c.tensors[3].data)[(q * HQ + h) * D + d] =
            out[t][e] / (denom * 32768.f);
        if (d == 0)
          c.lse[q * HQ + h] = maximum + logf(denom);
      } else {
      static_cast<U *>(c.tensors[3].data)[(q * HQ + h) * D + d] =
          narrow(out[t][e] / (denom * 32768.f));
      }
    }
  }
}

template <typename Call>
void launch(Call c) {
  const dim3 grid(((c.Q + 31) / 32) * HK);
  if (c.tensors[0].shape[1] == 16)
    hipLaunchKernelGGL((ring_kv_outer_parallel<4, Call>), grid,
                       dim3(32 * ND * 4 * QT), 0, c.stream, c);
  else
    hipLaunchKernelGGL((ring_kv_outer_parallel<6, Call>), grid,
                       dim3(32 * ND * 6 * QT), 0, c.stream, c);
}
} // namespace prefill
namespace decode {
using I = int64_t;
using U = uint16_t;
constexpr int D = 256, NT = 128;
__device__ U narrow(float x) { return __half_as_ushort(__float2half_rn(x)); }
// One wave per query head shares each K/V tile across the grouped heads.
// Keep probabilities and weighted accumulation in FP32, including tiny weights.
template<int TILE> __global__ __launch_bounds__(192)
void scan(RingCall c, int parts) {
  int tid=threadIdx.x, lane=tid%32, head=blockIdx.x*(blockDim.x/32)+tid/32;
  int total=int(c.P)+1, group=blockIdx.x;
  int span=((total+parts-1)/parts+TILE-1)/TILE*TILE;
  int begin=blockIdx.y*span, end=min(begin+span,total);
  __shared__ __align__(16) __half keys[TILE*256], values[TILE*256];
  const __half *q=static_cast<const __half*>(c.tensors[0].data)+head*256;
  const __half *k=static_cast<const __half*>(c.tensors[1].data)+group*c.tensors[1].stride[1];
  const __half *v=static_cast<const __half*>(c.tensors[2].data)+group*c.tensors[2].stride[1];
  float qr[8], out[8]={}, maximum=-INFINITY, denominator=0;
  #pragma unroll
  for(int e=0;e<8;e++) qr[e]=__half2float(q[lane*8+e]);
  for(int base=begin;base<end;base+=TILE) {
    int count=min(TILE,end-base);
    for(int j=tid;j<count*32;j+=blockDim.x) {
      reinterpret_cast<int4*>(keys)[j]=reinterpret_cast<const int4*>(k+base*256)[j];
      reinterpret_cast<int4*>(values)[j]=reinterpret_cast<const int4*>(v+base*256)[j];
    }
    __syncthreads();
    for(int t=0;t<count;t++) {
      float dot=0;
      #pragma unroll
      for(int e=0;e<8;e+=2) {
        float2 kk=__half22float2(*reinterpret_cast<const __half2*>(keys+t*256+lane*8+e));
        dot=fmaf(qr[e],kk.x,dot);
        dot=fmaf(qr[e+1],kk.y,dot);
      }
      #pragma unroll
      for(int offset=16;offset>0;offset>>=1) dot+=__shfl_xor(dot,offset,32);
      float score=dot*0.0625f;
      float next=fmaxf(maximum,score);
      float probability=expf(score-next);
      if(next==maximum) {
        denominator+=probability;
        #pragma unroll
        for(int e=0;e<8;e+=2) {
          float2 vv=__half22float2(*reinterpret_cast<const __half2*>(values+t*256+lane*8+e));
          out[e]=fmaf(probability,vv.x,out[e]);
          out[e+1]=fmaf(probability,vv.y,out[e+1]);
        }
      } else {
        float alpha=expf(maximum-next);
        denominator=fmaf(alpha,denominator,probability);
        #pragma unroll
        for(int e=0;e<8;e+=2) {
          float2 vv=__half22float2(*reinterpret_cast<const __half2*>(values+t*256+lane*8+e));
          out[e]=fmaf(probability,vv.x,alpha*out[e]);
          out[e+1]=fmaf(probability,vv.y,alpha*out[e+1]);
        }
      }
      maximum=next;
    }
    __syncthreads();
  }
  float *state=parts>1 ? static_cast<float*>(c.workspace)+(size_t(head)*parts+blockIdx.y)*258 : nullptr;
  if(parts>1 && lane==0) {state[256]=maximum;state[257]=denominator;}
  #pragma unroll
  for(int e=0;e<8;e++) {
    int d=lane*8+e;
    if(parts>1) state[d]=out[e];
    else static_cast<__half*>(c.tensors[3].data)[head*256+d]=__float2half_rn(out[e]/denominator);
  }
}
__global__ void ring_decode_merge(RingCall c, int parts) {
  constexpr int O = D / NT;
  int tid = threadIdx.x;
  float *state =
      static_cast<float *>(c.workspace) + I(blockIdx.x) * parts * (D + 2);
  __shared__ float weights[96], denominator;
  if (tid == 0) {
    float maximum = -INFINITY, total = 0.f;
    bool bad = false;
    for (int p = 0; p < parts; ++p) {
      float x = state[p * (D + 2) + D];
      bad |= isnan(x);
      maximum = fmaxf(maximum, x);
    }
    for (int p = 0; p < parts; ++p) {
      float x = state[p * (D + 2) + D];
      float w = x == -INFINITY ? 0.f : expf(x - maximum);
      weights[p] = bad ? NAN : w;
      total += weights[p] * state[p * (D + 2) + D + 1];
    }
    denominator = total;
  }
  __syncthreads();
#pragma unroll
  for (int j = 0; j < O; ++j) {
    float out = 0.f;
    int d = tid + j * NT;
    for (int p = 0; p < parts; ++p)
      out += weights[p] * state[p * (D + 2) + d];
    static_cast<U *>(c.tensors[3].data)[I(blockIdx.x) * D + d] =
        narrow(out / denominator);
  }
}

static int ring_decode_launch(RingCall c) {
  int heads = int(c.tensors[0].shape[1]);
  int total = int(c.P + c.Q), parts = ring_decode_partitions(total);
  if (total <= 8192)
    hipLaunchKernelGGL((scan<16>), dim3(4, parts), dim3(heads / 4 * 32), 0, c.stream, c, parts);
  else
    hipLaunchKernelGGL((scan<8>), dim3(4, parts), dim3(heads / 4 * 32), 0, c.stream, c, parts);
  if (hipPeekAtLastError() != hipSuccess) return int(hipGetLastError());
  if (parts > 1)
    hipLaunchKernelGGL(ring_decode_merge, dim3(heads), dim3(NT), 0, c.stream, c, parts);
  return int(hipGetLastError());
}
} // namespace decode
} // namespace
#endif

extern "C" HIP_KERNEL_API int hip_gqa_ring_device_supported() {
#if HIP_EP_RING_DEVICE_ENABLED
  int device = -1;
  if (hipGetDevice(&device) != hipSuccess)
    return 0;
  // Cache per calling thread and active device, not process-wide device zero.
  static thread_local int previous = -1;
  static thread_local bool supported = false;
  if (previous != device) {
    hipDeviceProp_t props{};
    if (hipGetDeviceProperties(&props, device) != hipSuccess)
      return 0;
    supported = (std::strncmp(props.gcnArchName, "gfx1151", 7) == 0 ||
                 std::strncmp(props.gcnArchName, "gfx1201", 7) == 0) &&
                (props.gcnArchName[7] == '\0' || props.gcnArchName[7] == ':');
    previous = device;
  }
  return supported;
#else
  return 0;
#endif
}

extern "C" HIP_KERNEL_API size_t hip_gqa_ring_workspace(int nq, int total) {
  return hip_gqa_ring_workspace_v2(24, nq, total);
}

extern "C" HIP_KERNEL_API size_t hip_gqa_ring_workspace_v2(int heads, int nq,
                                                           int total) {
  if ((heads != 16 && heads != 24) || nq != 1 || total < 1 ||
      total > HIP_EP_RING_MAX_KV_LENGTH)
    return 0;
  const int parts = ring_decode_partitions(total);
  return parts == 1 ? 0 : size_t(heads) * parts * 258 * sizeof(float);
}

extern "C" HIP_KERNEL_API int
hip_gqa_ring_attention(void *stream_ptr, const void *q, const void *k,
                       const void *v, void *o, int nq, int past, int capacity,
                       void *workspace, size_t workspace_bytes) {
  return hip_gqa_ring_attention_v2(24, stream_ptr, q, k, v, o, nq, past,
                                   capacity, workspace, workspace_bytes);
}

extern "C" HIP_KERNEL_API int
hip_gqa_ring_attention_v2(int heads, void *stream_ptr, const void *q,
                          const void *k, const void *v, void *o, int nq,
                          int past, int capacity, void *workspace,
                          size_t workspace_bytes) {
#if HIP_EP_RING_DEVICE_ENABLED
  if ((heads != 16 && heads != 24) || !q || !k || !v || !o || nq < 1 ||
      nq > HIP_EP_RING_MAX_QUERY_LENGTH || past < 0 ||
      past > HIP_EP_RING_MAX_KV_LENGTH - nq || capacity < past + nq ||
      !hip_gqa_ring_device_supported())
    return int(hipErrorInvalidValue);
  const size_t needed = hip_gqa_ring_workspace_v2(heads, nq, past + nq);
  if (needed && (!workspace || workspace_bytes < needed))
    return int(hipErrorInvalidValue);
  hipStream_t stream = static_cast<hipStream_t>(stream_ptr);
  RingCall c =
      make_call(heads, stream, q, k, v, o, nq, past, capacity, workspace);
  (void)hipGetLastError();
  if (nq == 1)
    return decode::ring_decode_launch(c);
  prefill::launch(c);
  return int(hipGetLastError());
#else
  return int(hipErrorNotSupported);
#endif
}

// Attention-only helper. Prefix inputs are packed BNSD, suffix inputs BSHD.
// Both outputs and natural-log softmax normalizers remain FP32 for the join.
extern "C" HIP_KERNEL_API int hip_gqa_ring_tq4_prefill(
    void *stream_ptr, const void *qr, const void *q, const void *pk,
    const void *pv, const void *k, const void *v, float *prefix, float *suffix,
    float *prefix_lse, float *suffix_lse, int count, int start, int past,
    int capacity, const float *cbk, const float *cbv) {
  return hip_gqa_ring_tq4_prefill_v2(24, stream_ptr, qr, q, pk, pv, k, v,
                                     prefix, suffix, prefix_lse, suffix_lse,
                                     count, start, past, capacity, cbk, cbv);
}

extern "C" HIP_KERNEL_API int hip_gqa_ring_tq4_prefill_v2(
    int heads, void *stream_ptr, const void *qr, const void *q, const void *pk,
    const void *pv, const void *k, const void *v, float *prefix, float *suffix,
    float *prefix_lse, float *suffix_lse, int count, int start, int past,
    int capacity, const float *cbk, const float *cbv) {
#if HIP_EP_TURBOQUANT_ENABLED && HIP_EP_RING_DEVICE_ENABLED
  if ((heads != 16 && heads != 24) || !qr || !q || !pk || !pv || !k || !v ||
      !prefix || !suffix || !prefix_lse || !suffix_lse || !cbk || !cbv ||
      count < 1 || count > 128 || start < 0 ||
      start > HIP_EP_RING_MAX_QUERY_LENGTH - count || past < 1 ||
      capacity < 1 || capacity > 262144 || past > capacity - start - count ||
      !hip_gqa_ring_device_supported())
    return int(hipErrorInvalidValue);
  auto stream = static_cast<hipStream_t>(stream_ptr);
  RingStatsCall<true> p{};
  static_cast<RingCall &>(p) = make_call(heads, stream, qr, pk, pv, prefix,
                                         count, past, capacity, nullptr);
  p.tensors[1].shape[2] = p.tensors[2].shape[2] = past;
  p.lse = prefix_lse;
  p.cbk = cbk;
  p.cbv = cbv;
  p.capacity = capacity;
  RingStatsCall<false> t{};
  static_cast<RingCall &>(t) = make_call(heads, stream, q, k, v, suffix,
                                        count, start, start + count, nullptr);
  for (int i = 1; i <= 2; ++i) {
    t.tensors[i].stride[1] = 256;
    t.tensors[i].stride[2] = 4 * 256;
  }
  t.lse = suffix_lse;
  (void)hipGetLastError();
  prefill::launch(p);
  if (hipGetLastError() != hipSuccess)
    return -1;
  prefill::launch(t);

  return int(hipGetLastError());
#else
  return int(hipErrorNotSupported);
#endif
}
