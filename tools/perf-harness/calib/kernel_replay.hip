/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include "hip_custom_kernels.h"

extern "C" int hip_qmoe_replay_fc2(
    void *, int, const void *, const void *, const void *, const void *,
    const void *, const void *, const void *, void *);

namespace {
void check(hipError_t rc) {
  if (rc != hipSuccess)
    throw std::runtime_error(hipGetErrorString(rc));
}

template <typename T> class Buffer {
public:
  explicit Buffer(size_t count = 0) {
    if (count)
      check(hipMalloc(&ptr_, count * sizeof(T)));
  }
  ~Buffer() {
    if (ptr_)
      (void)hipFree(ptr_);
  }
  Buffer(const Buffer &) = delete;
  Buffer &operator=(const Buffer &) = delete;
  T *get() const { return ptr_; }

private:
  T *ptr_ = nullptr;
};

class Clock {
public:
  Clock() {
    check(hipEventCreate(&start_));
    check(hipEventCreate(&end_));
  }
  ~Clock() {
    (void)hipEventDestroy(start_);
    (void)hipEventDestroy(end_);
  }
  template <typename Launch>
  float time(hipStream_t stream, const Launch &launch, int config, int first,
             int count, int sets) {
    check(hipEventRecord(start_, stream));
    for (int i = 0; i < count; ++i)
      launch(config, (first + i) % sets);
    check(hipEventRecord(end_, stream));
    check(hipEventSynchronize(end_));
    float ms = 0;
    check(hipEventElapsedTime(&ms, start_, end_));
    return ms * 1000 / count;
  }

private:
  hipEvent_t start_{}, end_{};
};

// Device and scalar reference use the same deterministic inputs. Padding
// bytes are initialized but never used by the scalar reference.
__host__ __device__ unsigned mix(unsigned x) {
  x ^= x >> 16;
  x *= 0x7feb352dU;
  x ^= x >> 15;
  x *= 0x846ca68bU;
  return x ^ (x >> 16);
}
__host__ __device__ float halfValue(unsigned i, unsigned seed) {
  return (static_cast<int>(mix(i + seed) % 127) - 63) * (1.0f / 128);
}
__host__ __device__ unsigned char weightByte(unsigned i, unsigned seed) {
  return static_cast<unsigned char>(mix(i + seed));
}
__host__ __device__ float scaleValue(unsigned i, unsigned seed) {
  return ((mix(i + seed) % 31) + 1) * (1.0f / 2048);
}
__host__ __device__ signed char int8Value(unsigned i, unsigned seed) {
  return static_cast<signed char>(static_cast<int>(mix(i + seed) % 255) - 127);
}

template <typename T> __global__ void fill(T *ptr, size_t size, unsigned seed, bool scale) {
  const size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= size)
    return;
  if constexpr (std::is_same_v<T, __half>)
    ptr[i] = __float2half(scale ? scaleValue(i, seed) : halfValue(i, seed));
  else if constexpr (std::is_same_v<T, float>)
    ptr[i] = scaleValue(i, seed);
  else if constexpr (std::is_same_v<T, signed char>)
    ptr[i] = int8Value(i, seed);
  else
    ptr[i] = weightByte(i, seed);
}

template <typename T>
void initialize(T *ptr, size_t size, unsigned seed, bool scale, hipStream_t stream) {
  fill<<<(size + 255) / 256, 256, 0, stream>>>(ptr, size, seed, scale);
  check(hipGetLastError());
}

__global__ void compare(const __half *ref, const __half *actual, size_t n,
                        float atol, float rtol, unsigned *failures) {
  size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    float a = __half2float(actual[i]), b = __half2float(ref[i]);
    if (!(fabsf(a - b) <= atol + rtol * fabsf(b)))
      atomicAdd(failures, 1U);
  }
}

bool compareGpu(const __half *ref, const __half *actual, size_t n, float atol,
                float rtol, hipStream_t stream) {
  Buffer<unsigned> failures(1);
  check(hipMemsetAsync(failures.get(), 0, sizeof(unsigned), stream));
  compare<<<(n + 255) / 256, 256, 0, stream>>>(ref, actual, n, atol, rtol, failures.get());
  check(hipGetLastError());
  check(hipStreamSynchronize(stream));
  unsigned count = 0;
  check(hipMemcpy(&count, failures.get(), sizeof(count), hipMemcpyDeviceToHost));
  return count == 0;
}

int nibble(unsigned char byte, int i) {
  return ((i & 1) ? byte >> 4 : byte & 15) - 8;
}

constexpr int M = 8192, K = 2048, GS = 32;
constexpr int FC2_H = 2048, FC2_I = 512, E = 256, TOP = 8;
constexpr int EXPERT_SETS = E / TOP;
constexpr unsigned A_SEED = 17, B_SEED = 53, S_SEED = 61;
// Match the grouped MatMulNBits numeric test and the fused QMoE kernel test.
constexpr float WMMA_ATOL = 0.05f, WMMA_RTOL = 0.01f;
constexpr float FC2_ATOL = 0.0005f, FC2_RTOL = 0.005f;

struct Projection {
  int n, b_row, sets;
  Buffer<unsigned char> b;
  Buffer<__half> scale, result, reference;
  Projection(int width, int stride, int slots, hipStream_t stream)
      : n(width), b_row(stride), sets(slots), b(size_t(width) * stride * slots),
        scale(size_t(width) * (K / GS) * slots), result(size_t(M) * width),
        reference(size_t(M) * width) {
    initialize(b.get(), size_t(n) * b_row * sets, B_SEED + n, false, stream);
    initialize(scale.get(), size_t(n) * (K / GS) * sets, S_SEED + n, true, stream);
  }

  void launch(hipStream_t stream, int cfg, const __half *a, __half *output, int set) const {
    const int rc = hip_matmul_nbits_u4_wmma_run_config(
        stream, cfg, M, n, K, GS, a, K, b.get() + size_t(set) * n * b_row,
        scale.get() + size_t(set) * n * (K / GS), nullptr, output, n, b_row);
    if (rc)
      throw std::runtime_error("unsupported WMMA config " + std::to_string(cfg) +
                               " (" + std::to_string(rc) + ")");
  }

  bool scalarCheck(int set) const {
    // Distributed samples check the stock GPU result against independent
    // row-major INT4 decoding and scalar accumulation.
    for (unsigned i = 0; i < 32; ++i) {
      int m = mix(i + 337) % M, col = mix(i + 711) % n;
      float expected = 0;
      for (int k = 0; k < K; ++k) {
        size_t a_off = (size_t(set) * M + m) * K + k;
        size_t b_off = (size_t(set) * n + col) * b_row + k / 2;
        size_t s_off = (size_t(set) * n + col) * (K / GS) + k / GS;
        expected += halfValue(a_off, A_SEED) *
                    nibble(weightByte(b_off, B_SEED + n), k) *
                    scaleValue(s_off, S_SEED + n);
      }
      __half got;
      check(hipMemcpy(&got, reference.get() + size_t(m) * n + col,
                      sizeof(got), hipMemcpyDeviceToHost));
      if (!(std::abs(__half2float(got) - expected) <= WMMA_ATOL + WMMA_RTOL * std::abs(expected)))
        return false;
    }
    return true;
  }
};

struct Fc2 {
  static constexpr int groups = FC2_I / GS;
  Buffer<signed char> a{size_t(EXPERT_SETS) * TOP * FC2_I};
  Buffer<float> as{size_t(EXPERT_SETS) * TOP * groups};
  Buffer<__half> es{TOP};
  Buffer<int> ids{E};
  Buffer<unsigned char> b{size_t(E) * FC2_H * (FC2_I / 2)};
  Buffer<__half> scale{size_t(E) * FC2_H * groups};
  Buffer<__half> bias;
  Buffer<__half> result{FC2_H}, reference{FC2_H};
  explicit Fc2(hipStream_t stream, bool with_bias)
      : bias(with_bias ? size_t(E) * FC2_H : 0) {
    initialize(a.get(), size_t(EXPERT_SETS) * TOP * FC2_I, A_SEED, false, stream);
    initialize(as.get(), size_t(EXPERT_SETS) * TOP * groups, A_SEED, true, stream);
    initialize(b.get(), size_t(E) * FC2_H * (FC2_I / 2), B_SEED, false, stream);
    initialize(scale.get(), size_t(E) * FC2_H * groups, S_SEED, true, stream);
    if (bias.get())
      initialize(bias.get(), size_t(E) * FC2_H, 97, false, stream);
    int experts[E];
    __half mix_weights[TOP];
    for (int i = 0; i < E; ++i)
      experts[i] = (i * 73 + 19) % E;
    for (int i = 0; i < TOP; ++i)
      mix_weights[i] = __float2half((i + 1) / 36.0f);
    check(hipStreamSynchronize(stream));
    check(hipMemcpy(ids.get(), experts, sizeof(experts), hipMemcpyHostToDevice));
    check(hipMemcpy(es.get(), mix_weights, sizeof(mix_weights), hipMemcpyHostToDevice));
  }

  void launch(hipStream_t stream, int cfg, __half *out, int set) const {
    const int rc = hip_qmoe_replay_fc2(
        stream, cfg, a.get() + size_t(set) * TOP * FC2_I,
        as.get() + size_t(set) * TOP * groups, ids.get() + set * TOP, es.get(),
        b.get(), scale.get(), bias.get(), out);
    if (rc)
      throw std::runtime_error("FC2 replay launch failed: " + std::to_string(rc));
  }

  bool scalarCheck(int set) const {
    std::vector<__half> output(FC2_H);
    check(hipMemcpy(output.data(), reference.get(), FC2_H * sizeof(__half),
                    hipMemcpyDeviceToHost));
    for (int n = 0; n < FC2_H; ++n) {
      float expected = 0;
      for (int j = 0; j < TOP; ++j) {
        const int slot = set * TOP + j;
        const int expert = (slot * 73 + 19) % E;
        const size_t row = size_t(expert) * FC2_H + n;
        float dot = 0;
        for (int g = 0; g < groups; ++g) {
          int sum = 0;
          for (int k = 0; k < GS; ++k) {
            const int bidx = k / 2;
            const int aidx = (bidx / 4) * 8 + (bidx % 4) + (k % 2) * 4;
            unsigned ai = slot * FC2_I + g * GS + aidx;
            unsigned bi = row * (FC2_I / 2) + g * (GS / 2) + bidx;
            sum += int8Value(ai, A_SEED) * nibble(weightByte(bi, B_SEED), k);
          }
          dot += sum * scaleValue(slot * groups + g, A_SEED) *
                       scaleValue(row * groups + g, S_SEED);
        }
        if (bias.get())
          dot += halfValue(row, 97);
        expected += dot * __half2float(__float2half((j + 1) / 36.0f));
      }
      if (!(std::abs(__half2float(output[n]) - expected) <= FC2_ATOL + FC2_RTOL * std::abs(expected)))
        return false;
    }
    return true;
  }
};

template <typename Launch>
void pairs(hipStream_t stream, int base, int alt, int sets, int count, int trials,
           const Launch &launch) {
  Clock clock;
  for (int i = 0; i < 5; ++i) {
    clock.time(stream, launch, base, i, count, sets);
    clock.time(stream, launch, alt, i, count, sets);
  }
  std::puts("pair,order,baseline_us,candidate_us");
  for (int i = 0; i < trials; ++i) {
    float a, b;
    if (i % 2) {
      b = clock.time(stream, launch, alt, i, count, sets);
      a = clock.time(stream, launch, base, i, count, sets);
    } else {
      a = clock.time(stream, launch, base, i, count, sets);
      b = clock.time(stream, launch, alt, i, count, sets);
    }
    std::printf("%d,%s,%.6f,%.6f\n", i, i % 2 ? "BA" : "AB", a, b);
  }
}
} // namespace

int main(int argc, char **argv) {
  try {
    if (argc == 2 && std::string(argv[1]) == "configs") {
      std::puts("id,bm,bn,wt_m,wt_n,bk,swizzle_n,fused,ext,variant");
      for (int id = 0; id < hip_matmul_nbits_u4_wmma_config_count(); ++id) {
        HipMatmulNBitsWmmaConfigDesc d{};
        if (hip_matmul_nbits_u4_wmma_config_desc(id, &d) == 0)
          std::printf("%d,%d,%d,%d,%d,%d,%d,%d,%d,%d\n", id, d.bm, d.bn,
                      d.wt_m, d.wt_n, d.bk, d.swizzle_n, d.fused, d.ext, d.variant);
      }
      return 0;
    }
    if (argc != 8 && argc != 11)
      throw std::runtime_error("usage: kernel-replay CASE BASE ALT hot|rotating TRIALS B_ROW_BYTES BIAS [BASE2 ALT2 B_ROW_BYTES2]");
    std::string name = argv[1], cache = argv[4];
    const int base = std::stoi(argv[2]), alt = std::stoi(argv[3]);
    if (cache != "hot" && cache != "rotating")
      throw std::runtime_error("unknown cache condition");
    const bool rotate = cache == "rotating";
    const int trials = std::stoi(argv[5]), stride = std::stoi(argv[6]);
    hipDeviceProp_t props{};
    check(hipGetDeviceProperties(&props, 0));
    if (std::string(props.gcnArchName).rfind("gfx1201", 0) != 0 || trials < 1)
      throw std::runtime_error("expected gfx1201 and a positive trial count");
    hipStream_t stream;
    check(hipStreamCreate(&stream));
    if (name == "fc2") {
      Fc2 test(stream, std::stoi(argv[7]) != 0);
      const int sets = rotate ? EXPERT_SETS : 1;
      for (int set = 0; set < sets; ++set) {
        test.launch(stream, base, test.reference.get(), set);
        check(hipStreamSynchronize(stream));
        if (!test.scalarCheck(set))
          throw std::runtime_error("FC2 baseline failed scalar reference");
        test.launch(stream, alt, test.result.get(), set);
        if (!compareGpu(test.reference.get(), test.result.get(), FC2_H, FC2_ATOL, FC2_RTOL, stream))
          throw std::runtime_error("FC2 candidate failed numerical comparison");
      }
      pairs(stream, base, alt, sets, EXPERT_SETS, trials,
            [&](int cfg, int set) { test.launch(stream, cfg, test.result.get(), set); });
    } else {
      const bool pair = name == "pair";
      if ((pair && argc != 11) || (!pair && (argc != 8 || (name != "8192" && name != "4096"))))
        throw std::runtime_error("invalid WMMA case");
      const int width = pair ? 8192 : std::stoi(name);
      const int sets = rotate ? 8 : 1;
      const size_t a_size = size_t(M) * K;
      Buffer<__half> a(a_size * sets);
      initialize(a.get(), a_size * sets, A_SEED, false, stream);
      Projection first(width, stride, sets, stream);
      auto verify = [&](Projection &pr, int id_base, int id_alt) {
        for (int set = 0; set < sets; ++set) {
          pr.launch(stream, id_base, a.get() + set * a_size, pr.reference.get(), set);
          check(hipStreamSynchronize(stream));
          if (!pr.scalarCheck(set))
            throw std::runtime_error("WMMA baseline failed scalar reference");
          pr.launch(stream, id_alt, a.get() + set * a_size, pr.result.get(), set);
          if (!compareGpu(pr.reference.get(), pr.result.get(), size_t(M) * pr.n, WMMA_ATOL, WMMA_RTOL, stream))
            throw std::runtime_error("WMMA candidate failed numerical comparison");
        }
      };
      verify(first, base, alt);
      if (pair) {
        Projection second(4096, std::stoi(argv[10]), sets, stream);
        const int base2 = std::stoi(argv[8]), alt2 = std::stoi(argv[9]);
        verify(second, base2, alt2);
        pairs(stream, 0, 1, sets, sets, trials, [&](int candidate, int set) {
          first.launch(stream, candidate ? alt : base, a.get() + set * a_size, first.result.get(), set);
          second.launch(stream, candidate ? alt2 : base2, a.get() + set * a_size, second.result.get(), set);
        });
      } else {
        pairs(stream, base, alt, sets, sets, trials, [&](int cfg, int set) {
          first.launch(stream, cfg, a.get() + set * a_size, first.result.get(), set);
        });
      }
    }
    check(hipStreamDestroy(stream));
    return 0;
  } catch (const std::exception &e) {
    std::fprintf(stderr, "kernel replay: %s\n", e.what());
    return 1;
  }
}
