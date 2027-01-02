/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// Both outputs must agree after the producer stream finishes, even when a
// reused workspace previously contained a different selection or a fallback.
#include "HipTestSupport.h"
#include "hip/native_sampling_abi.h"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <numeric>
#include <vector>

extern "C" int hip_ep_launch_native_greedy_v1(const HipEpNativeSamplingV1 *,
                                              void *);
extern "C" int hip_ep_launch_native_sample_v1(const HipEpNativeSamplingV1 *,
                                              void *);

namespace {
constexpr char kTestName[] = "native_sampling_test";
constexpr size_t kScratchBytes = 192 * 1024;
constexpr int kMaxVocab = 262144;
using hipdnn_ep::test::DeviceBuffer;
using Row = std::vector<__half>;

bool checkHip(hipError_t error, const char *operation) {
  return hipdnn_ep::test::checkHip(error, operation, kTestName);
}

// CPU reference for finite, distinct top scores and draws away from a CDF
// boundary. Ambiguous ranks and draws are tested separately for fallback.
int sample(const Row &row, const HipEpNativeSamplingV1 &r) {
  std::vector<int> ids;
  for (int i = 0; i < static_cast<int>(row.size()); ++i) {
    const auto *end = r.masked + r.mask_count;
    if (std::find(r.masked, end, i) == end)
      ids.push_back(i);
  }
  const auto score = [&](int i) { return __half2float(row[i]); };
  std::partial_sort(ids.begin(), ids.begin() + r.top_k, ids.end(),
                    [&](int a, int b) { return score(a) > score(b); });
  std::vector<float> weights(r.top_k);
  for (int i = 0; i < r.top_k; ++i)
    weights[i] = std::exp((score(ids[i]) - score(ids[0])) / r.temperature);
  const float total = std::accumulate(weights.begin(), weights.end(), 0.f);
  float mass = 0;
  int keep = 0;
  do {
    mass += weights[keep++] / total;
  } while (keep < r.top_k && mass < r.top_p);
  double target = r.draw * mass;
  for (int i = 0; i < keep - 1; ++i) {
    target -= weights[i] / total;
    if (target < 0)
      return ids[i];
  }
  return ids[keep - 1];
}

struct Fixture {
  DeviceBuffer input{kMaxVocab * sizeof(__half)}, scratch{kScratchBytes},
      output{sizeof(int64_t)};
  int32_t *mapped = nullptr;
  hipStream_t stream = nullptr;
  HipEpNativeSamplingV1 r{};

  ~Fixture() {
    if (stream)
      (void)hipStreamDestroy(stream);
    if (mapped)
      (void)hipHostFree(mapped);
  }

  bool init() {
    r.logits = input.get();
    r.logits_name = "logits";
    r.scratch = scratch.get();
    r.scratch_bytes = kScratchBytes;
    r.device_token = static_cast<int64_t *>(output.get());
    r.top_k = 1;
    r.top_p = 1;
    r.temperature = 1;
    return r.logits && r.scratch && r.device_token &&
           checkHip(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking),
                    "create stream") &&
           // V1 uses the same pointer on the host and the device. Match the
           // default pinned allocation used by the AMDGPU host allocator.
           checkHip(hipHostMalloc(&mapped, sizeof(*mapped), hipHostMallocDefault),
                    "allocate pinned token") &&
           checkHip(hipHostGetDevicePointer(
                        reinterpret_cast<void **>(&r.host_token), mapped, 0),
                    "map token") &&
           r.host_token == mapped &&
           checkHip(hipMemsetAsync(r.scratch, 0xa5, r.scratch_bytes, stream),
                    "poison scratch");
  }

  bool launch() {
    const auto selector = r.top_k == 1 ? hip_ep_launch_native_greedy_v1
                                       : hip_ep_launch_native_sample_v1;
    return selector(&r, stream) == 0;
  }

  bool run(const char *name, const Row &row, int expected,
           hipGraphExec_t graph = nullptr) {
    r.vocab = static_cast<int>(row.size());
    *mapped = -22;
    int64_t result = -33;
    if (!checkHip(hipMemcpyAsync(input.get(), row.data(),
                                 row.size() * sizeof(__half),
                                 hipMemcpyHostToDevice, stream),
                  "upload") ||
        !checkHip(hipMemsetAsync(output.get(), 0xaa, sizeof(result), stream),
                  "poison result") ||
        !(graph ? checkHip(hipGraphLaunch(graph, stream), "replay")
                : launch()) ||
        !checkHip(hipStreamSynchronize(stream), "wait for selector") ||
        !checkHip(hipMemcpy(&result, output.get(), sizeof(result),
                            hipMemcpyDeviceToHost),
                  "download"))
      return false;
    if (*mapped == expected && result == expected)
      return true;
    std::fprintf(stderr,
                 "%s: vocab %d k %d mask %d draw %g: expected %d, "
                 "host %d, device %lld\n",
                 name, r.vocab, r.top_k, r.mask_count, r.draw, expected,
                 *mapped, static_cast<long long>(result));
    return false;
  }

  bool replay(int k) {
    Row row(248320, __float2half(-5));
    row[0] = __float2half(64);
    row[1] = __float2half(63);
    r.mask_count = 2;
    r.masked[0] = 0;
    r.masked[1] = 1;
    r.vocab = static_cast<int>(row.size());
    r.top_k = k;
    r.top_p = 1;
    r.temperature = 1;
    r.draw = 0.25;
    hipGraph_t graph = nullptr;
    hipGraphExec_t exec = nullptr;
    if (!checkHip(
            hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal),
            "begin capture"))
      return false;
    const bool launched = launch();
    bool ok = checkHip(hipStreamEndCapture(stream, &graph), "end capture") &&
              launched &&
              checkHip(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0),
                       "instantiate");
    // Replay the same graph with different winners, including a rejected
    // row between valid rows. No scalar arguments change during replay.
    for (int i : {123, 65537, 248319, 256}) {
      if (!ok)
        break;
      const bool bad = i == 65537;
      row[i] = bad ? __ushort_as_half(0x7e00) : __float2half(40);
      ok = run("replay", row, bad ? -1 : i, exec);
      row[i] = __float2half(-5);
    }
    if (exec)
      ok &= checkHip(hipGraphExecDestroy(exec), "destroy executable graph");
    if (graph)
      ok &= checkHip(hipGraphDestroy(graph), "destroy graph");
    return ok;
  }
};

bool testSelectors(Fixture &f) {
  auto &r = f.r;
  bool ok = true;
  for (int n : {1, 31, 256, 257, 32769, 151936, 248320, kMaxVocab}) {
    Row row(n, __float2half(-2));
    row.back() = __float2half(0);
    ok &= f.run("last lane", row, n - 1);
    row[0] = __float2half(-0.f);
    ok &= f.run("signed zero tie", row, 0);
    r.mask_count = 1;
    r.masked[0] = 0;
    ok &= f.run("mask first", row, n > 1 ? n - 1 : -1);
    r.mask_count = 0;
  }
  Row row(248320, __float2half(-6));
  for (int i = 0; i < 96; ++i) {
    const int id = 248319 - i * 257;
    row[id] = __float2half(6.f - i / 16.f);
    if (i < HIP_EP_NATIVE_SAMPLING_MAX_EOS)
      r.masked[i] = id;
  }
  r.temperature = 0.7f;
  for (int k : {1, 2, 20, 50, 64}) {
    r.top_k = k;
    for (int count : {16, 2, 0}) {
      r.mask_count = count;
      for (float p : {0.95f, 1.f}) {
        r.top_p = p;
        for (double draw : {0., 0.237, 0.51, 0.88, 0.999}) {
          r.draw = draw;
          ok &= f.run("masked ranks", row, sample(row, r));
        }
      }
    }
    const auto saved = row.back();
    row.back() = __ushort_as_half(0x7c00);
    ok &= f.run("nonfinite", row, -1);
    row.back() = saved;
    ok &= f.run("recovery", row, sample(row, r));
  }
  r.top_k = 2;
  r.top_p = 1;
  r.temperature = 1;
  ok &= f.run("tied cutoff", Row(257, __float2half(2)), -1);
  const Row boundary{__float2half(2), __float2half(1), __float2half(-5)};
  r.draw = 1.f / (1.f + std::exp(-1.f));
  ok &= f.run("CDF boundary", boundary, -1);
  r.top_p = static_cast<float>(r.draw);
  r.draw = 0;
  ok &= f.run("top-p boundary", boundary, -1);
  ok &= hip_ep_launch_native_greedy_v1(&r, f.stream) != 0;
  ok &= hip_ep_launch_native_sample_v1(nullptr, f.stream) != 0;
  r.scratch_bytes = 0;
  ok &= !f.launch();
  r.top_k = 1;
  ok &= !f.launch();
  r.scratch_bytes = kScratchBytes;
  return ok;
}
} // namespace

int main() {
  const int device = hipdnn_ep::test::findGfx1151Device(kTestName);
  if (device == -1) {
    std::printf("%s: no gfx1151 device, skipped\n", kTestName);
    return 77;
  }
  if (device < 0 || !checkHip(hipSetDevice(device), "hipSetDevice"))
    return 1;
  Fixture fixture;
  const bool ok = fixture.init() && testSelectors(fixture) &&
                  fixture.replay(1) && fixture.replay(20) && fixture.replay(64);
  std::printf("%s: %s\n", kTestName, ok ? "passed" : "FAILED");
  return ok ? 0 : 1;
}
