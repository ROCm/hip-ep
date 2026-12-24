/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// K-quant MMVQ autotune sweep: every launch (lanes a column x threads a
// workgroup) of each decode-step product, timed through the entry points of
// the custom_kernels_<arch> library it links with the launch forced
// (hip_kquant_mmvq_autotune_force), and each product's winner. A launch must
// reproduce the heuristic launch's products to be ranked.
//
//   kquant_mmvq_autotune_sweep --shapes shapes.csv --best-csv best.csv
//       [--csv all.csv] [--target-ms 20]
//
// shapes.csv: kind,format,N,K,routes,experts per line (kind dense,
// dense_glu, routed, routed_glu or routed_sum; format by name, as q4_k, a
// GLU's gate and up alike; a header line is skipped). A dense product reads
// enough copies of its weights, one after another, that none is in the
// device's caches when it is read again; a routed one routes the token to
// `routes` distinct experts of `experts` at random, a different set each
// call. scripts/update_lut.py turns the best CSV into the table.

#include "hip/kquant_abi.h"
#include "hip_custom_kernels.h"
#include "kquant_mmvq_autotune.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace {

struct Format {
  const char *name;
  int id, values, bytes;
};

constexpr Format kFormats[] = {
#define SWEEP_FORMAT(NAME, name, id, values, bytes, alignment)                 \
  {#name, id, values, bytes},
    HIP_KQUANT_FORMATS(SWEEP_FORMAT)
#undef SWEEP_FORMAT
};

const Format *formatNamed(const char *name) {
  for (const Format &f : kFormats)
    if (!std::strcmp(f.name, name))
      return &f;
  return nullptr;
}

constexpr const char *kKindNames[] = {"dense", "dense_glu", "routed",
                                      "routed_glu", "routed_sum"};

int kindNamed(const char *name) {
  for (int i = 0; i < 5; ++i)
    if (!std::strcmp(kKindNames[i], name))
      return i;
  return -1;
}

struct Shape {
  int kind;
  const Format *format;
  int rows, k, routes, experts;
};

std::vector<Shape> readShapes(const char *path) {
  std::vector<Shape> shapes;
  FILE *file = std::fopen(path, "r");
  if (!file) {
    std::fprintf(stderr, "cannot open %s\n", path);
    std::exit(1);
  }
  char line[256];
  while (std::fgets(line, sizeof(line), file)) {
    char kind[32], name[32];
    Shape s;
    if (std::sscanf(line, "%31[^,],%31[^,],%d,%d,%d,%d", kind, name, &s.rows,
                    &s.k, &s.routes, &s.experts) == 6 &&
        (s.kind = kindNamed(kind)) >= 0 &&
        (s.format = formatNamed(name)) != nullptr)
      shapes.push_back(s);
  }
  std::fclose(file);
  return shapes;
}

// Random bytes no higher than 0x3B: every F16 scale they make up is finite,
// so the products compare. One random megabyte (an odd number of bytes, so
// blocks do not repeat in step) is copied over and over.
void fillDevice(void *device, size_t bytes, std::mt19937 &random) {
  std::vector<uint8_t> pattern((1 << 20) + 13);
  std::uniform_int_distribution<int> byte(0, 0x3B);
  for (uint8_t &b : pattern)
    b = static_cast<uint8_t>(byte(random));
  for (size_t offset = 0; offset < bytes; offset += pattern.size())
    (void)hipMemcpy(static_cast<char *>(device) + offset, pattern.data(),
                    std::min(pattern.size(), bytes - offset),
                    hipMemcpyHostToDevice);
}

struct Device {
  void *pointer = nullptr;
  explicit Device(size_t bytes) {
    if (hipMalloc(&pointer, std::max<size_t>(bytes, 4)) != hipSuccess)
      pointer = nullptr;
  }
  ~Device() { (void)hipFree(pointer); }
};

// Weights read again only after this many more bytes: past the device's
// last-level cache (32 MB on gfx1151).
constexpr size_t kColdBytes = size_t{160} << 20;
constexpr int kIdSets = 64;

void sweep(const Shape &s, float targetMs, int waveSize, int defaultThreads,
           FILE *all, FILE *best) {
  const Format &f = *s.format;
  const bool routed = s.kind >= hipdnn_ep::kKquantMmvqRouted;
  const bool glu = s.kind == hipdnn_ep::kKquantMmvqDenseGlu ||
                   s.kind == hipdnn_ep::kKquantMmvqRoutedGlu;
  const bool sum = s.kind == hipdnn_ep::kKquantMmvqRoutedSum;
  std::mt19937 random(1);
  const size_t matrixBytes =
      static_cast<size_t>(s.rows) * (s.k / f.values) * f.bytes;
  // Dense: copies one after another; routed: every expert's matrix.
  const int copies =
      routed ? s.experts
             : static_cast<int>(std::max<size_t>(
                   2, (kColdBytes + matrixBytes - 1) / matrixBytes));
  const size_t weightBytes = matrixBytes * static_cast<size_t>(copies);
  const int activationRows = sum ? s.routes : 1;
  const int outputRows = routed && !sum ? s.routes : 1;
  const size_t outputCount = static_cast<size_t>(outputRows) * s.rows;
  Device gate(weightBytes), up(glu ? weightBytes : 4),
      output(outputCount * sizeof(float)),
      activations(static_cast<size_t>(activationRows) * (s.k / 32) * 36),
      ids(static_cast<size_t>(kIdSets) * s.routes * sizeof(int32_t)),
      weights(static_cast<size_t>(s.routes) * sizeof(float)),
      flag(sizeof(int)), scratch(outputCount * sizeof(float));
  if (!gate.pointer || !up.pointer || !output.pointer ||
      !activations.pointer || !ids.pointer || !weights.pointer ||
      !flag.pointer) {
    std::fprintf(stderr, "allocation failed\n");
    return;
  }
  fillDevice(gate.pointer, weightBytes, random);
  if (glu)
    fillDevice(up.pointer, weightBytes, random);
  // Q8_1 activations of small values: scales below 1, and the sum field as
  // the kernels read it - the quants' integer sum for one row, else d times
  // it in F16.
  {
    std::vector<uint8_t> blocks(static_cast<size_t>(activationRows) *
                                (s.k / 32) * 36);
    std::uniform_int_distribution<int> quant(-60, 60);
    for (size_t b = 0; b < blocks.size() / 36; ++b) {
      uint8_t *block = blocks.data() + b * 36;
      block[0] = 0x00, block[1] = 0x20; // d: 2^-7
      int total = 0;
      for (int i = 0; i < 32; ++i) {
        const int q = quant(random);
        block[4 + i] = static_cast<uint8_t>(static_cast<int8_t>(q));
        total += q;
      }
      if (activationRows == 1) {
        const int16_t s16 = static_cast<int16_t>(total);
        std::memcpy(block + 2, &s16, 2);
      } else {
        const _Float16 scaled =
            static_cast<_Float16>(static_cast<float>(total) / 128.0f);
        std::memcpy(block + 2, &scaled, 2);
      }
    }
    (void)hipMemcpy(activations.pointer, blocks.data(), blocks.size(),
                    hipMemcpyHostToDevice);
  }
  if (routed) {
    std::vector<int32_t> hostIds(static_cast<size_t>(kIdSets) * s.routes);
    std::vector<int32_t> order(static_cast<size_t>(s.experts));
    std::iota(order.begin(), order.end(), 0);
    for (int set = 0; set < kIdSets; ++set) {
      std::shuffle(order.begin(), order.end(), random);
      std::copy(order.begin(), order.begin() + s.routes,
                hostIds.begin() + static_cast<size_t>(set) * s.routes);
    }
    (void)hipMemcpy(ids.pointer, hostIds.data(), hostIds.size() * 4,
                    hipMemcpyHostToDevice);
    std::vector<float> routeWeights(static_cast<size_t>(s.routes), 0.25f);
    (void)hipMemcpy(weights.pointer, routeWeights.data(),
                    routeWeights.size() * 4, hipMemcpyHostToDevice);
  }
  (void)hipMemset(flag.pointer, 0, sizeof(int));
  hipStream_t stream;
  (void)hipStreamCreate(&stream);
  auto *out = static_cast<float *>(output.pointer);
  auto run = [&](int call) {
    const char *g = static_cast<const char *>(gate.pointer);
    const char *u = static_cast<const char *>(up.pointer);
    const auto *set = static_cast<const int32_t *>(ids.pointer) +
                      static_cast<size_t>(call % kIdSets) * s.routes;
    const size_t copy = routed ? 0 : static_cast<size_t>(call % copies);
    switch (s.kind) {
    case hipdnn_ep::kKquantMmvqDense:
      return hip_kquant_matmul_q8_1(stream, activations.pointer,
                                    g + copy * matrixBytes, out, 1, s.rows,
                                    s.k, 1, f.id);
    case hipdnn_ep::kKquantMmvqDenseGlu:
      return hip_kquant_swiglu_q8_1(
          stream, activations.pointer, g + copy * matrixBytes,
          u + copy * matrixBytes, out, 1, s.rows, s.k, 1, f.id, f.id,
          HIP_KQUANT_GLU_SILU, scratch.pointer, outputCount * sizeof(float));
    case hipdnn_ep::kKquantMmvqRouted:
      return hip_kquant_mul_mat_id_q8_1(stream, activations.pointer, g, set,
                                        nullptr, out, 1, 1, s.routes,
                                        s.experts, s.rows, s.k, f.id,
                                        flag.pointer);
    case hipdnn_ep::kKquantMmvqRoutedGlu:
      return hip_kquant_mul_mat_id_glu_q8_1(
          stream, activations.pointer, g, u, set, out, 1, 1, s.routes,
          s.experts, s.rows, s.k, f.id, f.id, nullptr, nullptr, 1.0f, 0.0f,
          0.0f, 0, s.rows, 0, 0, flag.pointer, nullptr, nullptr);
    default:
      return hip_kquant_mul_mat_id_weighted_sum_q8_1(
          stream, activations.pointer, g, set,
          static_cast<const float *>(weights.pointer), nullptr, out, 1,
          s.routes, s.experts, s.rows, s.k, f.id, flag.pointer, nullptr,
          nullptr, nullptr, nullptr, 0, 0, nullptr);
    }
  };

  const hipdnn_ep::KquantMmvqRequest request{
      s.kind, f.id, s.rows, s.k, routed ? s.routes : 1, waveSize,
      defaultThreads};
  hipdnn_ep::KquantMmvqConfig heuristic;
  hip_kquant_mmvq_autotune_heuristic(&request, &heuristic);
  std::vector<hipdnn_ep::KquantMmvqConfig> configs{heuristic};
  // (The validator drops what the product cannot run: lanes wider than the
  // wave, a dense product's groups of 2 or 4.)
  for (const int lanes : {0, 2, 4, 8, 16})
    for (const int threads : {32, 64, 128, 256}) {
      const hipdnn_ep::KquantMmvqConfig c{lanes, threads};
      if ((c.lanes != heuristic.lanes || c.threads != heuristic.threads) &&
          hip_kquant_mmvq_autotune_config_valid(&request, &c))
        configs.push_back(c);
    }

  hipEvent_t start, stop;
  (void)hipEventCreate(&start);
  (void)hipEventCreate(&stop);
  std::vector<float> reference, result(outputCount);
  double referenceScale = 0.0;
  hipdnn_ep::KquantMmvqConfig bestConfig{};
  float bestUs = -1.0f, heuristicUs = -1.0f;
  for (const hipdnn_ep::KquantMmvqConfig &c : configs) {
    hip_kquant_mmvq_autotune_force(&c);
    const char *status = "ok";
    float us = -1.0f;
    if (run(0) != 0 || hipStreamSynchronize(stream) != hipSuccess) {
      (void)hipGetLastError();
      status = "failed";
    } else {
      (void)hipMemcpy(result.data(), out, outputCount * sizeof(float),
                      hipMemcpyDeviceToHost);
      bool same = true;
      if (reference.empty()) {
        reference = result;
        for (const float v : reference)
          referenceScale = std::max(referenceScale, std::fabs(double(v)));
      } else {
        for (size_t i = 0; i < outputCount && same; ++i)
          same = std::fabs(double(result[i]) - reference[i]) <=
                 1e-3 * referenceScale;
      }
      if (!same) {
        status = "mismatch";
      } else {
        // Warm the clocks, then as many calls as fill the target time.
        (void)hipEventRecord(start, stream);
        int calls = 0;
        for (float elapsed = 0.0f; elapsed < targetMs / 4;) {
          for (int i = 0; i < 16; ++i)
            (void)run(++calls);
          (void)hipEventRecord(stop, stream);
          (void)hipEventSynchronize(stop);
          (void)hipEventElapsedTime(&elapsed, start, stop);
        }
        const float perCallMs = std::max(1e-4f, targetMs / 4 / calls);
        const int timed =
            std::max(16, static_cast<int>(targetMs / perCallMs));
        (void)hipEventRecord(start, stream);
        for (int i = 0; i < timed; ++i)
          (void)run(calls + i);
        (void)hipEventRecord(stop, stream);
        (void)hipEventSynchronize(stop);
        float totalMs = 0.0f;
        (void)hipEventElapsedTime(&totalMs, start, stop);
        us = totalMs * 1000.0f / timed;
        if (bestUs < 0.0f || us < bestUs) {
          bestUs = us;
          bestConfig = c;
        }
        if (c.lanes == heuristic.lanes && c.threads == heuristic.threads)
          heuristicUs = us;
      }
    }
    if (all)
      std::fprintf(all, "%s,%s,%d,%d,%d,%d,%d,%d,%.3f,%s\n",
                   kKindNames[s.kind], f.name, s.rows, s.k, request.routes,
                   s.experts, c.lanes, c.threads, us, status);
  }
  hip_kquant_mmvq_autotune_force(nullptr);
  (void)hipEventDestroy(start);
  (void)hipEventDestroy(stop);
  (void)hipStreamDestroy(stream);
  if (bestUs < 0.0f) {
    std::fprintf(stderr, "no launch ran %s %s N=%d K=%d\n", kKindNames[s.kind],
                 f.name, s.rows, s.k);
    return;
  }
  std::fprintf(best, "%s,%s,%d,%d,%d,%d,%d,%d,%.3f,%d,%d,%.3f\n",
               kKindNames[s.kind], f.name, s.rows, s.k, request.routes,
               s.experts, bestConfig.lanes, bestConfig.threads, bestUs,
               heuristic.lanes, heuristic.threads, heuristicUs);
  std::fflush(best);
  std::printf("%-10s %-6s N=%-6d K=%-6d routes=%-2d: lanes %2d threads %3d "
              "%8.2f us, heuristic %2d %3d %8.2f us\n",
              kKindNames[s.kind], f.name, s.rows, s.k, request.routes,
              bestConfig.lanes, bestConfig.threads, bestUs, heuristic.lanes,
              heuristic.threads, heuristicUs);
}

} // namespace

int main(int argc, char **argv) {
  const char *shapesPath = nullptr, *allPath = nullptr, *bestPath = nullptr;
  float targetMs = 20.0f;
  for (int i = 1; i + 1 < argc; i += 2) {
    if (!std::strcmp(argv[i], "--shapes"))
      shapesPath = argv[i + 1];
    else if (!std::strcmp(argv[i], "--csv"))
      allPath = argv[i + 1];
    else if (!std::strcmp(argv[i], "--best-csv"))
      bestPath = argv[i + 1];
    else if (!std::strcmp(argv[i], "--target-ms"))
      targetMs = static_cast<float>(std::atof(argv[i + 1]));
  }
  if (!bestPath || !shapesPath) {
    std::fprintf(stderr, "usage: %s --shapes shapes.csv --best-csv best.csv "
                         "[--csv all.csv] [--target-ms 20]\n",
                 argv[0]);
    return 1;
  }
  hipDeviceProp_t props;
  if (hipGetDeviceProperties(&props, 0) != hipSuccess) {
    std::fprintf(stderr, "no device\n");
    return 1;
  }
  // The kernels' default threads: a wave on gfx1151, else 256
  // (kquant_matmul_kernel.hip's defaultMmvqThreads).
  const int defaultThreads =
      std::strncmp(props.gcnArchName, "gfx1151", 7) == 0 ? 32 : 256;
  const std::vector<Shape> shapes = readShapes(shapesPath);
  FILE *best = std::fopen(bestPath, "w");
  FILE *all = allPath ? std::fopen(allPath, "w") : nullptr;
  if (!best || (allPath && !all)) {
    std::fprintf(stderr, "cannot write the output CSVs\n");
    return 1;
  }
  std::fprintf(best, "kind,format,rows,k,routes,experts,lanes,threads,us,"
                     "heuristic_lanes,heuristic_threads,heuristic_us\n");
  if (all)
    std::fprintf(all,
                 "kind,format,rows,k,routes,experts,lanes,threads,us,status\n");
  for (const Shape &s : shapes)
    sweep(s, targetMs, props.warpSize, defaultThreads, all, best);
  std::fclose(best);
  if (all)
    std::fclose(all);
  return 0;
}
