/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// K-quant MMQ autotune sweep: every tile width of each product, timed
// through the hip_kquant_mmq_*_configured entries of the custom_kernels_<arch>
// library it links, and each product's winner. A width must reproduce the
// first width's products to be ranked.
//
//   kquant_mmq_autotune_sweep --best-csv best.csv [--csv all.csv]
//       [--shapes shapes.csv] [--target-ms 10]
//
// shapes.csv: format,routed,tokens,N,K,selected,experts per line (format by
// name, as q4_k; a header line is skipped). A dense product (routed 0) is
// hip_kquant_mmq_packed_q8_1 of `tokens` rows; a routed one
// hip_kquant_mmq_moe_matmul of `tokens` tokens routed to `selected` of
// `experts` experts each. Without the file, the built-in grid below.
// scripts/update_lut.py turns the best CSV into the table.

#include "hip/kquant_abi.h"
#include "hip_custom_kernels.h"
#include "kquant_mmq_autotune.h"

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

struct Shape {
  const Format *format;
  int routed, tokens, rows, k, selected, experts;
};

// The formats of common GGUF models, dense products from decode-sized
// batches to long prompt steps, and routed products of 8 experts a token
// over 32 to 512 experts.
std::vector<Shape> builtInGrid() {
  const char *formats[] = {"q4_k", "q5_k", "q6_k",   "q8_0",
                           "q4_0", "q5_1", "iq4_xs", "mxfp4"};
  const int denseRows[] = {16, 32, 64, 128, 256, 512, 1024, 2048, 4096};
  const int dense[][2] = {{2048, 2048}, {4096, 4096}, {14336, 4096},
                          {4096, 14336}};
  const int tokens[] = {16, 64, 256, 512, 2048};
  const int experts[] = {32, 128, 512};
  const int routed[][2] = {{1024, 2048}, {2048, 1024}, {512, 2048},
                           {2048, 512}};
  std::vector<Shape> shapes;
  for (const char *name : formats) {
    const Format *f = formatNamed(name);
    for (const auto &nk : dense)
      for (const int m : denseRows)
        shapes.push_back({f, 0, m, nk[0], nk[1], 1, 1});
    for (const auto &nk : routed)
      for (const int e : experts)
        for (const int t : tokens)
          // (Keeps every expert's weights under 1 GiB.)
          if (int64_t{e} * nk[0] * nk[1] <= (int64_t{1} << 30))
            shapes.push_back({f, 1, t, nk[0], nk[1], 8, e});
  }
  return shapes;
}

std::vector<Shape> readShapes(const char *path) {
  std::vector<Shape> shapes;
  FILE *file = std::fopen(path, "r");
  if (!file) {
    std::fprintf(stderr, "cannot open %s\n", path);
    std::exit(1);
  }
  char line[256];
  while (std::fgets(line, sizeof(line), file)) {
    char name[32];
    Shape s;
    if (std::sscanf(line, "%31[^,],%d,%d,%d,%d,%d,%d", name, &s.routed,
                    &s.tokens, &s.rows, &s.k, &s.selected, &s.experts) == 7 &&
        (s.format = formatNamed(name)) != nullptr)
      shapes.push_back(s);
  }
  std::fclose(file);
  return shapes;
}

bool check(hipError_t error, const char *what) {
  if (error != hipSuccess)
    std::fprintf(stderr, "%s: %s\n", what, hipGetErrorString(error));
  return error == hipSuccess;
}

// Random bytes no higher than 0x3B: every F16, BF16 or F32 scale they make
// up is finite, so the products compare. One random megabyte (an odd
// number of bytes, so blocks do not repeat in step) is copied over and over:
// the timing does not depend on the values.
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

/// Runs `call` until `ms` have passed on the device.
template <class Call>
void warmUp(Call call, float ms, hipStream_t stream, hipEvent_t start,
            hipEvent_t stop) {
  (void)hipEventRecord(start, stream);
  for (float elapsed = 0.0f; elapsed < ms;) {
    for (int i = 0; i < 8; ++i)
      if (call() != 0)
        return;
    (void)hipEventRecord(stop, stream);
    (void)hipEventSynchronize(stop);
    (void)hipEventElapsedTime(&elapsed, start, stop);
  }
}

struct Device {
  void *pointer = nullptr;
  explicit Device(size_t bytes) {
    if (hipMalloc(&pointer, std::max<size_t>(bytes, 4)) != hipSuccess)
      pointer = nullptr;
  }
  ~Device() { (void)hipFree(pointer); }
};

void sweep(const Shape &s, float targetMs, FILE *all, FILE *best) {
  const Format &f = *s.format;
  const int64_t rowsRouted = int64_t{s.tokens} * s.selected;
  if (s.routed ? !hip_kquant_mmq_moe_is_supported(s.tokens, s.selected,
                                                  s.experts, s.rows, s.k, f.id)
               : !hip_kquant_mmq_is_supported(s.tokens, s.rows, s.k, 1, f.id))
    return;
  std::mt19937 random(1);
  const size_t weightBytes = static_cast<size_t>(s.experts) * s.rows *
                             (s.k / f.values) * f.bytes;
  const size_t outputCount =
      static_cast<size_t>(s.routed ? rowsRouted : s.tokens) * s.rows;
  Device weights(weightBytes), output(outputCount * sizeof(float));
  // Dense: activations already in MMQ's layout, blocks of 128 values.
  // Routed: standard Q8_1 rows, sorted by expert once (prepare).
  const size_t activationBytes =
      s.routed ? static_cast<size_t>(s.tokens) * (s.k / HIP_Q8_1_BLOCK_ELEMENTS) *
                     HIP_Q8_1_BLOCK_SIZE
               : static_cast<size_t>(s.tokens) * (s.k / 128) * 144 +
                     HIP_KQUANT_MMQ_PADDING_BYTES;
  Device activations(activationBytes);
  Device workspace(s.routed ? hip_kquant_mmq_moe_workspace_bytes(
                                  s.tokens, s.selected, s.experts, s.k)
                            : 0);
  Device ids(static_cast<size_t>(rowsRouted) * sizeof(int32_t));
  Device flag(sizeof(int));
  if (!weights.pointer || !output.pointer || !activations.pointer ||
      !workspace.pointer || !ids.pointer || !flag.pointer) {
    std::fprintf(stderr, "allocation failed\n");
    return;
  }
  fillDevice(weights.pointer, weightBytes, random);
  fillDevice(activations.pointer, activationBytes, random);
  hipStream_t stream;
  (void)hipStreamCreate(&stream);
  if (s.routed) {
    // `selected` distinct experts a token.
    std::vector<int32_t> hostIds(static_cast<size_t>(rowsRouted));
    std::vector<int32_t> order(static_cast<size_t>(s.experts));
    std::iota(order.begin(), order.end(), 0);
    for (int t = 0; t < s.tokens; ++t) {
      std::shuffle(order.begin(), order.end(), random);
      std::copy(order.begin(), order.begin() + s.selected,
                hostIds.begin() + static_cast<size_t>(t) * s.selected);
    }
    (void)hipMemcpy(ids.pointer, hostIds.data(), hostIds.size() * 4,
                    hipMemcpyHostToDevice);
    (void)hipMemset(flag.pointer, 0, sizeof(int));
    if (hip_kquant_mmq_moe_prepare(stream, activations.pointer,
                                   static_cast<const int32_t *>(ids.pointer),
                                   s.tokens, 1, s.selected, s.experts, s.k,
                                   f.id, workspace.pointer,
                                   flag.pointer) != 0) {
      std::fprintf(stderr, "prepare failed\n");
      (void)hipStreamDestroy(stream);
      return;
    }
  }
  auto run = [&](int width) {
    return s.routed ? hip_kquant_mmq_moe_matmul_configured(
                          stream, workspace.pointer, activations.pointer,
                          weights.pointer, static_cast<float *>(output.pointer),
                          s.tokens, s.selected, s.experts, s.rows, s.k, f.id,
                          width)
                    : hip_kquant_mmq_packed_q8_1_configured(
                          stream, activations.pointer, weights.pointer,
                          static_cast<float *>(output.pointer), s.tokens,
                          s.rows, s.k, 1, f.id, width);
  };

  hipdnn_ep::KquantMmqRequest request;
  request.format = f.id;
  request.routed = s.routed;
  request.columns =
      s.routed ? static_cast<int>(std::max<int64_t>(
                     (rowsRouted + s.experts - 1) / s.experts, 9))
               : s.tokens;
  request.rows = s.rows;
  request.k = s.k;
  request.experts = s.routed ? s.experts : 1;
  for (int i = 0; i < hipdnn_ep::kKquantMmqTileWidthCount; ++i)
    request.tile_rows[i] =
        hip_kquant_mmq_tile_rows(f.id, hipdnn_ep::kKquantMmqTileWidths[i]);
  hipdnn_ep::KquantMmqConfig heuristic;
  hip_kquant_mmq_autotune_heuristic(&request, &heuristic);

  hipEvent_t start, stop;
  (void)hipEventCreate(&start);
  (void)hipEventCreate(&stop);
  std::vector<float> reference, result(outputCount);
  double referenceScale = 0.0;
  // The device idled while the inputs were made: bring its clocks up on the
  // heuristic's width first, so the first width timed is not the one that
  // pays.
  warmUp([&] { return run(heuristic.tile_width); }, 2 * targetMs, stream,
         start, stop);
  int bestWidth = 0;
  float bestMs = -1.0f, heuristicMs = -1.0f;
  for (const int width : hipdnn_ep::kKquantMmqTileWidths) {
    const char *status = "ok";
    float ms = -1.0f;
    if (!hip_kquant_mmq_autotune_width_valid(&request, width)) {
      status = "invalid";
    } else {
      (void)hipEventRecord(start, stream);
      if (run(width) != 0 ||
          !check(hipStreamSynchronize(stream), "warm-up")) {
        (void)hipGetLastError();
        status = "failed";
      } else {
        (void)hipEventRecord(stop, stream);
        (void)hipEventSynchronize(stop);
        float warmMs = 0.0f;
        (void)hipEventElapsedTime(&warmMs, start, stop);
        (void)hipMemcpy(result.data(), output.pointer,
                        outputCount * sizeof(float), hipMemcpyDeviceToHost);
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
          const int calls = std::max(
              1, static_cast<int>(std::ceil(targetMs / std::max(warmMs, 1e-3f))));
          (void)hipEventRecord(start, stream);
          for (int i = 0; i < calls; ++i)
            (void)run(width);
          (void)hipEventRecord(stop, stream);
          (void)hipEventSynchronize(stop);
          float totalMs = 0.0f;
          (void)hipEventElapsedTime(&totalMs, start, stop);
          ms = totalMs / calls;
          if (bestMs < 0.0f || ms < bestMs) {
            bestMs = ms;
            bestWidth = width;
          }
          if (width == heuristic.tile_width)
            heuristicMs = ms;
        }
      }
    }
    if (all)
      std::fprintf(all, "%s,%d,%d,%d,%d,%d,%d,%d,%d,%.4f,%s\n", f.name,
                   s.routed, request.columns, s.rows, s.k, request.experts,
                   s.tokens, s.selected, width, ms, status);
  }
  (void)hipEventDestroy(start);
  (void)hipEventDestroy(stop);
  (void)hipStreamDestroy(stream);
  if (bestMs < 0.0f) {
    std::fprintf(stderr, "no width ran %s routed=%d tokens=%d N=%d K=%d\n",
                 f.name, s.routed, s.tokens, s.rows, s.k);
    return;
  }
  std::fprintf(best, "%s,%d,%d,%d,%d,%d,%d,%d,%d,%.4f,%d,%.4f\n", f.name,
               s.routed, request.columns, s.rows, s.k, request.experts,
               s.tokens, s.selected, bestWidth, bestMs, heuristic.tile_width,
               heuristicMs);
  std::fflush(best);
  std::printf("%s routed=%d tokens=%d N=%d K=%d E=%d: %d %.4f ms, heuristic "
              "%d %.4f ms\n",
              f.name, s.routed, s.tokens, s.rows, s.k, request.experts,
              bestWidth, bestMs, heuristic.tile_width, heuristicMs);
}

} // namespace

int main(int argc, char **argv) {
  const char *shapesPath = nullptr, *allPath = nullptr, *bestPath = nullptr;
  float targetMs = 10.0f;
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
  if (!bestPath) {
    std::fprintf(stderr, "usage: %s --best-csv best.csv [--csv all.csv] "
                         "[--shapes shapes.csv] [--target-ms 10]\n",
                 argv[0]);
    return 1;
  }
  const std::vector<Shape> shapes =
      shapesPath ? readShapes(shapesPath) : builtInGrid();
  FILE *best = std::fopen(bestPath, "w");
  FILE *all = allPath ? std::fopen(allPath, "w") : nullptr;
  if (!best || (allPath && !all)) {
    std::fprintf(stderr, "cannot write the output CSVs\n");
    return 1;
  }
  std::fprintf(best, "format,routed,columns,rows,k,experts,tokens,selected,"
                     "tile_width,ms,heuristic_width,heuristic_ms\n");
  if (all)
    std::fprintf(all, "format,routed,columns,rows,k,experts,tokens,selected,"
                      "tile_width,ms,status\n");
  for (const Shape &s : shapes)
    sweep(s, targetMs, all, best);
  std::fclose(best);
  if (all)
    std::fclose(all);
  return 0;
}
