/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// hip_token_major_gqa autotune sweep: every kernel config of each shape,
// timed through hip_token_major_gqa_configured of the custom_kernels_<arch>
// library it links, and each shape's winner. A config must reproduce the
// tile kernel's output to be ranked.
//
//   token_major_gqa_autotune_sweep --best-csv best.csv [--csv all.csv]
//       [--shapes shapes.csv] [--target-ms 20]
//
// shapes.csv: batch,num_heads,kv_num_heads,head_dim,seq_q,seq_kv per line
// (a header line is skipped); without it the built-in grid below. Each shape
// is a prompt step of seq_q tokens at the end of a seq_kv-row cache under a
// causal mask, as llama.cpp runs it. scripts/update_lut.py turns the best
// CSV into the table.

#include "hip_custom_kernels.h"
#include "token_major_gqa_autotune.h"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

struct Shape {
  int batch, numHeads, kvHeads, headDim, seqQ, seqKv;
};

struct Candidate {
  hipdnn_ep::TokenMajorGqaConfig config;
  float ms = -1.0f; // < 0: not ranked
  const char *status = "";
};

// Head widths and (query heads, KV heads) pairs of common models, the step
// lengths from decode to long prompt steps, and caches from one step's own
// keys to 32K rows.
std::vector<Shape> builtInGrid() {
  const int geometries[][3] = {{64, 64, 8},   {64, 32, 8},  {128, 32, 8},
                               {128, 40, 10}, {128, 32, 4}, {128, 16, 2},
                               {256, 24, 2},  {256, 8, 4},  {256, 16, 2}};
  const int steps[] = {1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048};
  std::vector<Shape> shapes;
  for (const auto &g : geometries)
    for (const int seqQ : steps) {
      std::vector<int> caches = {std::max(256, (seqQ + 255) / 256 * 256), 2048,
                                 8192, 32768};
      std::sort(caches.begin(), caches.end());
      caches.erase(std::unique(caches.begin(), caches.end()), caches.end());
      for (const int seqKv : caches)
        if (seqKv >= seqQ)
          shapes.push_back({1, g[1], g[2], g[0], seqQ, seqKv});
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
    Shape s;
    if (std::sscanf(line, "%d,%d,%d,%d,%d,%d", &s.batch, &s.numHeads,
                    &s.kvHeads, &s.headDim, &s.seqQ, &s.seqKv) == 6)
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

const char *kernelName(hipdnn_ep::TokenMajorGqaKernel kernel) {
  return kernel == hipdnn_ep::TokenMajorGqaKernel::Wmma ? "wmma" : "tile";
}

bool sameConfig(const hipdnn_ep::TokenMajorGqaConfig &a,
                const hipdnn_ep::TokenMajorGqaConfig &b) {
  return a.kernel == b.kernel &&
         (a.kernel == hipdnn_ep::TokenMajorGqaKernel::Tile ||
          (a.key_tile == b.key_tile && a.query_rows == b.query_rows));
}

/// Runs `call` until `ms` have passed on the device.
template <class Call>
void warmUp(Call call, float ms, hipEvent_t start, hipEvent_t stop) {
  (void)hipEventRecord(start);
  for (float elapsed = 0.0f; elapsed < ms;) {
    for (int i = 0; i < 8; ++i)
      if (call() != 0)
        return;
    (void)hipEventRecord(stop);
    (void)hipEventSynchronize(stop);
    (void)hipEventElapsedTime(&elapsed, start, stop);
  }
}

struct Buffers {
  float *query = nullptr, *output = nullptr;
  __half *key = nullptr, *value = nullptr, *mask = nullptr;
  void *scratch = nullptr;
  size_t scratchBytes = 0;
  ~Buffers() {
    (void)hipFree(query);
    (void)hipFree(output);
    (void)hipFree(key);
    (void)hipFree(value);
    (void)hipFree(mask);
    (void)hipFree(scratch);
  }
};

void sweep(const Shape &s, float targetMs, FILE *all, FILE *best) {
  const size_t queryCount =
      static_cast<size_t>(s.batch) * s.seqQ * s.numHeads * s.headDim;
  const size_t cacheCount =
      static_cast<size_t>(s.batch) * s.seqKv * s.kvHeads * s.headDim;
  const size_t maskCount = static_cast<size_t>(s.seqQ) * s.seqKv;
  std::mt19937 random(1);
  std::normal_distribution<float> normal;
  std::vector<float> query(queryCount);
  for (float &v : query)
    v = normal(random);
  std::vector<__half> cache(cacheCount);
  for (__half &v : cache)
    v = __float2half(normal(random));
  // Query i sits at cache row seqKv - seqQ + i and sees the rows up to it.
  std::vector<__half> mask(maskCount);
  const int past = s.seqKv - s.seqQ;
  for (int t = 0; t < s.seqQ; ++t)
    for (int c = 0; c < s.seqKv; ++c)
      mask[static_cast<size_t>(t) * s.seqKv + c] =
          __float2half(c <= past + t ? 0.0f : -INFINITY);

  Buffers b;
  b.scratchBytes = hip_token_major_gqa_scratch_size(
      s.batch, s.seqQ, s.numHeads, s.kvHeads, s.seqKv, s.headDim, s.headDim);
  if (!check(hipMalloc(&b.query, queryCount * sizeof(float)), "alloc") ||
      !check(hipMalloc(&b.output, queryCount * sizeof(float)), "alloc") ||
      !check(hipMalloc(&b.key, cacheCount * sizeof(__half)), "alloc") ||
      !check(hipMalloc(&b.value, cacheCount * sizeof(__half)), "alloc") ||
      !check(hipMalloc(&b.mask, maskCount * sizeof(__half)), "alloc") ||
      (b.scratchBytes && !check(hipMalloc(&b.scratch, b.scratchBytes), "alloc")))
    return;
  (void)hipMemcpy(b.query, query.data(), queryCount * sizeof(float),
                  hipMemcpyHostToDevice);
  (void)hipMemcpy(b.key, cache.data(), cacheCount * sizeof(__half),
                  hipMemcpyHostToDevice);
  for (__half &v : cache)
    v = __float2half(normal(random));
  (void)hipMemcpy(b.value, cache.data(), cacheCount * sizeof(__half),
                  hipMemcpyHostToDevice);
  (void)hipMemcpy(b.mask, mask.data(), maskCount * sizeof(__half),
                  hipMemcpyHostToDevice);

  const float scale = 1.0f / std::sqrt(static_cast<float>(s.headDim));
  auto run = [&](const hipdnn_ep::TokenMajorGqaConfig &c) {
    return hip_token_major_gqa_configured(
        nullptr, b.query, b.key, b.value, b.mask, b.output, s.batch, s.seqQ,
        s.numHeads, s.kvHeads, s.seqKv, nullptr, 0, s.headDim, s.headDim,
        s.headDim, 1, scale, nullptr, b.scratch, b.scratchBytes,
        c.kernel == hipdnn_ep::TokenMajorGqaKernel::Wmma
            ? HIP_TOKEN_MAJOR_GQA_KERNEL_WMMA
            : HIP_TOKEN_MAJOR_GQA_KERNEL_TILE,
        c.key_tile, c.query_rows);
  };

  std::vector<Candidate> candidates = {
      {{hipdnn_ep::TokenMajorGqaKernel::Tile, 0, 0}}};
  for (const int keys : {32, 64})
    for (const int rows : {32, 64})
      candidates.push_back({{hipdnn_ep::TokenMajorGqaKernel::Wmma, keys, rows}});

  hipEvent_t start, stop;
  (void)hipEventCreate(&start);
  (void)hipEventCreate(&stop);
  std::vector<float> reference(queryCount), output(queryCount);
  double referenceScale = 0.0;
  // The device idled while the inputs were made: bring its clocks up on the
  // tile kernel first, so the first config timed is not the one that pays.
  warmUp([&] { return run(candidates[0].config); }, 2 * targetMs, start, stop);
  for (Candidate &candidate : candidates) {
    // One call warms up and gives the time a call takes; then as many calls
    // as fill the target, timed once.
    (void)hipEventRecord(start);
    if (run(candidate.config) != 0) {
      (void)hipGetLastError();
      candidate.status = "unsupported";
      continue;
    }
    (void)hipEventRecord(stop);
    if (!check(hipEventSynchronize(stop), "warm-up")) {
      candidate.status = "failed";
      continue;
    }
    float warmMs = 0.0f;
    (void)hipEventElapsedTime(&warmMs, start, stop);
    (void)hipMemcpy(output.data(), b.output, queryCount * sizeof(float),
                    hipMemcpyDeviceToHost);
    if (candidate.config.kernel == hipdnn_ep::TokenMajorGqaKernel::Tile) {
      reference = output;
      for (const float v : reference)
        referenceScale = std::max(referenceScale, std::fabs(double(v)));
    } else {
      double worst = 0.0;
      for (size_t i = 0; i < queryCount; ++i)
        worst = std::max(worst, std::fabs(double(output[i]) - reference[i]));
      if (!(worst <= 1e-2 * std::max(referenceScale, 1.0))) {
        candidate.status = "mismatch";
        continue;
      }
    }
    const int calls = std::max(
        1, static_cast<int>(std::ceil(targetMs / std::max(warmMs, 1e-3f))));
    (void)hipEventRecord(start);
    for (int i = 0; i < calls; ++i)
      (void)run(candidate.config);
    (void)hipEventRecord(stop);
    (void)hipEventSynchronize(stop);
    float totalMs = 0.0f;
    (void)hipEventElapsedTime(&totalMs, start, stop);
    candidate.ms = totalMs / calls;
    candidate.status = "ok";
  }
  (void)hipEventDestroy(start);
  (void)hipEventDestroy(stop);

  hipdnn_ep::TokenMajorGqaRequest request{s.headDim, s.batch, s.numHeads,
                                          s.kvHeads, s.seqQ, s.seqKv, 1};
  hipdnn_ep::TokenMajorGqaConfig heuristic;
  hip_token_major_gqa_autotune_heuristic(&request, &heuristic);
  const Candidate *winner = nullptr;
  const Candidate *fallback = nullptr;
  for (const Candidate &c : candidates) {
    if (c.ms < 0.0f)
      continue;
    if (!winner || c.ms < winner->ms)
      winner = &c;
    if (sameConfig(c.config, heuristic))
      fallback = &c;
  }
  for (const Candidate &c : candidates)
    if (all)
      std::fprintf(all, "%d,%d,%d,%d,%d,%d,%s,%d,%d,%.4f,%s\n", s.batch,
                   s.numHeads, s.kvHeads, s.headDim, s.seqQ, s.seqKv,
                   kernelName(c.config.kernel), c.config.key_tile,
                   c.config.query_rows, c.ms, c.status);
  if (!winner) {
    std::fprintf(stderr, "no config ran B=%d H=%d G=%d d=%d sq=%d skv=%d\n",
                 s.batch, s.numHeads, s.kvHeads, s.headDim, s.seqQ, s.seqKv);
    return;
  }
  std::fprintf(best, "%d,%d,%d,%d,%d,%d,%s,%d,%d,%.4f,%s,%d,%d,%.4f\n",
               s.batch, s.numHeads, s.kvHeads, s.headDim, s.seqQ, s.seqKv,
               kernelName(winner->config.kernel), winner->config.key_tile,
               winner->config.query_rows, winner->ms,
               kernelName(heuristic.kernel), heuristic.key_tile,
               heuristic.query_rows, fallback ? fallback->ms : -1.0f);
  std::fflush(best);
  std::printf("B=%d H=%d G=%d d=%d sq=%d skv=%d: %s(%d,%d) %.3f ms, "
              "heuristic %s(%d,%d) %.3f ms\n",
              s.batch, s.numHeads, s.kvHeads, s.headDim, s.seqQ, s.seqKv,
              kernelName(winner->config.kernel), winner->config.key_tile,
              winner->config.query_rows, winner->ms,
              kernelName(heuristic.kernel), heuristic.key_tile,
              heuristic.query_rows, fallback ? fallback->ms : -1.0f);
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
  if (!bestPath) {
    std::fprintf(stderr, "usage: %s --best-csv best.csv [--csv all.csv] "
                         "[--shapes shapes.csv] [--target-ms 20]\n",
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
  std::fprintf(best, "batch,num_heads,kv_num_heads,head_dim,seq_q,seq_kv,"
                     "kernel,key_tile,query_rows,ms,heuristic_kernel,"
                     "heuristic_key_tile,heuristic_query_rows,heuristic_ms\n");
  if (all)
    std::fprintf(all, "batch,num_heads,kv_num_heads,head_dim,seq_q,seq_kv,"
                      "kernel,key_tile,query_rows,ms,status\n");
  for (const Shape &s : shapes)
    sweep(s, targetMs, all, best);
  std::fclose(best);
  if (all)
    std::fclose(all);
  return 0;
}
