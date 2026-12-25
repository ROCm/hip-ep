/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "HipTestSupport.h"
#include "KQuantReference.h"
#include "hip_custom_kernels.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace {

constexpr char kTestName[] = "token_major_gqa_test";
using hipdnn_ep::test::DeviceBuffer;

constexpr float kGuard = -9876.5F;

bool checkHip(hipError_t error, const char *operation) {
  return hipdnn_ep::test::checkHip(error, operation, kTestName);
}

uint16_t floatToHalfBits(float value) {
  const _Float16 half = static_cast<_Float16>(value);
  uint16_t bits;
  std::memcpy(&bits, &half, sizeof(bits));
  return bits;
}

float halfBitsToFloat(uint16_t bits) {
  return hip::kquant::fp16BitsToFloat(bits);
}

// Token-major: [batch, capacity, kvHeads, headDimension].
size_t cacheOffset(int64_t batch, int64_t token, int64_t head, int64_t channel,
                   int64_t cacheCapacity, int64_t kvHeads,
                   int64_t headDimension) {
  return static_cast<size_t>(
      ((batch * cacheCapacity + token) * kvHeads + head) * headDimension +
      channel);
}

std::vector<float> referenceAttention(
    const std::vector<float> &query, const std::vector<uint16_t> &key,
    const std::vector<uint16_t> &value, const std::vector<uint16_t> &mask,
    int64_t batchCount, int64_t queryTokens, int64_t queryHeads,
    int64_t kvHeads, int64_t cacheCapacity, int64_t headDimension,
    int64_t valueDimension, int64_t valueWidth, int64_t maskBatchCount,
    float scale, const std::vector<float> &sinks) {
  std::vector<float> output(static_cast<size_t>(batchCount * queryTokens *
                                                queryHeads * valueDimension));
  const int64_t headsPerGroup = queryHeads / kvHeads;
  std::vector<float> scores(static_cast<size_t>(cacheCapacity));

  for (int64_t batch = 0; batch < batchCount; ++batch) {
    const int64_t maskBatch = maskBatchCount == 1 ? 0 : batch;
    for (int64_t token = 0; token < queryTokens; ++token) {
      for (int64_t head = 0; head < queryHeads; ++head) {
        const int64_t kvHead = head / headsPerGroup;
        const size_t outputBase = static_cast<size_t>(
            ((batch * queryTokens + token) * queryHeads + head) *
            valueDimension);
        float maximum = -std::numeric_limits<float>::infinity();
        bool hasScore = false;
        for (int64_t cacheToken = 0; cacheToken < cacheCapacity; ++cacheToken) {
          float dot = 0.0F;
          for (int64_t channel = 0; channel < headDimension; ++channel) {
            const size_t queryIndex = static_cast<size_t>(
                ((batch * queryTokens + token) * queryHeads + head) *
                    headDimension +
                channel);
            const size_t keyIndex =
                cacheOffset(batch, cacheToken, kvHead, channel,
                            cacheCapacity, kvHeads, headDimension);
            dot = std::fma(query[queryIndex], halfBitsToFloat(key[keyIndex]),
                           dot);
          }
          const size_t maskIndex = static_cast<size_t>(
              (maskBatch * queryTokens + token) * cacheCapacity + cacheToken);
          const float score =
              scale * dot + halfBitsToFloat(mask[maskIndex]);
          scores[static_cast<size_t>(cacheToken)] = score;
          if (!(std::isinf(score) && score < 0.0F)) {
            maximum = std::max(maximum, score);
            hasScore = true;
          }
        }

        if (!hasScore) {
          std::fill_n(output.data() + outputBase,
                      static_cast<size_t>(valueDimension), 0.0F);
          continue;
        }

        // A sink joins the softmax and attends to nothing.
        const float sink =
            sinks.empty() ? -std::numeric_limits<float>::infinity()
                          : sinks[static_cast<size_t>(head)];
        maximum = std::max(maximum, sink);
        float denominator = sinks.empty() ? 0.0F : std::exp(sink - maximum);
        std::vector<float> accumulator(static_cast<size_t>(valueDimension),
                                       0.0F);
        for (int64_t cacheToken = 0; cacheToken < cacheCapacity; ++cacheToken) {
          const float score = scores[static_cast<size_t>(cacheToken)];
          if (std::isinf(score) && score < 0.0F)
            continue;
          const float probability = std::exp(score - maximum);
          denominator += probability;
          for (int64_t channel = 0; channel < valueDimension; ++channel) {
            const size_t valueIndex =
                cacheOffset(batch, cacheToken, kvHead, channel,
                            cacheCapacity, kvHeads, valueWidth);
            accumulator[static_cast<size_t>(channel)] =
                std::fma(probability, halfBitsToFloat(value[valueIndex]),
                         accumulator[static_cast<size_t>(channel)]);
          }
        }
        for (int64_t channel = 0; channel < valueDimension; ++channel) {
          output[outputBase + static_cast<size_t>(channel)] =
              accumulator[static_cast<size_t>(channel)] / denominator;
        }
      }
    }
  }
  return output;
}

// The F32 reference against llama.cpp's tile kernel, which rounds the scaled
// query and the running weighted-V sum to F16 as llama.cpp does: an F16 ulp
// at these magnitudes, not the F32 kernels' 2e-4.
bool closeEnough(float actual, float expected) {
  return std::isfinite(actual) && std::fabs(actual - expected) <=
                                      1.0e-3F + 1.0e-3F * std::fabs(expected);
}

/// A kernel a case names (hip_token_major_gqa_configured) instead of the
/// one the autotune table resolves.
struct NamedKernel {
  int kernel;
};

bool runCase(int64_t batchCount, int64_t queryTokens, int64_t queryHeads,
             int64_t kvHeads, int64_t cacheCapacity, int64_t headDimension,
             int64_t maskBatchCount, bool includeFullyMaskedRow,
             const char *name, std::vector<int64_t> writtenRows = {},
             bool withSinks = false, int64_t latentValueDimension = 0,
             bool sparse = false, const NamedKernel *named = nullptr,
             int64_t maxVisible = 0, int64_t visibleWindow = 0) {
  // A latent attention reads its values from the keys' first columns.
  const bool latent = latentValueDimension > 0;
  const int64_t valueDimension = latent ? latentValueDimension : headDimension;
  const size_t queryElements = static_cast<size_t>(batchCount * queryTokens *
                                                   queryHeads * headDimension);
  const size_t cacheElements =
      static_cast<size_t>(batchCount * cacheCapacity * kvHeads * headDimension);
  const size_t maskElements =
      static_cast<size_t>(maskBatchCount * queryTokens * cacheCapacity);
  const size_t outputElements = static_cast<size_t>(
      batchCount * queryTokens * queryHeads * valueDimension);

  std::vector<float> query(queryElements);
  for (size_t index = 0; index < query.size(); ++index) {
    query[index] = 0.11F * std::sin(static_cast<float>(index + 3) * 0.017F) +
                   0.03F * static_cast<float>(static_cast<int>(index % 9) - 4);
  }

  std::vector<uint16_t> key(cacheElements);
  std::vector<uint16_t> value(cacheElements);
  if (latent) {
    // The keys' cache, its values on the scale of the others'.
    for (int64_t batch = 0; batch < batchCount; ++batch)
      for (int64_t token = 0; token < cacheCapacity; ++token)
        for (int64_t head = 0; head < kvHeads; ++head)
          for (int64_t channel = 0; channel < headDimension; ++channel) {
            const size_t index =
                cacheOffset(batch, token, head, channel, cacheCapacity,
                            kvHeads, headDimension);
            const float phase = static_cast<float>(13 * batch + 17 * token +
                                                   23 * head + 3 * channel);
            key[index] = floatToHalfBits(0.2F * std::sin(phase * 0.011F) +
                                         0.01F * (channel % 5));
          }
  }
  for (int64_t batch = 0; batch < batchCount && !latent; ++batch) {
    for (int64_t token = 0; token < cacheCapacity; ++token) {
      for (int64_t head = 0; head < kvHeads; ++head) {
        for (int64_t channel = 0; channel < headDimension; ++channel) {
          const size_t index =
              cacheOffset(batch, token, head, channel, cacheCapacity, kvHeads,
                          headDimension);
          const float phase = static_cast<float>(13 * batch + 17 * token +
                                                 23 * head + 3 * channel);
          key[index] = floatToHalfBits(0.15F * std::cos(phase * 0.013F));
          value[index] = floatToHalfBits(0.2F * std::sin(phase * 0.011F) +
                                         0.01F * (channel % 5));
        }
      }
    }
  }

  std::vector<uint16_t> mask(maskElements);
  for (int64_t batch = 0; batch < maskBatchCount; ++batch) {
    for (int64_t token = 0; token < queryTokens; ++token) {
      const bool fullyMasked = includeFullyMaskedRow &&
                               batch + 1 == maskBatchCount &&
                               token + 1 == queryTokens;
      const int64_t visibleThrough =
          std::min<int64_t>(cacheCapacity - 1, 3 + batch + 2 * token);
      for (int64_t cacheToken = 0; cacheToken < cacheCapacity; ++cacheToken) {
        // A sparse attention's mask: of every three 32-key tiles, one kept
        // for each run of 8 tokens, and of its 4-key pools every other.
        const bool dropped = sparse && (((cacheToken / 32) + token / 8) % 3 != 0 ||
                                        (cacheToken / 4 + token) % 2 != 0);
        // With a visible-row bound: about one key in eight anywhere in the
        // cache, as a top-k selection leaves them.
        // A decode step at the cache's end seeing the window of keys
        // before it (the whole cache when the window is the capacity).
        const int64_t position = cacheCapacity - queryTokens + token;
        const bool hidden =
            visibleWindow != 0
                ? cacheToken > position || cacheToken <= position - visibleWindow
            : maxVisible != 0
                ? ((static_cast<uint32_t>(cacheToken) * 2654435761U +
                    static_cast<uint32_t>(97 * token + 13 * batch)) >>
                   7) % 8 != 0
                : cacheToken > visibleThrough;
        float maskValue = fullyMasked || dropped || hidden
                              ? -std::numeric_limits<float>::infinity()
                              : (cacheToken == 1 ||
                                         (maxVisible != 0 && cacheToken % 7 == 1)
                                     ? -0.25F
                                     : 0.0F);
        const size_t index = static_cast<size_t>(
            (batch * queryTokens + token) * cacheCapacity + cacheToken);
        mask[index] = floatToHalfBits(maskValue);
      }
    }
  }

  // -1: the most keys any row leaves visible.
  if (maxVisible < 0) {
    maxVisible = 1;
    for (size_t row = 0; row < mask.size() / cacheCapacity; ++row) {
      int64_t visible = 0;
      for (int64_t cacheToken = 0; cacheToken < cacheCapacity; ++cacheToken)
        visible += !std::isinf(
            halfBitsToFloat(mask[row * cacheCapacity + cacheToken]));
      maxVisible = std::max(maxVisible, visible);
    }
  }

  std::vector<float> sinks;
  if (withSinks) {
    sinks.resize(static_cast<size_t>(queryHeads));
    for (size_t head = 0; head < sinks.size(); ++head)
      sinks[head] = 1.5F * std::sin(static_cast<float>(head) * 0.7F);
  }
  const float scale = 1.0F / std::sqrt(static_cast<float>(headDimension));
  const std::vector<float> expected = referenceAttention(
      query, key, latent ? key : value, mask, batchCount, queryTokens,
      queryHeads, kvHeads, cacheCapacity, headDimension, valueDimension,
      headDimension, maskBatchCount, scale, sinks);
  constexpr size_t guardElements = 11;
  std::vector<float> actual(outputElements + guardElements, kGuard);

  const size_t scratchBytes = std::max<size_t>(
      1, hip_token_major_gqa_scratch_size(
             batchCount, queryTokens, queryHeads, kvHeads, cacheCapacity,
             headDimension, valueDimension, maxVisible));
  DeviceBuffer queryDevice(query.size() * sizeof(float));
  DeviceBuffer keyDevice(key.size() * sizeof(uint16_t));
  DeviceBuffer valueDevice(value.size() * sizeof(uint16_t));
  DeviceBuffer maskDevice(mask.size() * sizeof(uint16_t));
  DeviceBuffer outputDevice(actual.size() * sizeof(float));
  DeviceBuffer scratchDevice(scratchBytes);
  DeviceBuffer writtenRowsDevice(writtenRows.empty()
                                     ? sizeof(int64_t)
                                     : writtenRows.size() * sizeof(int64_t));
  DeviceBuffer sinksDevice(std::max<size_t>(1, sinks.size()) * sizeof(float));
  if (!queryDevice.get() || !keyDevice.get() || !valueDevice.get() ||
      !maskDevice.get() || !outputDevice.get() || !scratchDevice.get() ||
      !writtenRowsDevice.get() || !sinksDevice.get()) {
    std::fprintf(stderr, "ggml_flash_attention_test: %s allocation failed\n",
                 name);
    return false;
  }
  if (!checkHip(hipMemcpy(queryDevice.get(), query.data(),
                          query.size() * sizeof(float), hipMemcpyHostToDevice),
                "query H2D") ||
      !checkHip(hipMemcpy(keyDevice.get(), key.data(),
                          key.size() * sizeof(uint16_t), hipMemcpyHostToDevice),
                "key H2D") ||
      !checkHip(hipMemcpy(valueDevice.get(), value.data(),
                          value.size() * sizeof(uint16_t),
                          hipMemcpyHostToDevice),
                "value H2D") ||
      !checkHip(hipMemcpy(maskDevice.get(), mask.data(),
                          mask.size() * sizeof(uint16_t),
                          hipMemcpyHostToDevice),
                "mask H2D") ||
      !checkHip(hipMemcpy(outputDevice.get(), actual.data(),
                          actual.size() * sizeof(float), hipMemcpyHostToDevice),
                "output H2D")) {
    return false;
  }
  if (!sinks.empty() &&
      !checkHip(hipMemcpy(sinksDevice.get(), sinks.data(),
                          sinks.size() * sizeof(float), hipMemcpyHostToDevice),
                "sinks H2D"))
    return false;
  if (!writtenRows.empty() &&
      !checkHip(hipMemcpy(writtenRowsDevice.get(), writtenRows.data(),
                          writtenRows.size() * sizeof(int64_t),
                          hipMemcpyHostToDevice),
                "written rows H2D")) {
    return false;
  }

  const int64_t *writtenRowsArgument =
      writtenRows.empty()
          ? nullptr
          : static_cast<const int64_t *>(writtenRowsDevice.get());
  const float *sinksArgument =
      sinks.empty() ? nullptr : static_cast<const float *>(sinksDevice.get());
  const int status =
      named ? hip_token_major_gqa_configured(
                  nullptr, static_cast<const float *>(queryDevice.get()),
                  keyDevice.get(), latent ? keyDevice.get() : valueDevice.get(),
                  maskDevice.get(), static_cast<float *>(outputDevice.get()),
                  batchCount, queryTokens, queryHeads, kvHeads, cacheCapacity,
                  writtenRowsArgument, static_cast<int64_t>(writtenRows.size()),
                  headDimension, valueDimension, headDimension, maskBatchCount,
                  scale, sinksArgument, maxVisible, scratchDevice.get(),
                  scratchBytes, named->kernel)
            : hip_token_major_gqa(
                  nullptr, static_cast<const float *>(queryDevice.get()),
                  keyDevice.get(), latent ? keyDevice.get() : valueDevice.get(),
                  maskDevice.get(), static_cast<float *>(outputDevice.get()),
                  batchCount, queryTokens, queryHeads, kvHeads, cacheCapacity,
                  writtenRowsArgument, static_cast<int64_t>(writtenRows.size()),
                  headDimension, valueDimension, headDimension, maskBatchCount,
                  scale, sinksArgument, maxVisible, scratchDevice.get(),
                  scratchBytes);
  if (status != hipSuccess ||
      !checkHip(hipMemcpy(actual.data(), outputDevice.get(),
                          actual.size() * sizeof(float), hipMemcpyDeviceToHost),
                "output D2H")) {
    std::fprintf(stderr, "ggml_flash_attention_test: %s launch status=%d\n",
                 name, status);
    return false;
  }

  float maximumDifference = 0.0F;
  for (size_t index = 0; index < outputElements; ++index) {
    maximumDifference =
        std::max(maximumDifference, std::fabs(actual[index] - expected[index]));
    if (!closeEnough(actual[index], expected[index])) {
      std::fprintf(stderr,
                   "ggml_flash_attention_test: %s mismatch at %zu: actual=%g "
                   "expected=%g\n",
                   name, index, static_cast<double>(actual[index]),
                   static_cast<double>(expected[index]));
      return false;
    }
  }
  for (size_t index = outputElements; index < actual.size(); ++index) {
    if (actual[index] != kGuard) {
      std::fprintf(stderr,
                   "ggml_flash_attention_test: %s wrote output guard %zu\n",
                   name, index - outputElements);
      return false;
    }
  }

  std::printf("%s passed; max_abs=%g\n", name,
              static_cast<double>(maximumDifference));
  return true;
}

// Calls no tile kernel takes, and malformed ones, fail rather than run.
bool testRejectedArguments() {
  DeviceBuffer buffer(1 << 16);
  if (!buffer.get())
    return false;
  const auto *f32 = static_cast<const float *>(buffer.get());
  const int64_t row = 3;
  const auto invoke = [&](int64_t heads, int64_t kvHeads, int64_t headDimension,
                          float scale, size_t scratchBytes,
                          const void *mask, const int64_t *writtenRows,
                          int64_t writtenRowCount) {
    return hip_token_major_gqa(
        nullptr, f32, buffer.get(), buffer.get(), mask,
        static_cast<float *>(buffer.get()), /*B=*/1, /*T=*/1, heads, kvHeads,
        /*C=*/8, writtenRows, writtenRowCount, headDimension, headDimension,
        headDimension, /*maskB=*/1, scale, /*sinks=*/nullptr,
        /*maxVisible=*/0, buffer.get(), scratchBytes);
  };
  const void *mask = buffer.get();
  return invoke(/*H=*/7, /*G=*/2, /*D=*/64, 1.0F, 1 << 16, mask, nullptr, 0) !=
             0 &&
         invoke(/*H=*/8, /*G=*/2, /*D=*/48, 1.0F, 1 << 16, mask, nullptr, 0) !=
             0 &&
         invoke(/*H=*/8, /*G=*/2, /*D=*/64, 0.0F, 1 << 16, mask, nullptr, 0) !=
             0 &&
         invoke(/*H=*/8, /*G=*/2, /*D=*/64, 1.0F, 1 << 16, nullptr, nullptr,
                0) != 0 &&
         invoke(/*H=*/8, /*G=*/2, /*D=*/64, 1.0F, 1 << 16, mask, nullptr, 1) !=
             0 &&
         invoke(/*H=*/8, /*G=*/2, /*D=*/64, 1.0F, 1 << 16, mask, &row, 0) != 0 &&
         // Key and value widths no kernel has.
         hip_token_major_gqa(nullptr, f32, buffer.get(), buffer.get(), mask,
                             static_cast<float *>(buffer.get()), /*B=*/1,
                             /*T=*/1, /*H=*/8, /*G=*/2, /*C=*/256, nullptr, 0,
                             /*D=*/320, /*Dv=*/128, /*W=*/320, /*maskB=*/1,
                             1.0F, nullptr, /*maxVisible=*/0, buffer.get(),
                             1 << 16) != 0 &&
         // A negative visible-row bound.
         hip_token_major_gqa(nullptr, f32, buffer.get(), buffer.get(), mask,
                             static_cast<float *>(buffer.get()), /*B=*/1,
                             /*T=*/1, /*H=*/8, /*G=*/2, /*C=*/8, nullptr, 0,
                             /*D=*/64, /*Dv=*/64, /*W=*/64, /*maskB=*/1, 1.0F,
                             nullptr, /*maxVisible=*/-1, buffer.get(),
                             1 << 16) != 0 &&
         // A named kernel the call cannot run: WMMA without an instantiation
         // for the head width, or no kernel at all.
         [&] {
           const auto configured = [&](int64_t headDimension, int kernel) {
             return hip_token_major_gqa_configured(
                 nullptr, f32, buffer.get(), buffer.get(), mask,
                 static_cast<float *>(buffer.get()), /*B=*/1, /*T=*/16,
                 /*H=*/2, /*G=*/1, /*C=*/32, nullptr, 0, headDimension,
                 headDimension, headDimension, /*maskB=*/1, 1.0F, nullptr,
                 /*maxVisible=*/0, buffer.get(), 1 << 16, kernel);
           };
           // 512-wide heads ungrouped over a cache of no whole key tiles:
           // the tile kernel has no such form (the decode kernel takes it).
           const bool tileWide =
               hip_token_major_gqa_configured(
                   nullptr, f32, buffer.get(), buffer.get(), mask,
                   static_cast<float *>(buffer.get()), /*B=*/1, /*T=*/1,
                   /*H=*/8, /*G=*/2, /*C=*/8, nullptr, 0, /*D=*/512,
                   /*Dv=*/512, /*W=*/512, /*maskB=*/1, 1.0F, nullptr,
                   /*maxVisible=*/0, buffer.get(), 1 << 16,
                   HIP_TOKEN_MAJOR_GQA_KERNEL_TILE) != 0;
           return configured(80, HIP_TOKEN_MAJOR_GQA_KERNEL_WMMA) != 0 &&
                  configured(64, 7) != 0 && tileWide &&
                  // The decode kernel takes no 16-token step.
                  configured(64, HIP_TOKEN_MAJOR_GQA_KERNEL_DECODE) != 0;
         }();
}

} // namespace

int main() {
  const int device = hipdnn_ep::test::findGfx1151Device(kTestName);
  if (device == -1) {
    std::fprintf(stderr,
                 "ggml_flash_attention_test: no gfx1151 device; skipping\n");
    return 77;
  }
  if (device < 0 || !checkHip(hipSetDevice(device), "hipSetDevice"))
    return 1;

  const bool decode =
      runCase(/*B=*/1, /*T=*/1, /*H=*/8, /*G=*/2, /*C=*/33, /*D=*/128,
              /*maskB=*/1, /*fullyMasked=*/false, "decode");
  const bool fullyMaskedDecode =
      runCase(/*B=*/1, /*T=*/1, /*H=*/4, /*G=*/2, /*C=*/7, /*D=*/64,
              /*maskB=*/1, /*fullyMasked=*/true, "fully-masked decode");
  const bool prefill =
      runCase(/*B=*/2, /*T=*/3, /*H=*/8, /*G=*/2, /*C=*/19, /*D=*/64,
              /*maskB=*/2, /*fullyMasked=*/true, "prefill");
  const bool tiledHeads =
      runCase(/*B=*/1, /*T=*/2, /*H=*/24, /*G=*/1, /*C=*/11, /*D=*/96,
              /*maskB=*/1, /*fullyMasked=*/false, "multi-tile grouped heads");
  const bool llamaDecode =
      runCase(/*B=*/1, /*T=*/1, /*H=*/24, /*G=*/8, /*C=*/256, /*D=*/128,
              /*maskB=*/1, /*fullyMasked=*/false, "Llama-sized decode");
  const bool llamaPrefill =
      runCase(/*B=*/1, /*T=*/40, /*H=*/24, /*G=*/8, /*C=*/256, /*D=*/128,
              /*maskB=*/1, /*fullyMasked=*/false, "Llama-sized prefill");
  // Three query heads a KV head: padded to groups of four for a short step.
  const bool paddedGroupDecode =
      runCase(/*B=*/2, /*T=*/2, /*H=*/24, /*G=*/8, /*C=*/256, /*D=*/128,
              /*maskB=*/2, /*fullyMasked=*/false, "padded-group decode");
  const bool paddedWideGroupDecode =
      runCase(/*B=*/1, /*T=*/1, /*H=*/12, /*G=*/2, /*C=*/512, /*D=*/64,
              /*maskB=*/1, /*fullyMasked=*/false, "padded six-head groups");
  const bool wideDecode =
      runCase(/*B=*/1, /*T=*/1, /*H=*/16, /*G=*/2, /*C=*/33, /*D=*/256,
              /*maskB=*/1, /*fullyMasked=*/false, "D=256 decode");
  // Gemma 4's 512-wide global heads, grouped over their key head (no
  // one-column 512 instance): a decode step and a prompt.
  const bool widestDecode =
      runCase(/*B=*/1, /*T=*/1, /*H=*/16, /*G=*/8, /*C=*/512, /*D=*/512,
              /*maskB=*/1, /*fullyMasked=*/false, "D=512 decode");
  const bool widestPrefill =
      runCase(/*B=*/1, /*T=*/21, /*H=*/16, /*G=*/8, /*C=*/256, /*D=*/512,
              /*maskB=*/1, /*fullyMasked=*/false, "D=512 prefill");
  // The rows a cache update just wrote bound the keys the kernel reads; the
  // mask lets the single decode token see through row 3, and the last prefill
  // token through row 7.
  const bool writtenRowsDecode =
      runCase(/*B=*/1, /*T=*/1, /*H=*/24, /*G=*/8, /*C=*/256, /*D=*/128,
              /*maskB=*/1, /*fullyMasked=*/false, "written-rows decode",
              /*writtenRows=*/{3});
  const bool writtenRowsPrefill =
      runCase(/*B=*/1, /*T=*/3, /*H=*/4, /*G=*/2, /*C=*/64, /*D=*/64,
              /*maskB=*/1, /*fullyMasked=*/false, "written-rows prefill",
              /*writtenRows=*/{5, 6, 7});
  // gpt-oss's attention: a sink per query head, eight query heads a KV head.
  const bool sinksDecode =
      runCase(/*B=*/1, /*T=*/1, /*H=*/64, /*G=*/8, /*C=*/256, /*D=*/64,
              /*maskB=*/1, /*fullyMasked=*/false, "sinks decode",
              /*writtenRows=*/{}, /*withSinks=*/true);
  const bool sinksPrefill =
      runCase(/*B=*/1, /*T=*/40, /*H=*/64, /*G=*/8, /*C=*/256, /*D=*/64,
              /*maskB=*/1, /*fullyMasked=*/true, "sinks prefill",
              /*writtenRows=*/{}, /*withSinks=*/true);
  // Mistral Small 4's latent attention: 320-wide keys, the first 256
  // columns of each its values, 32 query heads a key head.
  const bool latentDecode =
      runCase(/*B=*/1, /*T=*/1, /*H=*/32, /*G=*/1, /*C=*/512, /*D=*/320,
              /*maskB=*/1, /*fullyMasked=*/false, "latent decode",
              /*writtenRows=*/{}, /*withSinks=*/false,
              /*latentValueDimension=*/256);
  const bool latentPrefill =
      runCase(/*B=*/1, /*T=*/7, /*H=*/32, /*G=*/1, /*C=*/256, /*D=*/320,
              /*maskB=*/1, /*fullyMasked=*/true, "latent prefill",
              /*writtenRows=*/{}, /*withSinks=*/false,
              /*latentValueDimension=*/256);
  // Latent attention on the matrix cores: a decode step's keys split over
  // blocks (written rows bounding them, and the whole window), sinks joining
  // the splits' merge, and a prompt of many tiles.
  std::vector<int64_t> decodeRow = {3000};
  const bool latentSplit =
      runCase(/*B=*/1, /*T=*/1, /*H=*/32, /*G=*/1, /*C=*/4096, /*D=*/320,
              /*maskB=*/1, /*fullyMasked=*/false, "latent split decode",
              decodeRow, /*withSinks=*/false, /*latentValueDimension=*/256) &&
      runCase(/*B=*/2, /*T=*/1, /*H=*/64, /*G=*/2, /*C=*/2048, /*D=*/320,
              /*maskB=*/2, /*fullyMasked=*/true, "latent split two sequences",
              /*writtenRows=*/{}, /*withSinks=*/true,
              /*latentValueDimension=*/256) &&
      runCase(/*B=*/1, /*T=*/64, /*H=*/32, /*G=*/1, /*C=*/1024, /*D=*/320,
              /*maskB=*/1, /*fullyMasked=*/true, "latent WMMA prefill",
              /*writtenRows=*/{}, /*withSinks=*/false,
              /*latentValueDimension=*/256);
  // Every other latent width pair, with query groups the widest grouping
  // does not divide: 576-wide keys and 512-wide values twenty query heads a
  // key head (groups of four), 192 and 128 three a key head over a cache of
  // no whole tiles (one at a time), 320 and 256 sixteen a key head.
  bool latentWidths = true;
  struct LatentCase {
    int64_t tokens, queryHeads, kvHeads, capacity, keys, values;
    const char *name;
  };
  const LatentCase latentCases[] = {
      {1, 20, 1, 512, 576, 512, "latent 576/512, 20 heads decode"},
      {21, 40, 2, 256, 576, 512, "latent 576/512, 20 heads prefill"},
      {3, 16, 1, 512, 576, 512, "latent 576/512, 16 heads"},
      {1, 48, 16, 100, 192, 128, "latent 192/128, 3 heads decode"},
      {12, 48, 16, 100, 192, 128, "latent 192/128, 3 heads prefill"},
      {5, 32, 2, 256, 192, 128, "latent 192/128, 16 heads"},
      {1, 16, 1, 256, 320, 256, "latent 320/256, 16 heads decode"},
      {9, 16, 1, 256, 320, 256, "latent 320/256, 16 heads prefill"},
  };
  for (const LatentCase &c : latentCases)
    latentWidths &=
        runCase(/*B=*/1, c.tokens, c.queryHeads, c.kvHeads, c.capacity, c.keys,
                /*maskB=*/1, /*fullyMasked=*/false, c.name,
                /*writtenRows=*/{}, /*withSinks=*/false,
                /*latentValueDimension=*/c.values);
  // 512-wide heads without a group that divides them, padded to one at any
  // step's length: one query head a key head, and three.
  const bool widestPadded =
      runCase(/*B=*/1, /*T=*/12, /*H=*/2, /*G=*/2, /*C=*/256, /*D=*/512,
              /*maskB=*/1, /*fullyMasked=*/false, "D=512 one head a group") &&
      runCase(/*B=*/1, /*T=*/12, /*H=*/6, /*G=*/2, /*C=*/256, /*D=*/512,
              /*maskB=*/1, /*fullyMasked=*/false, "D=512 three heads a group");
  // Prompts on the matrix cores (16 tokens or more): every head width they
  // take, twelve query heads a key head, a sparse mask whose dead tiles are
  // skipped, two mask batches with a fully masked row, written rows.
  const bool wmmaSparse =
      runCase(/*B=*/1, /*T=*/40, /*H=*/24, /*G=*/2, /*C=*/512, /*D=*/256,
              /*maskB=*/1, /*fullyMasked=*/false, "WMMA D=256 sparse prefill",
              /*writtenRows=*/{}, /*withSinks=*/false,
              /*latentValueDimension=*/0, /*sparse=*/true);
  const bool wmmaBatches =
      runCase(/*B=*/2, /*T=*/17, /*H=*/8, /*G=*/1, /*C=*/96, /*D=*/128,
              /*maskB=*/2, /*fullyMasked=*/true, "WMMA D=128 two batches");
  std::vector<int64_t> lastRows;
  for (int64_t row = 40; row < 60; ++row)
    lastRows.push_back(row);
  const bool wmmaWritten =
      runCase(/*B=*/1, /*T=*/20, /*H=*/8, /*G=*/2, /*C=*/64, /*D=*/64,
              /*maskB=*/1, /*fullyMasked=*/false, "WMMA D=64 written rows",
              lastRows);
  // Both kernels, named by the caller.
  bool named = true;
  const NamedKernel kernels[] = {{HIP_TOKEN_MAJOR_GQA_KERNEL_WMMA},
                                 {HIP_TOKEN_MAJOR_GQA_KERNEL_TILE}};
  for (const NamedKernel &kernel : kernels) {
    for (const int64_t width :
         {int64_t{64}, int64_t{128}, int64_t{256}, int64_t{512}}) {
      // The tile kernel takes 512-wide heads only in its grouped shapes.
      if (width == 512 && kernel.kernel == HIP_TOKEN_MAJOR_GQA_KERNEL_TILE)
        continue;
      char name[96];
      std::snprintf(name, sizeof(name), "kernel %d, D=%lld", kernel.kernel,
                    static_cast<long long>(width));
      named &= runCase(/*B=*/1, /*T=*/24, /*H=*/12, /*G=*/1, /*C=*/192, width,
                       /*maskB=*/1, /*fullyMasked=*/true, name,
                       /*writtenRows=*/{}, /*withSinks=*/false,
                       /*latentValueDimension=*/0, /*sparse=*/true, &kernel);
    }
  }
  // Sinks in the WMMA kernel (gpt-oss' prompt attention).
  const NamedKernel wmmaKernel = {HIP_TOKEN_MAJOR_GQA_KERNEL_WMMA};
  for (const int64_t width : {int64_t{64}, int64_t{128}})
    named &= runCase(/*B=*/1, /*T=*/33, /*H=*/16, /*G=*/2, /*C=*/160, width,
                     /*maskB=*/1, /*fullyMasked=*/false, "WMMA sinks",
                     /*writtenRows=*/{}, /*withSinks=*/true,
                     /*latentValueDimension=*/0, /*sparse=*/false, &wmmaKernel);
  // A bound on the visible keys well under the capacity: each query reads
  // only its visible rows. Qwen3.8's sparse attention (256-wide heads,
  // twelve a key head), two sequences with sinks, a capacity of no whole key
  // tiles (heads one at a time), a fully masked row, a bound a tile short of
  // a whole list, and one too close to the capacity to gather.
  const bool gathered =
      runCase(/*B=*/1, /*T=*/1, /*H=*/24, /*G=*/2, /*C=*/4096, /*D=*/256,
              /*maskB=*/1, /*fullyMasked=*/false, "gathered D=256 decode",
              /*writtenRows=*/{}, /*withSinks=*/false,
              /*latentValueDimension=*/0, /*sparse=*/false, nullptr,
              /*maxVisible=*/-1) &&
      runCase(/*B=*/2, /*T=*/1, /*H=*/8, /*G=*/2, /*C=*/1024, /*D=*/128,
              /*maskB=*/2, /*fullyMasked=*/false, "gathered two sequences",
              /*writtenRows=*/{}, /*withSinks=*/true,
              /*latentValueDimension=*/0, /*sparse=*/false, nullptr,
              /*maxVisible=*/-1) &&
      runCase(/*B=*/1, /*T=*/1, /*H=*/4, /*G=*/4, /*C=*/1000, /*D=*/64,
              /*maskB=*/1, /*fullyMasked=*/false, "gathered ungrouped heads",
              /*writtenRows=*/{}, /*withSinks=*/false,
              /*latentValueDimension=*/0, /*sparse=*/false, nullptr,
              /*maxVisible=*/-1) &&
      runCase(/*B=*/2, /*T=*/1, /*H=*/8, /*G=*/2, /*C=*/1024, /*D=*/128,
              /*maskB=*/2, /*fullyMasked=*/true, "gathered fully masked",
              /*writtenRows=*/{}, /*withSinks=*/false,
              /*latentValueDimension=*/0, /*sparse=*/false, nullptr,
              /*maxVisible=*/-1) &&
      runCase(/*B=*/1, /*T=*/1, /*H=*/24, /*G=*/2, /*C=*/2048, /*D=*/256,
              /*maskB=*/1, /*fullyMasked=*/false, "gathered loose bound",
              /*writtenRows=*/{}, /*withSinks=*/false,
              /*latentValueDimension=*/0, /*sparse=*/false, nullptr,
              /*maxVisible=*/700) &&
      runCase(/*B=*/1, /*T=*/1, /*H=*/24, /*G=*/2, /*C=*/2048, /*D=*/256,
              /*maskB=*/1, /*fullyMasked=*/false, "dense under a wide bound",
              /*writtenRows=*/{}, /*withSinks=*/false,
              /*latentValueDimension=*/0, /*sparse=*/false, nullptr,
              /*maxVisible=*/1500);
  // The streaming decode kernel, named: head widths 64 to 512, one to
  // sixteen query rows a KV head (heads times tokens), a whole cache and a
  // sliding window of it, written rows bounding the keys, sinks, two
  // sequences with their own masks.
  bool decodeKernel = true;
  {
    const NamedKernel decodeNamed = {HIP_TOKEN_MAJOR_GQA_KERNEL_DECODE};
    struct DecodeCase {
      int64_t batch, tokens, heads, kvHeads, capacity, width, window;
      bool sinks;
      const char *name;
    };
    const DecodeCase decodeCases[] = {
        {1, 1, 64, 8, 2048, 64, 2048, true, "decode D=64 8 heads a KV head"},
        {1, 1, 64, 8, 1024, 64, 128, true, "decode D=64 sliding window"},
        {1, 1, 32, 8, 1536, 128, 1536, false, "decode D=128 4 heads"},
        {2, 1, 16, 2, 1024, 256, 1024, false, "decode D=256 two sequences"},
        {1, 1, 24, 4, 777, 256, 777, false, "decode D=256 6 heads, odd cache"},
        {1, 2, 8, 4, 1024, 256, 300, false, "decode D=256 two tokens"},
        {1, 1, 16, 2, 512, 512, 512, false, "decode D=512"},
        {1, 1, 32, 2, 1024, 256, 1024, false, "decode D=256 16 heads"},
        {1, 4, 16, 4, 640, 128, 640, true, "decode D=128 four tokens"},
    };
    for (const DecodeCase &c : decodeCases)
      decodeKernel &=
          runCase(c.batch, c.tokens, c.heads, c.kvHeads, c.capacity, c.width,
                  /*maskB=*/c.batch, /*fullyMasked=*/false, c.name,
                  /*writtenRows=*/{}, c.sinks, /*latentValueDimension=*/0,
                  /*sparse=*/false, &decodeNamed, /*maxVisible=*/0, c.window);
    // Written rows bound the keys the kernel reads.
    std::vector<int64_t> last = {2047};
    decodeKernel &= runCase(/*B=*/1, /*T=*/1, /*H=*/64, /*G=*/8, /*C=*/2048,
                            /*D=*/64, /*maskB=*/1, /*fullyMasked=*/false,
                            "decode written rows", last, /*withSinks=*/false,
                            /*latentValueDimension=*/0, /*sparse=*/false,
                            &decodeNamed, /*maxVisible=*/0, /*window=*/700);
  }
  const bool rejected = testRejectedArguments();
  return gathered && decode && fullyMaskedDecode && prefill && tiledHeads && llamaDecode &&
                 llamaPrefill && paddedGroupDecode && paddedWideGroupDecode &&
                 wideDecode && widestDecode && widestPrefill &&
                 writtenRowsDecode && writtenRowsPrefill && sinksDecode &&
                 sinksPrefill && latentDecode && latentPrefill && latentWidths &&
                 latentSplit &&
                 widestPadded && wmmaSparse && decodeKernel &&
                 wmmaBatches && wmmaWritten && named && rejected
             ? 0
             : 1;
}
