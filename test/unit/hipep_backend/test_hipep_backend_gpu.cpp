/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

//===- test_hipep_backend_gpu.cpp - one ggml graph on the GPU -------------===//
//
// A ggml graph through the whole path on the GPU, as ggml-hip drives it:
// libhipep_backend admits, compiles and runs a chain of three products by
// packed model weights of different encodings (Q4_K, Q4_0, Q8_0). The split
// is compiled once at M = 3; its dynamic-shape code must then serve M = 7
// without compiling again, and a new context on the same cache must load it
// and run M = 5. Two contexts on one empty cache then compile the split at
// the same time on two threads: each must run it at M = 4, and a third
// context must load what they left. Each product is compared with a float64
// reference computed
// from the GPU's own input to it, with operands rounded to F16 as the
// arithmetic GGML grants permits. Exits 77 without a GPU. When the device's
// processor is in the comma-separated list of processors the compiler backend
// targets, a rejected encoding fails the test; on any other device it skips
// (77). The test compiles into its own directory below the cache directory
// and removes only that directory.
//
// Usage: test-hipep-backend-gpu <cache directory> [<processor>,...]
//===----------------------------------------------------------------------===//

#include "ggml_graph_builder.h"
#include "hipep_backend.h"

#include <hip/hip_runtime.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

using namespace hipep_backend_test;

namespace {

constexpr int32_t kQ80 = 8;
constexpr int64_t kInput = 512, kHidden = 256, kInner = 128, kOutput = 64;

float halfToFloat(uint16_t h) {
  const uint32_t sign = (h >> 15) & 1, exponent = (h >> 10) & 31,
                 mantissa = h & 1023;
  float value;
  if (exponent == 0)
    value = std::ldexp(static_cast<float>(mantissa), -24);
  else if (exponent == 31)
    value = mantissa ? NAN : INFINITY;
  else
    value = std::ldexp(static_cast<float>(mantissa | 1024), exponent - 25);
  return sign ? -value : value;
}

/// Round to the nearest F16 value (normal range; the tests stay inside it).
uint16_t floatToHalf(float value) {
  const float magnitude = std::fabs(value);
  uint16_t sign = std::signbit(value) ? 0x8000 : 0;
  if (magnitude < std::ldexp(1.0f, -24))
    return sign;
  int exponent;
  std::frexp(magnitude, &exponent); // magnitude = f * 2^exponent, f in [0.5, 1)
  if (exponent < -13) {             // subnormal
    const auto mantissa =
        static_cast<uint16_t>(std::nearbyint(std::ldexp(magnitude, 24)));
    return sign | mantissa;
  }
  const auto scaled = static_cast<uint32_t>(
      std::nearbyint(std::ldexp(magnitude, 11 - exponent)));
  uint32_t biased = static_cast<uint32_t>(exponent + 14), mantissa = scaled;
  if (mantissa == 2048) {
    mantissa = 1024;
    ++biased;
  }
  return sign | static_cast<uint16_t>(biased << 10) |
         static_cast<uint16_t>(mantissa & 1023);
}

float roundToHalf(float value) { return halfToFloat(floatToHalf(value)); }

/// Random blocks of `format` for `rows` x `columns` weights, with scales
/// small enough that three products stay in F16 range.
std::vector<uint8_t> randomWeights(int32_t format, int64_t rows,
                                   int64_t columns, std::mt19937 &random) {
  const auto layout = *hip::ggml::typeLayout(format);
  const int64_t blocks = rows * (columns / layout.blockElements);
  std::vector<uint8_t> bytes(static_cast<size_t>(blocks * layout.typeSize));
  std::uniform_int_distribution<int> byte(0, 255);
  std::uniform_real_distribution<float> scale(0.002f, 0.02f);
  for (uint8_t &b : bytes)
    b = static_cast<uint8_t>(byte(random));
  for (int64_t i = 0; i < blocks; ++i) {
    uint8_t *block = bytes.data() + i * layout.typeSize;
    const uint16_t d = floatToHalf(scale(random));
    std::memcpy(block, &d, 2);
    if (format == kQ4K) {
      const uint16_t dmin = floatToHalf(scale(random));
      std::memcpy(block + 2, &dmin, 2);
    }
  }
  return bytes;
}

/// ggml's dequantize_row_q4_K, q4_0 and q8_0, for one row of `columns`.
void decodeRow(int32_t format, const uint8_t *row, int64_t columns,
               float *out) {
  const auto layout = *hip::ggml::typeLayout(format);
  for (int64_t b = 0; b < columns / layout.blockElements; ++b) {
    const uint8_t *block = row + b * layout.typeSize;
    float *y = out + b * layout.blockElements;
    uint16_t bits;
    std::memcpy(&bits, block, 2);
    const float d = halfToFloat(bits);
    if (format == kQ40) {
      for (int j = 0; j < 16; ++j) {
        y[j] = d * static_cast<float>((block[2 + j] & 15) - 8);
        y[j + 16] = d * static_cast<float>((block[2 + j] >> 4) - 8);
      }
    } else if (format == kQ80) {
      for (int j = 0; j < 32; ++j)
        y[j] = d * static_cast<float>(static_cast<int8_t>(block[2 + j]));
    } else {
      std::memcpy(&bits, block + 2, 2);
      const float dmin = halfToFloat(bits);
      const uint8_t *scales = block + 4, *q = block + 16;
      const auto scaleMin = [&](int j, int &sc, int &m) {
        if (j < 4) {
          sc = scales[j] & 63;
          m = scales[j + 4] & 63;
        } else {
          sc = (scales[j + 4] & 15) | ((scales[j - 4] >> 6) << 4);
          m = (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4);
        }
      };
      for (int j = 0, is = 0; j < 256; j += 64, is += 2, q += 32) {
        int sc, m;
        scaleMin(is, sc, m);
        const float d1 = d * static_cast<float>(sc),
                    m1 = dmin * static_cast<float>(m);
        scaleMin(is + 1, sc, m);
        const float d2 = d * static_cast<float>(sc),
                    m2 = dmin * static_cast<float>(m);
        for (int l = 0; l < 32; ++l) {
          y[j + l] = d1 * static_cast<float>(q[l] & 15) - m1;
          y[j + l + 32] = d2 * static_cast<float>(q[l] >> 4) - m2;
        }
      }
    }
  }
}

/// One product of the chain: its weight and the host copy of its blocks.
struct Layer {
  int32_t format;
  int64_t columns, rows; // K, N
  std::vector<uint8_t> blocks;
  std::vector<float> decoded; // N x K, F16-rounded
};

/// Whether `y` (M x N) is `x` (M x K) times the layer's weights within the
/// bound for reordered F32 sums of F16-rounded products.
bool matches(const Layer &layer, const std::vector<float> &x,
             const std::vector<float> &y, int64_t m, const char *label) {
  int wrong = 0;
  double worst = 0;
  for (int64_t r = 0; r < m; ++r)
    for (int64_t n = 0; n < layer.rows; ++n) {
      double sum = 0, magnitude = 0;
      for (int64_t k = 0; k < layer.columns; ++k) {
        const double term =
            static_cast<double>(roundToHalf(x[r * layer.columns + k])) *
            layer.decoded[n * layer.columns + k];
        sum += term;
        magnitude += std::fabs(term);
      }
      const double bound = 1e-5 * magnitude * layer.columns + 1e-30;
      const double error = std::fabs(y[r * layer.rows + n] - sum);
      worst = std::max(worst, error / bound);
      wrong += !(error <= bound);
    }
  std::printf("  %s M=%lld: worst error %.3f of bound%s\n", label,
              static_cast<long long>(m), worst, wrong ? " FAIL" : "");
  return wrong == 0;
}

struct Graph {
  Context context;
  Tensor *input = nullptr;
  std::vector<Tensor *> weights, nodes;
};

/// The chain at M rows, built as llama.cpp builds a split of it.
Graph buildGraph(const std::vector<Layer> &layers, int64_t m) {
  Graph g;
  g.input = Context::named(g.context.tensor(kF32, {kInput, m}), "inp_embd");
  Tensor *x = g.input;
  const char *names[] = {"blk.0.ffn_up.weight", "blk.0.ffn_gate.weight",
                         "blk.0.ffn_down.weight"};
  for (size_t i = 0; i < layers.size(); ++i) {
    Tensor *w = Context::named(
        g.context.tensor(layers[i].format, {layers[i].columns, layers[i].rows}),
        names[i]);
    x = g.context.mulMat(w, x);
    g.weights.push_back(w);
    g.nodes.push_back(x);
  }
  return g;
}

int failures = 0;

void check(bool passed, const char *what) {
  if (!passed) {
    std::printf("  FAILED: %s\n", what);
    ++failures;
  }
}

/// Reports what the backend said when a find or compile returned no code.
void reportStatus(hipep_backend_ctx *ctx, hipep_backend_code *code,
                  int status) {
  if (code == nullptr || status != HIPEP_BACKEND_STATUS_READY)
    std::printf("  status %d: %s\n", status,
                ctx ? hipep_backend_last_error(ctx) : "no context");
}

#define HIP_CHECK(call)                                                        \
  do {                                                                         \
    if ((call) != hipSuccess) {                                                \
      std::fprintf(stderr, "HIP error at %s:%d\n", __FILE__, __LINE__);        \
      return false;                                                            \
    }                                                                          \
  } while (0)

#ifndef HIPDNN_EP_DISABLE_VENDOR_BLAS
bool checkDenseProduct(hipep_backend_ctx *ctx, int32_t type, int64_t rows,
                       bool writeCache = false) {
  constexpr int64_t width = 64, outputs = 16;
  Context graph;
  Tensor *weight =
      Context::named(graph.tensor(type, {width, outputs}), "projection.weight");
  Tensor *input = graph.tensor(kF32, {width, rows});
  Tensor *product = graph.mulMat(weight, input);
  Tensor *cache = nullptr, *indices = nullptr, *written = nullptr;
  std::vector<const Tensor *> nodes;
  if (writeCache) {
    cache = Context::named(graph.tensor(kF16, {width, 1024}), "cache_k_l0");
    indices = Context::named(graph.tensor(kI64, {rows}), "self_k_idxs");
    written = graph.setRows(cache, input, indices);
    nodes.push_back(written);
  }
  nodes.push_back(product);
  SplitDescBuilder builder(nodes, {weight->name}, {"cache_k_l0"});
  auto desc = builder.desc();
  int status = -1;
  auto *code = hipep_backend_compile(ctx, &desc, 1, &status);
  if (!code) {
    reportStatus(ctx, code, status);
    return false;
  }
  std::vector<void *> memory(builder.tensors.size());
  for (size_t index = 0; index < memory.size(); ++index) {
    const auto &tensor = builder.tensors[index];
    if (builder.originals[index] == written)
      memory[index] = memory[builder.indexOf(cache)];
    else
      HIP_CHECK(hipMalloc(&memory[index], tensor.nb[3] * tensor.ne[3]));
  }
  if (writeCache) {
    std::vector<int64_t> ids(rows);
    for (int64_t row = 0; row < rows; ++row)
      ids[row] = row;
    HIP_CHECK(hipMemcpy(memory[builder.indexOf(indices)], ids.data(),
                        ids.size() * sizeof(int64_t), hipMemcpyHostToDevice));
  }
  const float value =
      writeCache ? 1.0f : (rows >= 64 ? 2048.0f : 1.000244140625f);
  std::vector<float> activations(width * rows, value);
  HIP_CHECK(hipMemcpy(memory[builder.indexOf(input)], activations.data(),
                      activations.size() * sizeof(float),
                      hipMemcpyHostToDevice));
  void *matrix = memory[builder.indexOf(weight)];
  if (type == kF32) {
    std::vector<float> weights(width * outputs, 1.0f);
    HIP_CHECK(hipMemcpy(matrix, weights.data(), weights.size() * sizeof(float),
                        hipMemcpyHostToDevice));
  } else {
    std::vector<uint16_t> weights(width * outputs,
                                  type == kF16 ? floatToHalf(1.0f) : 0x3f80);
    HIP_CHECK(hipMemcpy(matrix, weights.data(),
                        weights.size() * sizeof(uint16_t),
                        hipMemcpyHostToDevice));
  }
  HIP_CHECK(hipDeviceSynchronize());
  bool ok = hipep_backend_run(code, memory.data(), nullptr) == 0 &&
            hipep_backend_synchronize(code) == 0;
  if (ok) {
    std::vector<float> result(rows * outputs);
    HIP_CHECK(hipMemcpy(result.data(), memory[builder.indexOf(product)],
                        result.size() * sizeof(float), hipMemcpyDeviceToHost));
    for (float actual : result)
      if (actual != width * value) {
        std::fprintf(stderr, "expected %g, got %g\n", width * value, actual);
        ok = false;
        break;
      }
  }
  for (size_t index = 0; index < memory.size(); ++index)
    if (builder.originals[index] != written)
      HIP_CHECK(hipFree(memory[index]));
  return ok;
}

#endif

bool checkStreamErrors(hipep_backend_ctx *ctx) {
  Context graph;
  constexpr int64_t width = 256;
  Tensor *table = Context::named(graph.tensor(kQ4K, {width, 8}), "table");
  Tensor *ids = Context::named(graph.tensor(kI32, {2}), "ids");
  Tensor *rows = graph.getRows(table, ids);
  SplitDescBuilder builder({rows}, {table->name});
  auto desc = builder.desc();
  int status = -1;
  auto *code = hipep_backend_compile(ctx, &desc, 1, &status);
  if (!code) {
    reportStatus(ctx, code, status);
    return false;
  }
  std::vector<void *> memory(builder.tensors.size());
  for (size_t index = 0; index < memory.size(); ++index) {
    const auto &tensor = builder.tensors[index];
    const size_t bytes = tensor.nb[3] * tensor.ne[3];
    HIP_CHECK(hipMalloc(&memory[index], bytes));
    if (builder.originals[index] == table)
      HIP_CHECK(hipMemset(memory[index], 0, bytes));
  }
  hipStream_t stream = nullptr;
  HIP_CHECK(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
  auto run = [&](hipStream_t caller) {
    return hipep_backend_run(code, memory.data(), caller);
  };
  void *indices = memory[builder.indexOf(ids)];
  HIP_CHECK(hipMemset(indices, 0, 2 * sizeof(int32_t)));
  HIP_CHECK(hipDeviceSynchronize());
  bool ok = run(nullptr) == 0;
  HIP_CHECK(hipLaunchHostFunc(
      stream,
      [](void *) {
        std::this_thread::sleep_for(std::chrono::milliseconds(400));
      },
      nullptr));
  const auto start = std::chrono::steady_clock::now();
  ok &= run(stream) == 0;
  ok &=
      std::chrono::steady_clock::now() - start < std::chrono::milliseconds(300);
  ok &= hipep_backend_synchronize(code) == 0;
  HIP_CHECK(hipMemsetAsync(indices, 1, 2 * sizeof(int32_t), stream));
  ok &= run(stream) == 0;
  ok &= hipep_backend_synchronize(code) != 0;
  ok &= hipep_backend_synchronize(code) == 0;
  ok &= run(nullptr) != 0;
  ok &= run(stream) == 0;
  HIP_CHECK(hipMemsetAsync(indices, 0, 2 * sizeof(int32_t), stream));
  void *output = memory[builder.indexOf(rows)];
  int32_t result[2 * width];
  HIP_CHECK(hipMemsetAsync(output, 1, sizeof(result), stream));
  ok &= run(stream) == 0;
  HIP_CHECK(hipMemcpyAsync(result, output, sizeof(result),
                           hipMemcpyDeviceToHost, stream));
  HIP_CHECK(hipStreamSynchronize(stream));
  for (int32_t value : result)
    ok &= value == 0;
  ok &= run(nullptr) == 0;
  ok &= hipep_backend_synchronize(code) != 0;
  ok &= hipep_backend_synchronize(code) == 0;
  HIP_CHECK(hipStreamDestroy(stream));
  for (void *buffer : memory)
    HIP_CHECK(hipFree(buffer));
  return ok;
}

/// Runs `code` on the chain at M rows and checks every product.
bool runAndCheck(hipep_backend_ctx *ctx, hipep_backend_code *code,
                 const std::vector<Layer> &layers, int64_t m,
                 std::mt19937 &random) {
  Graph g = buildGraph(layers, m);
  SplitDescBuilder builder(
      {g.nodes.begin(), g.nodes.end()},
      {g.weights[0]->name, g.weights[1]->name, g.weights[2]->name});
  std::vector<void *> memory(builder.tensors.size(), nullptr);
  std::vector<float> input(static_cast<size_t>(kInput * m));
  std::uniform_real_distribution<float> value(-1.0f, 1.0f);
  for (float &v : input)
    v = value(random);
  bool ok = true;
  for (size_t i = 0; i < builder.tensors.size(); ++i) {
    const hipep_backend_tensor_desc &t = builder.tensors[i];
    const size_t bytes = static_cast<size_t>(t.nb[3] * t.ne[3]);
    HIP_CHECK(hipMalloc(&memory[i], bytes));
    const Tensor *original = builder.originals[i];
    if (original == g.input)
      HIP_CHECK(
          hipMemcpy(memory[i], input.data(), bytes, hipMemcpyHostToDevice));
    for (size_t l = 0; l < layers.size(); ++l)
      if (original == g.weights[l])
        HIP_CHECK(hipMemcpy(memory[i], layers[l].blocks.data(), bytes,
                            hipMemcpyHostToDevice));
  }
  if (hipep_backend_run(code, memory.data(), nullptr) != 0) {
    std::printf("  run failed: %s\n", hipep_backend_last_error(ctx));
    ok = false;
  }
  HIP_CHECK(hipDeviceSynchronize());
  std::vector<float> x = input;
  for (size_t l = 0; ok && l < layers.size(); ++l) {
    std::vector<float> y(static_cast<size_t>(layers[l].rows * m));
    HIP_CHECK(hipMemcpy(y.data(), memory[builder.indexOf(g.nodes[l])],
                        y.size() * sizeof(float), hipMemcpyDeviceToHost));
    const std::string label =
        hip::ggml::typeName(layers[l].format).value_or("?");
    ok = matches(layers[l], x, y, m, label.c_str()) && ok;
    x = std::move(y);
  }
  for (void *p : memory)
    (void)hipFree(p);
  return ok;
}

hipep_backend_split_desc descFor(const std::vector<Layer> &layers, int64_t m,
                                 Graph &graph, SplitDescBuilder *&builder) {
  graph = buildGraph(layers, m);
  builder = new SplitDescBuilder(
      {graph.nodes.begin(), graph.nodes.end()},
      {graph.weights[0]->name, graph.weights[1]->name, graph.weights[2]->name});
  return builder->desc();
}

/// The device's processor name without target features ("gfx1151").
std::string deviceProcessor(int device) {
  hipDeviceProp_t properties;
  if (hipGetDeviceProperties(&properties, device) != hipSuccess)
    return {};
  const std::string name = properties.gcnArchName;
  return name.substr(0, name.find(':'));
}

/// Whether |processor| is in the comma-separated |list|.
bool listed(const std::string &list, const std::string &processor) {
  std::stringstream stream(list);
  for (std::string item; std::getline(stream, item, ',');)
    if (!item.empty() && item == processor)
      return true;
  return false;
}

} // namespace

int main(int argc, char **argv) {
  if (argc != 2 && argc != 3) {
    std::fprintf(stderr,
                 "usage: %s <cache directory> [--runtime|<processor>,...]\n",
                 argv[0]);
    return 2;
  }
  int devices = 0;
  const hipError_t counted = hipGetDeviceCount(&devices);
  if (counted != hipSuccess && counted != hipErrorNoDevice) {
    std::fprintf(stderr, "HIP initialization failed: %s\n",
                 hipGetErrorString(counted));
    return 2;
  }
  if (counted == hipErrorNoDevice || devices == 0) {
    std::printf("skipped: no HIP device\n");
    return 77;
  }
  const std::string processor = deviceProcessor(0);
  const bool targeted = argc == 3 && listed(argv[2], processor);
  // A directory of this run's own below the given one: earlier runs and other
  // processes sharing the cache directory are left alone.
  const auto stamp =
      std::chrono::steady_clock::now().time_since_epoch().count();
  const std::filesystem::path cache =
      std::filesystem::path(argv[1]) /
      ("gpu-graph-" + std::to_string(stamp) + "-" +
       std::to_string(std::random_device{}()));
  std::error_code created;
  std::filesystem::create_directories(cache, created);
  if (created) {
    std::fprintf(stderr, "cannot create %s: %s\n", cache.string().c_str(),
                 created.message().c_str());
    return 2;
  }
  const std::string cacheDirectory = cache.string();
  if (argc == 3 && std::strcmp(argv[2], "--runtime") == 0) {
    auto *ctx = hipep_backend_open(0, cacheDirectory.c_str());
    check(ctx != nullptr, "open runtime context");
    if (ctx) {
      check(checkStreamErrors(ctx), "stream ordering and error reporting");
#ifndef HIPDNN_EP_DISABLE_VENDOR_BLAS
      check(checkDenseProduct(ctx, kF16, 64), "scaled f16 product above 65504");
      check(checkDenseProduct(ctx, kF16, 64, true), "f16 KV split at 64 rows");
      check(checkDenseProduct(ctx, kF16, 128, true),
            "f16 KV split at 128 rows");
      check(checkDenseProduct(ctx, kF16, 63), "f16 weight with f32 product");
      check(checkDenseProduct(ctx, kBF16, 5), "bf16 weight with f32 product");
      check(checkDenseProduct(ctx, kF32, 5), "f32 router product");
#endif
      hipep_backend_close(ctx);
    }
    std::filesystem::remove_all(cache);
    return failures ? 1 : 0;
  }
  std::mt19937 random(2026);
  std::vector<Layer> layers = {{kQ4K, kInput, kHidden, {}, {}},
                               {kQ40, kHidden, kInner, {}, {}},
                               {kQ80, kInner, kOutput, {}, {}}};
  for (Layer &layer : layers) {
    layer.blocks =
        randomWeights(layer.format, layer.rows, layer.columns, random);
    layer.decoded.resize(static_cast<size_t>(layer.rows * layer.columns));
    const size_t rowBytes = layer.blocks.size() / layer.rows;
    for (int64_t n = 0; n < layer.rows; ++n)
      decodeRow(layer.format, layer.blocks.data() + n * rowBytes, layer.columns,
                layer.decoded.data() + n * layer.columns);
    for (float &w : layer.decoded)
      w = roundToHalf(w);
  }

  hipep_backend_ctx *ctx = hipep_backend_open(0, cacheDirectory.c_str());
  if (ctx == nullptr) {
    std::fprintf(stderr, "cannot open HIP device 0\n");
    std::filesystem::remove_all(cache);
    return 2;
  }
  {
    Graph graph;
    SplitDescBuilder *builder = nullptr;
    descFor(layers, 3, graph, builder);
    for (const Tensor *node : graph.nodes) {
      SplitDescBuilder one({node},
                           {graph.weights[0]->name, graph.weights[1]->name,
                            graph.weights[2]->name});
      const hipep_backend_split_desc d = one.desc();
      if (!hipep_backend_supports(ctx, &d)) {
        const std::string encoding =
            hip::ggml::typeName(node->src[0]->type).value_or("?");
        hipep_backend_close(ctx);
        delete builder;
        std::filesystem::remove_all(cache);
        if (targeted) {
          std::fprintf(stderr,
                       "FAIL: %s rejects %s although the compiler backend "
                       "targets it\n",
                       processor.c_str(), encoding.c_str());
          return 1;
        }
        std::printf("skipped: the compiler does not lower %s on %s\n",
                    encoding.c_str(), processor.c_str());
        return 77;
      }
    }
    delete builder;
  }

  std::printf("compile at M = 3\n");
  Graph graph3;
  SplitDescBuilder *builder3 = nullptr;
  const hipep_backend_split_desc d3 = descFor(layers, 3, graph3, builder3);
  int status = -1;
  hipep_backend_code *code3 = hipep_backend_compile(ctx, &d3, 1, &status);
  reportStatus(ctx, code3, status);
  check(code3 != nullptr && status == HIPEP_BACKEND_STATUS_READY,
        "the split compiles");
  if (code3)
    check(runAndCheck(ctx, code3, layers, 3, random), "M = 3 runs correctly");

  std::printf("reuse the dynamic-shape code at M = 7\n");
  Graph graph7;
  SplitDescBuilder *builder7 = nullptr;
  const hipep_backend_split_desc d7 = descFor(layers, 7, graph7, builder7);
  hipep_backend_code *code7 = hipep_backend_find(ctx, &d7, &status);
  reportStatus(ctx, code7, status);
  check(code7 != nullptr && status == HIPEP_BACKEND_STATUS_READY,
        "M = 7 finds the code compiled at M = 3");
  if (code7)
    check(runAndCheck(ctx, code7, layers, 7, random), "M = 7 runs correctly");
  hipep_backend_close(ctx);

  std::printf("load from the cache in a new context at M = 5\n");
  ctx = hipep_backend_open(0, cacheDirectory.c_str());
  Graph graph5;
  SplitDescBuilder *builder5 = nullptr;
  const hipep_backend_split_desc d5 = descFor(layers, 5, graph5, builder5);
  hipep_backend_code *code5 =
      ctx ? hipep_backend_find(ctx, &d5, &status) : nullptr;
  reportStatus(ctx, code5, status);
  check(code5 != nullptr && status == HIPEP_BACKEND_STATUS_READY,
        "a new context finds the cached code");
  if (code5)
    check(runAndCheck(ctx, code5, layers, 5, random), "M = 5 runs correctly");
  if (ctx)
    hipep_backend_close(ctx);

  std::printf("two contexts compile the split into one empty cache at once\n");
  const std::filesystem::path shared = cache / "shared";
  std::filesystem::create_directories(shared, created);
  const std::string sharedDirectory = shared.string();
  Graph graph4;
  SplitDescBuilder *builder4 = nullptr;
  const hipep_backend_split_desc d4 = descFor(layers, 4, graph4, builder4);
  hipep_backend_ctx *contexts[2] = {
      hipep_backend_open(0, sharedDirectory.c_str()),
      hipep_backend_open(0, sharedDirectory.c_str())};
  check(contexts[0] != nullptr && contexts[1] != nullptr,
        "two contexts open on one cache");
  if (contexts[0] && contexts[1]) {
    hipep_backend_code *codes[2] = {nullptr, nullptr};
    int statuses[2] = {-1, -1};
    std::string errors[2];
    // The backend's last error is per thread, so each compiling thread keeps
    // its own.
    std::vector<std::thread> compilers;
    for (int i = 0; i < 2; ++i)
      compilers.emplace_back([&, i] {
        codes[i] = hipep_backend_compile(contexts[i], &d4, 1, &statuses[i]);
        errors[i] = hipep_backend_last_error(contexts[i]);
      });
    for (std::thread &compiler : compilers)
      compiler.join();
    for (int i = 0; i < 2; ++i) {
      if (codes[i] == nullptr || statuses[i] != HIPEP_BACKEND_STATUS_READY)
        std::printf("  context %d: status %d: %s\n", i, statuses[i],
                    errors[i].c_str());
      check(codes[i] != nullptr && statuses[i] == HIPEP_BACKEND_STATUS_READY,
            "each context compiles the split");
      if (codes[i])
        check(runAndCheck(contexts[i], codes[i], layers, 4, random),
              "M = 4 runs correctly in each context");
    }
  }
  for (hipep_backend_ctx *context : contexts)
    if (context)
      hipep_backend_close(context);

  std::printf("load what both left from the cache in a third context\n");
  ctx = hipep_backend_open(0, sharedDirectory.c_str());
  hipep_backend_code *code4 =
      ctx ? hipep_backend_find(ctx, &d4, &status) : nullptr;
  reportStatus(ctx, code4, status);
  check(code4 != nullptr && status == HIPEP_BACKEND_STATUS_READY,
        "a third context finds the code the two compiled");
  if (code4)
    check(runAndCheck(ctx, code4, layers, 4, random), "M = 4 runs correctly");
  if (ctx)
    hipep_backend_close(ctx);
  delete builder3;
  delete builder7;
  delete builder5;
  delete builder4;
  std::filesystem::remove_all(cache);
  std::printf("%s\n", failures ? "hipep_backend gpu graph: FAILED"
                               : "hipep_backend gpu graph: ok");
  return failures ? 1 : 0;
}
