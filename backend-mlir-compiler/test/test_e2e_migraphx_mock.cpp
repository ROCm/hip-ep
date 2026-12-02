/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

/**
 * @file test_e2e_migraphx_mock.cpp
 * @brief GPU-free E2E tests of whole-graph backend selection and the MIGraphX
 *        path (docs/design/migraphx-backend.md).
 *
 * The EP loads mock_migraphx_plugin.cpp instead of the real MIGraphX plugin
 * (HIPDNN_EP_MIGRAPHX_PLUGIN_DIR), so these tests cover routing, claiming,
 * Compile/Compute wiring and error handling, but not MIGraphX itself. Each
 * test asserts the EP's "hip-ep backend=" routing log line, so a session that
 * fails for an unrelated reason does not pass by accident.
 *
 * Runs in its own process: the EP loads the plugin once per process.
 * Needs MORPHIZEN_EP_ENABLE_CPU_DEVICE=1 without a GPU (set by main()).
 */

#include <gtest/gtest.h>
#include <onnxruntime_cxx_api.h>

#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

#ifndef MORPHIZEN_EP_LIB_PATH
#error "MORPHIZEN_EP_LIB_PATH must be defined by CMake"
#endif
#ifndef MORPHIZEN_CONFIG_MLIR_PATH
#error "MORPHIZEN_CONFIG_MLIR_PATH must be defined by CMake"
#endif
#ifndef TEST_MODEL_DIR
#error "TEST_MODEL_DIR must be defined by CMake"
#endif
#ifndef MOCK_MGX_PLUGIN_DIR
#error "MOCK_MGX_PLUGIN_DIR must be defined by CMake"
#endif

namespace fs = std::filesystem;

namespace {

#ifdef _WIN32
void set_env(const char *k, const char *v) { _putenv_s(k, v); }
void unset_env(const char *k) { _putenv_s(k, ""); }
#else
void set_env(const char *k, const char *v) { setenv(k, v, /*overwrite=*/1); }
void unset_env(const char *k) { unsetenv(k); }
#endif

// Sets an environment variable for the lifetime of the object.
struct ScopedEnv {
  const char *key;
  ScopedEnv(const char *k, const char *v) : key(k) { set_env(k, v); }
  ~ScopedEnv() { unset_env(key); }
};

std::mutex g_log_mutex;
std::vector<std::string> g_routing_logs;
std::vector<std::string> g_run_logs;

void ORT_API_CALL capture_log(void *, OrtLoggingLevel, const char *,
                              const char *, const char *, const char *message) {
  const std::string msg(message);
  std::lock_guard<std::mutex> lock(g_log_mutex);
  if (msg.find("hip-ep backend=") != std::string::npos)
    g_routing_logs.push_back(msg);
  else if (msg.find("hip-ep run backend=") != std::string::npos)
    g_run_logs.push_back(msg);
}

std::string model(const char *name) {
  return (fs::path(TEST_MODEL_DIR) / name).string();
}

Ort::Env *g_env = nullptr;

} // namespace

class MigraphxMockE2ETest : public ::testing::Test {
protected:
  void SetUp() override {
    std::lock_guard<std::mutex> lock(g_log_mutex);
    g_routing_logs.clear();
    g_run_logs.clear();
  }

  // First-run logs ("hip-ep run backend=...") since the test started.
  static std::vector<std::string> RunLogs() {
    std::lock_guard<std::mutex> lock(g_log_mutex);
    return g_run_logs;
  }

  // Single routing line logged by the EP for the last session.
  static std::string RoutingLog() {
    std::lock_guard<std::mutex> lock(g_log_mutex);
    return g_routing_logs.empty() ? "<no routing log>" : g_routing_logs.back();
  }

  // Session options with the EP appended and optional gpu_backend.
  static Ort::SessionOptions Options(const char *gpu_backend,
                                     bool disable_cpu_fallback = true) {
    const OrtEpDevice *device = nullptr;
    for (const auto &d : g_env->GetEpDevices()) {
      if (std::string(d.EpName()) == "MorphiZenExecutionProvider") {
        device = static_cast<const OrtEpDevice *>(d);
        break;
      }
    }
    if (device == nullptr)
      throw std::runtime_error("MorphiZen EP device not found");
    Ort::SessionOptions options;
    if (disable_cpu_fallback)
      options.AddConfigEntry("session.disable_cpu_ep_fallback", "1");
    std::vector<const char *> keys = {"config_file"};
    std::vector<const char *> values = {MORPHIZEN_CONFIG_MLIR_PATH};
    if (gpu_backend != nullptr) {
      keys.push_back("gpu_backend");
      values.push_back(gpu_backend);
    }
    Ort::ThrowOnError(Ort::GetApi().SessionOptionsAppendExecutionProvider_V2(
        options, *g_env, &device, 1, keys.data(), values.data(), keys.size()));
    return options;
  }

  static Ort::Session Open(const std::string &path,
                           const Ort::SessionOptions &options) {
#ifdef _WIN32
    return Ort::Session(*g_env, fs::path(path).wstring().c_str(), options);
#else
    return Ort::Session(*g_env, path.c_str(), options);
#endif
  }

  // Runs selu_two_io with x0 = {1,2,3,4}, x1 = {10,20,30,40}.
  static std::vector<std::vector<float>> RunTwoIo(Ort::Session &session) {
    std::vector<float> x0 = {1, 2, 3, 4}, x1 = {10, 20, 30, 40};
    const int64_t shape[] = {1, 4};
    auto mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    std::vector<Ort::Value> inputs;
    inputs.push_back(
        Ort::Value::CreateTensor<float>(mem, x0.data(), 4, shape, 2));
    inputs.push_back(
        Ort::Value::CreateTensor<float>(mem, x1.data(), 4, shape, 2));
    const char *in_names[] = {"x0", "x1"};
    const char *out_names[] = {"y0", "y1"};
    auto outputs = session.Run(Ort::RunOptions{nullptr}, in_names,
                               inputs.data(), 2, out_names, 2);
    std::vector<std::vector<float>> result;
    for (auto &o : outputs) {
      const float *p = o.GetTensorData<float>();
      result.emplace_back(p, p + 4);
    }
    return result;
  }

  // Mock plugin result: y_j = x0 + 2 * x1 + 100 * (j + 1).
  static void ExpectMockTwoIoOutputs(Ort::Session &session) {
    const auto y = RunTwoIo(session);
    ASSERT_EQ(y.size(), 2u);
    EXPECT_EQ(y[0], (std::vector<float>{121, 142, 163, 184}));
    EXPECT_EQ(y[1], (std::vector<float>{221, 242, 263, 284}));
  }
};

/// gpu_backend=migraphx claims the whole graph, binds inputs by name and
/// outputs by graph index, and returns the plugin's results.
TEST_F(MigraphxMockE2ETest, MigraphxRunsWholeGraph) {
  ScopedEnv outputs("MOCK_MGX_NUM_OUTPUTS", "2");
  auto session = Open(model("selu_two_io.onnx"), Options("migraphx"));
  EXPECT_NE(RoutingLog().find("backend=migraphx policy_version=3 "
                              "requested=migraphx rule=requested "
                              "reason=gpu_backend=migraphx"),
            std::string::npos)
      << RoutingLog();
  ExpectMockTwoIoOutputs(session);
  // The run itself names its backend once per compiled graph, not per run.
  ExpectMockTwoIoOutputs(session);
  const auto runs = RunLogs();
  ASSERT_EQ(runs.size(), 1u);
  EXPECT_NE(runs[0].find("hip-ep run backend=migraphx node="),
            std::string::npos)
      << runs[0];
  EXPECT_NE(runs[0].find("inputs=2 memory=["), std::string::npos) << runs[0];
}

/// auto (the default) runs a non-quantized graph on MIGraphX first, without
/// compiling it for HIP (policy v3), whether or not HIP could compile it.
TEST_F(MigraphxMockE2ETest, AutoPrefersMigraphx) {
  ScopedEnv outputs("MOCK_MGX_NUM_OUTPUTS", "2");
  auto session = Open(model("selu_two_io.onnx"), Options(nullptr));
  EXPECT_NE(RoutingLog().find("backend=migraphx policy_version=3 "
                              "requested=auto rule=default"),
            std::string::npos)
      << RoutingLog();
  EXPECT_EQ(RoutingLog().find("tried="), std::string::npos) << RoutingLog();
  ExpectMockTwoIoOutputs(session);
}

TEST_F(MigraphxMockE2ETest, AutoPrefersMigraphxForConvGraphs) {
  ScopedEnv outputs("MOCK_MGX_NUM_OUTPUTS", "1");
  ScopedEnv dims("MOCK_MGX_OUTPUT_DIMS", "1,64,112,112");
  auto session = Open(model("two_layer_conv.onnx"), Options("auto"));
  EXPECT_NE(RoutingLog().find("backend=migraphx policy_version=3 "
                              "requested=auto rule=default"),
            std::string::npos)
      << RoutingLog();
  EXPECT_EQ(RoutingLog().find("tried="), std::string::npos) << RoutingLog();
}

/// When MIGraphX cannot compile the graph, HIP takes it.
TEST_F(MigraphxMockE2ETest, AutoFallsBackToHipWhenMigraphxFails) {
  ScopedEnv fail("MOCK_MGX_FAIL", "compile");
  auto session = Open(model("two_layer_conv.onnx"), Options("auto"));
  EXPECT_NE(RoutingLog().find("backend=hip policy_version=3 requested=auto "
                              "rule=default"),
            std::string::npos)
      << RoutingLog();
  EXPECT_NE(
      RoutingLog().find("tried=[migraphx: unavailable: mock compile failure"),
      std::string::npos)
      << RoutingLog();
}

/// A quantized graph HIP compiles stays on HIP: MIGraphX INT8 accuracy is not
/// validated.
TEST_F(MigraphxMockE2ETest, AutoKeepsHipForQuantizedGraph) {
  ScopedEnv outputs("MOCK_MGX_NUM_OUTPUTS", "1");
  auto session = Open(model("qdq_relu.onnx"), Options("auto"));
  EXPECT_NE(RoutingLog().find("backend=hip policy_version=3 requested=auto "
                              "rule=quantized"),
            std::string::npos)
      << RoutingLog();
  EXPECT_EQ(RoutingLog().find("tried="), std::string::npos) << RoutingLog();
}

/// A quantized graph HIP cannot compile (Selu has no HIP converter) falls
/// back to MIGraphX.
TEST_F(MigraphxMockE2ETest, AutoUsesMigraphxWhenHipFails) {
  ScopedEnv outputs("MOCK_MGX_NUM_OUTPUTS", "1");
  auto session = Open(model("qdq_selu.onnx"), Options("auto"));
  EXPECT_NE(RoutingLog().find("backend=migraphx policy_version=3 "
                              "requested=auto rule=quantized"),
            std::string::npos)
      << RoutingLog();
  EXPECT_NE(RoutingLog().find("tried=[hip: HIP did not compile the graph]"),
            std::string::npos)
      << RoutingLog();
}

/// EPContext export needs HIP, so auto never routes such a session to
/// MIGraphX, even for a convolution graph.
TEST_F(MigraphxMockE2ETest, AutoWithEpContextStaysOnHip) {
  ScopedEnv outputs("MOCK_MGX_NUM_OUTPUTS", "1");
  // ORT refuses to overwrite an existing context file, before GetCapability.
  const fs::path ctx = fs::temp_directory_path() / "mgx_mock_auto_ctx.onnx";
  fs::remove(ctx);
  auto options = Options("auto");
  options.AddConfigEntry("ep.context_enable", "1");
  options.AddConfigEntry("ep.context_file_path", ctx.string().c_str());
  try {
    Open(model("two_layer_conv.onnx"), options);
  } catch (const Ort::Exception &) {
    // EPContext export itself is outside this test; routing is what matters.
  }
  EXPECT_NE(RoutingLog().find("requested=auto rule=ep-context"),
            std::string::npos)
      << RoutingLog();
  EXPECT_EQ(RoutingLog().find("backend=migraphx"), std::string::npos)
      << RoutingLog();
}

/// gpu_backend=hip never tries MIGraphX.
TEST_F(MigraphxMockE2ETest, HipNeverUsesMigraphx) {
  ScopedEnv outputs("MOCK_MGX_NUM_OUTPUTS", "2");
  EXPECT_THROW(Open(model("selu_two_io.onnx"), Options("hip")), Ort::Exception);
  EXPECT_NE(RoutingLog().find("backend=none policy_version=3 requested=hip "
                              "rule=requested"),
            std::string::npos)
      << RoutingLog();
}

/// HIPDNN_EP_GPU_BACKEND picks the backend when no provider option is given,
/// so harnesses that cannot pass provider options can still select MIGraphX.
TEST_F(MigraphxMockE2ETest, EnvVarSelectsBackend) {
  ScopedEnv backend("HIPDNN_EP_GPU_BACKEND", "migraphx");
  ScopedEnv outputs("MOCK_MGX_NUM_OUTPUTS", "1");
  ScopedEnv dims("MOCK_MGX_OUTPUT_DIMS", "1,64,112,112");
  auto session = Open(model("two_layer_conv.onnx"), Options(nullptr));
  EXPECT_NE(RoutingLog().find("backend=migraphx policy_version=3 "
                              "requested=migraphx"),
            std::string::npos)
      << RoutingLog();
}

/// An explicit provider option overrides HIPDNN_EP_GPU_BACKEND.
TEST_F(MigraphxMockE2ETest, ProviderOptionOverridesEnvVar) {
  ScopedEnv backend("HIPDNN_EP_GPU_BACKEND", "migraphx");
  auto session = Open(model("two_layer_conv.onnx"), Options("hip"));
  EXPECT_NE(RoutingLog().find("backend=hip policy_version=3 requested=hip"),
            std::string::npos)
      << RoutingLog();
}

/// A misspelt HIPDNN_EP_GPU_BACKEND fails loudly and names the variable.
TEST_F(MigraphxMockE2ETest, InvalidEnvVarFailsSession) {
  ScopedEnv backend("HIPDNN_EP_GPU_BACKEND", "MIGraphX");
  try {
    Open(model("two_layer_conv.onnx"), Options(nullptr));
    FAIL() << "session creation succeeded with HIPDNN_EP_GPU_BACKEND=MIGraphX";
  } catch (const Ort::Exception &e) {
    EXPECT_NE(std::string(e.what()).find("HIPDNN_EP_GPU_BACKEND"),
              std::string::npos)
        << e.what();
  }
}

/// Each eligibility rule rejects the graph through the real ORT graph.
TEST_F(MigraphxMockE2ETest, IneligibleGraphsAreNotClaimed) {
  struct Case {
    const char *model;
    const char *reason;
  } cases[] = {
      {"selu_dynamic.onnx",
       "a graph input has a dynamic or symbolic dimension"},
      {"selu_past.onnx", "graph input 'past_key' looks like a KV cache"},
      {"lstm.onnx", "graph contains stateful op LSTM"},
  };
  for (const auto &c : cases) {
    SetUp();
    EXPECT_THROW(Open(model(c.model), Options("migraphx")), Ort::Exception)
        << c.model;
    EXPECT_NE(RoutingLog().find(std::string("backend=none policy_version=3 "
                                            "requested=migraphx rule=requested "
                                            "reason=gpu_backend=migraphx "
                                            "tried=[migraphx: ineligible: ") +
                                c.reason),
              std::string::npos)
        << c.model << ": " << RoutingLog();
  }
}

/// A session created from bytes has no model path for MIGraphX to parse.
TEST_F(MigraphxMockE2ETest, InMemoryModelIsNotClaimed) {
  std::ifstream f(model("selu_two_io.onnx"), std::ios::binary);
  const std::vector<char> bytes((std::istreambuf_iterator<char>(f)),
                                std::istreambuf_iterator<char>());
  ASSERT_FALSE(bytes.empty());
  EXPECT_THROW(
      Ort::Session(*g_env, bytes.data(), bytes.size(), Options("migraphx")),
      Ort::Exception);
  EXPECT_NE(RoutingLog().find("needs the model file path"), std::string::npos)
      << RoutingLog();
}

/// With CPU fallback allowed, an ineligible graph under auto still runs on the
/// CPU EP exactly as before this feature.
TEST_F(MigraphxMockE2ETest, AutoIneligibleFallsBackToCpu) {
  auto session = Open(model("selu_dynamic.onnx"),
                      Options("auto", /*disable_cpu_fallback=*/false));
  EXPECT_NE(RoutingLog().find("backend=none policy_version=3 requested=auto "
                              "rule=migraphx-ineligible reason=MIGraphX "
                              "ineligible"),
            std::string::npos)
      << RoutingLog();
  std::vector<float> x = {-1, 0, 1, 2, -2, 3, -3, 4};
  const int64_t shape[] = {2, 4};
  auto mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
  auto input = Ort::Value::CreateTensor<float>(mem, x.data(), 8, shape, 2);
  const char *in_names[] = {"x"};
  const char *out_names[] = {"y"};
  auto out =
      session.Run(Ort::RunOptions{nullptr}, in_names, &input, 1, out_names, 1);
  const float *y = out[0].GetTensorData<float>();
  // Selu with the ONNX default alpha and gamma.
  const float alpha = 1.67326319f, gamma = 1.05070102f;
  for (size_t i = 0; i < x.size(); ++i)
    EXPECT_NEAR(y[i], gamma * (x[i] > 0 ? x[i] : alpha * std::expm1(x[i])),
                1e-5f)
        << i;
}

/// A MIGraphX compile failure is reported and nothing is claimed.
TEST_F(MigraphxMockE2ETest, CompileFailureIsNotClaimed) {
  ScopedEnv fail("MOCK_MGX_FAIL", "compile");
  EXPECT_THROW(Open(model("selu_two_io.onnx"), Options("migraphx")),
               Ort::Exception);
  EXPECT_NE(RoutingLog().find("tried=[migraphx: unavailable: mock compile "
                              "failure"),
            std::string::npos)
      << RoutingLog();
}

/// A program whose output count differs from the graph's is not used.
TEST_F(MigraphxMockE2ETest, OutputCountMismatchIsNotClaimed) {
  ScopedEnv outputs("MOCK_MGX_NUM_OUTPUTS", "1");
  EXPECT_THROW(Open(model("selu_two_io.onnx"), Options("migraphx")),
               Ort::Exception);
  EXPECT_NE(RoutingLog().find("program has 1 outputs, graph has 2"),
            std::string::npos)
      << RoutingLog();
}

/// A program whose output shape differs from the graph's is not used: ORT
/// allocates outputs with the graph's shapes.
TEST_F(MigraphxMockE2ETest, OutputShapeMismatchIsNotClaimed) {
  ScopedEnv outputs("MOCK_MGX_NUM_OUTPUTS", "2");
  ScopedEnv dims("MOCK_MGX_OUTPUT_DIMS", "1,2");
  EXPECT_THROW(Open(model("selu_two_io.onnx"), Options("migraphx")),
               Ort::Exception);
  EXPECT_NE(RoutingLog().find("program output 'y0' shape differs"),
            std::string::npos)
      << RoutingLog();
}

/// A failure inside Compute reaches Session::Run as an error, and the
/// session keeps working afterwards.
TEST_F(MigraphxMockE2ETest, RunFailureIsReturnedAsError) {
  ScopedEnv outputs("MOCK_MGX_NUM_OUTPUTS", "2");
  auto session = Open(model("selu_two_io.onnx"), Options("migraphx"));
  {
    ScopedEnv fail("MOCK_MGX_FAIL", "run");
    try {
      RunTwoIo(session);
      FAIL() << "Run succeeded with MOCK_MGX_FAIL=run";
    } catch (const Ort::Exception &e) {
      EXPECT_NE(std::string(e.what()).find("mock run failure"),
                std::string::npos)
          << e.what();
    }
  }
  ExpectMockTwoIoOutputs(session);
}

/// EPContext export is not implemented for the MIGraphX path.
TEST_F(MigraphxMockE2ETest, EpContextIsRejected) {
  ScopedEnv outputs("MOCK_MGX_NUM_OUTPUTS", "2");
  auto options = Options("migraphx");
  options.AddConfigEntry("ep.context_enable", "1");
  options.AddConfigEntry(
      "ep.context_file_path",
      (fs::temp_directory_path() / "mgx_mock_ctx.onnx").string().c_str());
  try {
    Open(model("selu_two_io.onnx"), options);
    FAIL() << "session creation succeeded with ep.context_enable=1";
  } catch (const Ort::Exception &e) {
    EXPECT_NE(std::string(e.what()).find("ep.context_enable=1 is not "
                                         "supported"),
              std::string::npos)
        << e.what();
  }
}

int main(int argc, char **argv) {
  ::testing::InitGoogleTest(&argc, argv);
  // Must be set before the EP library loads the plugin.
  set_env("HIPDNN_EP_MIGRAPHX_PLUGIN_DIR", MOCK_MGX_PLUGIN_DIR);
  if (std::getenv("MORPHIZEN_EP_ENABLE_CPU_DEVICE") == nullptr)
    set_env("MORPHIZEN_EP_ENABLE_CPU_DEVICE", "1");

  Ort::Env env(ORT_LOGGING_LEVEL_INFO, "MigraphxMockE2ETest", capture_log,
               nullptr);
  g_env = &env;
#ifdef _WIN32
  Ort::ThrowOnError(Ort::GetApi().RegisterExecutionProviderLibrary(
      env, "MorphiZenExecutionProvider",
      fs::path(MORPHIZEN_EP_LIB_PATH).wstring().c_str()));
#else
  Ort::ThrowOnError(Ort::GetApi().RegisterExecutionProviderLibrary(
      env, "MorphiZenExecutionProvider", MORPHIZEN_EP_LIB_PATH));
#endif
  return RUN_ALL_TESTS();
}
