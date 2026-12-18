/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// The no-row gate of hip-rocmlir-channels-last, GPU-free: the default
// HIPDNN_EP_ROCMLIR_CHANNELS_LAST setting, the gate's decision per model on a
// two-conv graph and per edge on a three-conv chain (every layout is compared
// with the fusion run with the pass on the same edges, so the gate cannot
// change numerics against the layout it picks), the early stop that keeps a
// fallback per model cheap at session creation, and the row lookup against an
// external table and the shipped one.

#include "hip/Compiler/RocMlir/RocMlirAutotune.h"
#include "hip/Compiler/RocMlir/RocMlirKernelCompiler.h"
#include "hip/Compiler/RocMlirChannelsLastGate.h"
#include "hip/Dialect/Hip/Transforms/Pipelines.h"
#include "hip/InitAllPasses.h"

#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Pass/PassManager.h"

#include "llvm/ADT/SmallString.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/raw_ostream.h"

#include <functional>
#include <optional>
#include <string>
#include <vector>

namespace {

int g_failures = 0;

void check(bool cond, const std::string &what) {
  if (cond) {
    llvm::outs() << "[ OK ] " << what << "\n";
    return;
  }
  llvm::errs() << "[FAIL] " << what << "\n";
  ++g_failures;
}

// conv -> conv: hip-rocmlir-channels-last at min-spatial 16 stores the
// 1x16x4x8 tensor between them NHWC and changes both kernels.
constexpr llvm::StringLiteral kGraph = R"mlir(
func.func @main_graph(%ctx: !hip.context, %in: tensor<1x8x4x8xf16>,
                      %w0: tensor<16x8x3x3xf16>, %b0: tensor<16xf16>,
                      %w1: tensor<16x16x3x3xf16>, %b1: tensor<16xf16>)
    -> tensor<1x16x4x8xf16> {
  %e0 = tensor.empty() : tensor<1x16x4x8xf16>
  %c0 = hip.conv(%ctx) ins(%in, %w0, %b0 : tensor<1x8x4x8xf16>,
                                          tensor<16x8x3x3xf16>, tensor<16xf16>)
      outs(%e0 : tensor<1x16x4x8xf16>)
      {dilations = [1, 1], group = 1 : i64, kernel_shape = [3, 3],
       pads = [1, 1, 1, 1], strides = [1, 1]} : tensor<1x16x4x8xf16>
  %e1 = tensor.empty() : tensor<1x16x4x8xf16>
  %c1 = hip.conv(%ctx) ins(%c0, %w1, %b1 : tensor<1x16x4x8xf16>,
                                          tensor<16x16x3x3xf16>, tensor<16xf16>)
      outs(%e1 : tensor<1x16x4x8xf16>)
      {dilations = [1, 1], group = 1 : i64, kernel_shape = [3, 3],
       pads = [1, 1, 1, 1], strides = [1, 1]} : tensor<1x16x4x8xf16>
  return %c1 : tensor<1x16x4x8xf16>
}
)mlir";

constexpr int64_t kMinSpatial = 16;

// conv0 -> conv1 (stride 2) -> conv2. At min-spatial 8 the pass stores both
// tensors between them NHWC (E0 1x16x4x8, E1 1x16x2x4), at 32 only E0. Only
// conv2 reads a 2x4 input.
constexpr llvm::StringLiteral kChain = R"mlir(
func.func @main_graph(%ctx: !hip.context, %in: tensor<1x8x4x8xf16>,
                      %w0: tensor<16x8x3x3xf16>, %b0: tensor<16xf16>,
                      %w1: tensor<16x16x3x3xf16>, %b1: tensor<16xf16>,
                      %w2: tensor<16x16x3x3xf16>, %b2: tensor<16xf16>)
    -> tensor<1x16x2x4xf16> {
  %e0 = tensor.empty() : tensor<1x16x4x8xf16>
  %c0 = hip.conv(%ctx) ins(%in, %w0, %b0 : tensor<1x8x4x8xf16>,
                                          tensor<16x8x3x3xf16>, tensor<16xf16>)
      outs(%e0 : tensor<1x16x4x8xf16>)
      {dilations = [1, 1], group = 1 : i64, kernel_shape = [3, 3],
       pads = [1, 1, 1, 1], strides = [1, 1]} : tensor<1x16x4x8xf16>
  %e1 = tensor.empty() : tensor<1x16x2x4xf16>
  %c1 = hip.conv(%ctx) ins(%c0, %w1, %b1 : tensor<1x16x4x8xf16>,
                                          tensor<16x16x3x3xf16>, tensor<16xf16>)
      outs(%e1 : tensor<1x16x2x4xf16>)
      {dilations = [1, 1], group = 1 : i64, kernel_shape = [3, 3],
       pads = [1, 1, 1, 1], strides = [2, 2]} : tensor<1x16x2x4xf16>
  %e2 = tensor.empty() : tensor<1x16x2x4xf16>
  %c2 = hip.conv(%ctx) ins(%c1, %w2, %b2 : tensor<1x16x2x4xf16>,
                                          tensor<16x16x3x3xf16>, tensor<16xf16>)
      outs(%e2 : tensor<1x16x2x4xf16>)
      {dilations = [1, 1], group = 1 : i64, kernel_shape = [3, 3],
       pads = [1, 1, 1, 1], strides = [1, 1]} : tensor<1x16x2x4xf16>
  return %c2 : tensor<1x16x2x4xf16>
}
)mlir";

std::string print(mlir::ModuleOp module) {
  std::string text;
  llvm::raw_string_ostream os(text);
  module.print(os);
  return text;
}

// The fusion as addRocMlirFusionPasses builds it.
std::string fuse(mlir::MLIRContext &context, int64_t channelsLast,
                 llvm::StringRef graph = kGraph) {
  mlir::OwningOpRef<mlir::ModuleOp> module =
      mlir::parseSourceString<mlir::ModuleOp>(graph, &context);
  if (!module)
    return "<parse failed>";
  mlir::PassManager pm(&context);
  mlir::hip::RocMlirChannelsLastPassOptions layout;
  layout.minSpatial = channelsLast;
  layout.accelTypes.push_back("f16");
  mlir::hip::addRocMlirFusionPasses(
      pm, mlir::hip::FuseRocMlirAnchorPassOptions(), "", /*winograd=*/false,
      mlir::hip::FuseRocMlirAttentionPassOptions(), layout);
  if (mlir::failed(pm.run(*module)))
    return "<fusion failed>";
  return print(*module);
}

struct Gated {
  bool ok = false;
  std::string ir;
  mlir::hip::RocMlirChannelsLastGateResult result;
  std::vector<std::string> keys;
};

Gated gate(mlir::MLIRContext &context,
           const std::function<bool(size_t, llvm::StringRef)> &hasRow,
           bool checkAll, int64_t minSpatial = kMinSpatial,
           bool perEdge = false, llvm::StringRef graph = kGraph) {
  Gated gated;
  mlir::OwningOpRef<mlir::ModuleOp> module =
      mlir::parseSourceString<mlir::ModuleOp>(graph, &context);
  if (!module)
    return gated;
  auto lookup = [&](llvm::StringRef key) {
    gated.keys.push_back(key.str());
    return hasRow(gated.keys.size() - 1, key);
  };
  mlir::hip::RocMlirChannelsLastOptions layout;
  layout.accelTypes.push_back("f16");
  gated.ok = mlir::succeeded(mlir::hip::runRocMlirFusionWithChannelsLastGate(
      *module, mlir::hip::FuseRocMlirAnchorPassOptions(), /*reportPath=*/"",
      /*winograd=*/false, mlir::hip::FuseRocMlirAttentionPassOptions(),
      minSpatial, "gfx1151", /*numCU=*/20, lookup, checkAll, perEdge,
      gated.result, layout));
  gated.ir = print(*module);
  return gated;
}

void checkSetting(llvm::StringRef value, int64_t minSpatial, bool gated,
                  bool perEdge = false) {
  mlir::hip::RocMlirChannelsLastSetting setting =
      mlir::hip::parseRocMlirChannelsLastSetting(value);
  check(setting.minSpatial == minSpatial && setting.gated == gated &&
            setting.perEdge == perEdge,
        "CHANNELS_LAST='" + value.str() + "' -> min-spatial " +
            std::to_string(setting.minSpatial) +
            (setting.gated
                 ? (setting.perEdge ? ", gated per edge" : ", gated per model")
                 : ", not gated"));
}

void checkKyxc(llvm::StringRef kyxc, llvm::StringRef channelsLast, bool want) {
  const bool got = mlir::hip::parseRocMlirKyxcFilters(
      kyxc, mlir::hip::parseRocMlirChannelsLastSetting(channelsLast));
  check(got == want, "KYXC='" + kyxc.str() + "' with CHANNELS_LAST='" +
                         channelsLast.str() + "' -> " +
                         (got ? "KYXC" : "OIHW"));
}

#if HIP_TEST_AUTOTUNE_AVAILABLE
std::string tableJson(llvm::StringRef arch,
                      const std::vector<std::string> &problems) {
  llvm::json::Array configs;
  configs.push_back(llvm::json::Object{
      {"perf_config", "gemm:mPerBlock=32,nPerBlock=32,kPerBlock=4"}});
  llvm::json::Array points;
  for (const std::string &problem : problems)
    points.push_back(llvm::json::Object{
        {"problem", problem}, {"config", 0}, {"m", 0}, {"n", 0}, {"k", 0}});
  std::string text;
  llvm::raw_string_ostream os(text);
  os << llvm::json::Value(
      llvm::json::Object{{"schema_version", 1},
                         {"gpu_arch", arch},
                         {"rocm_version", 0},
                         {"kernel_abi", "rocmlir-conv-v1"},
                         {"model_key", ""},
                         {"weight_m", 1.0},
                         {"weight_n", 1.0},
                         {"weight_k", 1.0},
                         {"configs", std::move(configs)},
                         {"points", std::move(points)},
                         {"fallbacks", llvm::json::Array()}});
  return text;
}

std::string writeTemp(const std::string &text) {
  llvm::SmallString<256> path;
  int fd = -1;
  if (llvm::sys::fs::createTemporaryFile("clgate", "json", fd, path))
    return {};
  llvm::raw_fd_ostream os(fd, /*shouldClose=*/true);
  os << text;
  return path.str().str();
}
#endif

} // namespace

int main() {
  // The gated default takes every size (deep low-res levels included); the
  // rows decide. "auto:1" keeps the forced default's 16384.
  // Off unless set: the module is the one built without the pass.
  checkSetting("", 0, false);
  checkSetting("0", 0, false);
  checkSetting("off", 0, false);
  checkSetting("1", 2, false);
  checkSetting("on", 2, false);
  checkSetting("auto", 2, true, true);
  checkSetting(" auto ", 2, true, true);
  checkSetting("auto:65536", 65536, true, true);
  checkSetting("auto:0", 0, false);
  checkSetting("auto-model", 2, true, false);
  checkSetting("auto-model:65536", 65536, true, false);
  checkSetting("auto-model:0", 0, false);
  checkSetting("auto-modelx", 0, false);
  checkSetting("force", 2, false);
  checkSetting("force:256", 256, false);
  checkSetting("65536", 65536, false);
  checkSetting("junk", 0, false);
  // KYXC follows the gate unless set: the table decides per key. Never
  // without channels-last.
  checkKyxc("", "", false);
  checkKyxc("1", "", false);
  checkKyxc("", "auto", true);
  checkKyxc("", "auto-model", true);
  checkKyxc("", "auto:0", false);
  checkKyxc("", "256", true);
  checkKyxc("", "1", true);
  checkKyxc("1", "256", true);
  checkKyxc(" 1 ", "auto", true);
  checkKyxc("0", "auto", false);
  checkKyxc("OFF", "auto", false);
  checkKyxc("no", "256", false);

  mlir::MLIRContext context;
  mlir::DialectRegistry registry;
  hip::compiler::registerAllDialects(registry);
  context.appendDialectRegistry(registry);
  mlir::hip::registerRocMlirDialects(context);

  const std::string nchw = fuse(context, 0);
  const std::string nhwc = fuse(context, kMinSpatial);
  check(nchw != nhwc && nhwc.find("perm = [0, 2, 3, 1]") != std::string::npos,
        "the pass changes the graph without the gate");

  // Every key has a row: channels-last, exactly as the ungated pass builds it.
  Gated rows = gate(
      context, [](size_t, llvm::StringRef) { return true; }, false);
  check(rows.ok, "gate runs (all rows)");
  check(rows.result.channelsLast, "all rows: keeps channels-last");
  check(rows.result.changedKernels == 2,
        "all rows: producer and reader changed");
  check(rows.result.keysChecked == 2 && rows.result.keysWithoutRows.empty(),
        "all rows: both keys looked up, none missing");
  check(rows.ir == nhwc, "all rows: module == fusion with the pass");
  bool prefixed = rows.keys.size() == 2;
  bool storeOrder = false;
  for (const std::string &key : rows.keys) {
    prefixed &= llvm::StringRef(key).starts_with("gfx1151\t20\t");
    // rocMLIR folds the fused transpose into the conv's output layout
    // (-O N01GC); a store it does not fold keys with -outputOrder.
    storeOrder |= key.find(" -outputOrder=") != std::string::npos ||
                  key.find(" -O N01GC ") != std::string::npos;
  }
  check(prefixed, "keys carry the target arch and WGP count");
  check(storeOrder, "the NHWC-storing producer's key names its store order");

  // The second key has no row: the whole model falls back to NCHW, exactly as
  // the fusion without the pass builds it.
  Gated second = gate(
      context, [](size_t index, llvm::StringRef) { return index != 1; }, false);
  check(second.ok && !second.result.channelsLast,
        "one missing row: falls back to NCHW");
  check(second.result.keysWithoutRows.size() == 1 &&
            second.result.keysWithoutRows.front() == second.keys.back(),
        "one missing row: the missing key is reported");
  check(second.ir == nchw,
        "one missing row: module == fusion without the pass");

  // The first key has no row: the lookup stops there (one rock lowering at
  // session creation, not one per changed kernel) unless every key is asked.
  Gated first = gate(
      context, [](size_t index, llvm::StringRef) { return index != 0; }, false);
  check(first.ok && !first.result.channelsLast && first.ir == nchw,
        "first key missing: NCHW, module == fusion without the pass");
  check(first.result.keysChecked == 1 && first.keys.size() == 1,
        "first key missing: stops after one lookup");
  Gated all = gate(
      context, [](size_t index, llvm::StringRef) { return index != 0; }, true);
  check(all.result.keysChecked == 2 && all.result.keysWithoutRows.size() == 1 &&
            all.ir == nchw,
        "check-all: every key looked up, same NCHW module");

  // Nothing qualifies: nothing to look up, the module is the plain fusion.
  Gated none = gate(
      context, [](size_t, llvm::StringRef) { return false; }, false,
      /*minSpatial=*/int64_t(1) << 40);
  check(none.ok && none.result.changedKernels == 0 &&
            none.result.keysChecked == 0 && none.ir == nchw,
        "no change: no lookup, module == fusion without the pass");

  // Per edge on conv0 -> conv1 -> conv2 at min-spatial 8.
  const std::string chainBoth = fuse(context, 8, kChain);
  const std::string chainE0 = fuse(context, 32, kChain);
  const std::string chainNchw = fuse(context, 0, kChain);
  check(chainE0 != chainBoth && chainE0 != chainNchw && chainBoth != chainNchw,
        "chain: min-spatial 8 rewrites E0 and E1, 32 only E0");
  auto isConv2 = [](llvm::StringRef key) {
    return key.contains(" -H 2 -W 4 ");
  };
  Gated edgeRows = gate(
      context, [](size_t, llvm::StringRef) { return true; }, false, 8,
      /*perEdge=*/true, kChain);
  check(edgeRows.ok && edgeRows.result.edges == 2 &&
            edgeRows.result.edgesKept == 2 && edgeRows.result.rounds == 1 &&
            edgeRows.result.keysChecked == 3 && edgeRows.ir == chainBoth,
        "per edge, all rows: both edges, module == fusion with the pass");
  Gated mixed = gate(
      context, [&](size_t, llvm::StringRef key) { return !isConv2(key); },
      false, 8, /*perEdge=*/true, kChain);
  check(mixed.ok && mixed.result.channelsLast && mixed.result.edgesKept == 1 &&
            mixed.result.rounds == 2 && mixed.result.keysChecked == 4 &&
            mixed.result.keysWithoutRows.size() == 1 &&
            isConv2(mixed.result.keysWithoutRows.front()),
        "per edge, conv2 missing: E1 dropped, conv1 looked up again, E0 kept");
  check(mixed.ir == chainE0,
        "per edge, conv2 missing: module == fusion that rewrites only E0");
  check(mixed.result.keptEdges.size() == 1 &&
            mixed.result.lookups.size() == 4 &&
            mixed.result.lookups.back().hasRow,
        "per edge, conv2 missing: conv1's NCHW-store key has its row");
  Gated model = gate(
      context, [&](size_t, llvm::StringRef key) { return !isConv2(key); }, true,
      8, /*perEdge=*/false, kChain);
  check(model.ok && !model.result.channelsLast && model.ir == chainNchw,
        "per model, conv2 missing: module == fusion without the pass");
  Gated cascade = gate(
      context,
      [&](size_t index, llvm::StringRef key) {
        return index != 3 && !isConv2(key);
      },
      false, 8, /*perEdge=*/true, kChain);
  check(cascade.ok && !cascade.result.channelsLast &&
            cascade.result.rounds == 2 && cascade.result.keysChecked == 4 &&
            cascade.ir == chainNchw,
        "per edge, conv1's NCHW-store key missing too: NCHW after two rounds");

  // The default setting reaches the deepest, smallest level: E1 is 2x4 (8 px),
  // With rows both edges go NHWC; with
  // none the module is the plain fusion.
  const int64_t defaultMinSpatial =
      mlir::hip::parseRocMlirChannelsLastSetting("auto").minSpatial;
  Gated lowRes = gate(
      context, [](size_t, llvm::StringRef) { return true; }, false,
      defaultMinSpatial, /*perEdge=*/true, kChain);
  check(lowRes.ok && lowRes.result.edges == 2 && lowRes.result.edgesKept == 2 &&
            lowRes.ir == chainBoth,
        "default setting, all rows: the 2x4 edge goes NHWC too");
  Gated lowResNoRows = gate(
      context, [](size_t, llvm::StringRef) { return false; }, false,
      defaultMinSpatial, /*perEdge=*/true, kChain);
  check(lowResNoRows.ok && !lowResNoRows.result.channelsLast &&
            lowResNoRows.ir == chainNchw,
        "default setting, no rows: module == fusion without the pass");
#if HIP_TEST_AUTOTUNE_AVAILABLE
  // The lookup the provider uses, on an external table holding the reader's
  // key and only the plain (row-major store) problem of the producer.
  std::string producer;
  std::string reader;
  for (const std::string &key : rows.keys)
    (key.find(" -O N01GC ") != std::string::npos ? producer : reader) = key;
  std::string plainProducer = producer;
  if (size_t at = plainProducer.find(" -O N01GC "); at != std::string::npos)
    plainProducer.replace(at, 10, " -O NGC01 ");
  const std::string table =
      writeTemp(tableJson("gfx1151", {reader, plainProducer}));
  check(!table.empty(), "external table written");
  std::function<bool(llvm::StringRef)> external =
      mlir::hip::rocMlirProblemCacheRowLookup("gfx1151", table);
  check(!reader.empty() && external(reader), "external table: exact row hits");
  check(!producer.empty() && !external(producer),
        "external table: an NHWC store needs its own order's row");
  check(external(plainProducer), "external table: the plain key hits");
  check(!mlir::hip::rocMlirProblemCacheRowLookup("gfx1150", table)(reader),
        "external table for another arch has no rows");
  check(!mlir::hip::rocMlirProblemCacheRowLookup("gfx1151",
                                                 table + ".missing")(reader),
        "a missing external table has no rows");
  llvm::sys::fs::remove(table);

  // The shipped table answers for its own rows.
  auto shipped =
      llvm::MemoryBuffer::getFile(HIP_PROBLEM_CACHE_LUT_DIR "/gfx1151.json");
  std::string shippedKey;
  llvm::Expected<llvm::json::Value> doc =
      shipped ? llvm::json::parse((*shipped)->getBuffer())
              : llvm::Expected<llvm::json::Value>(nullptr);
  const llvm::json::Object *root = doc ? doc->getAsObject() : nullptr;
  const llvm::json::Array *configs = root ? root->getArray("configs") : nullptr;
  const llvm::json::Array *points = root ? root->getArray("points") : nullptr;
  if (!doc)
    llvm::consumeError(doc.takeError());
  for (size_t i = 0; configs && points && i < points->size(); ++i) {
    const llvm::json::Object *point = (*points)[i].getAsObject();
    std::optional<llvm::StringRef> problem =
        point ? point->getString("problem") : std::nullopt;
    std::optional<int64_t> config =
        point ? point->getInteger("config") : std::nullopt;
    if (!problem || !config || *config < 0 ||
        static_cast<size_t>(*config) >= configs->size() ||
        !problem->contains("\tconv") || problem->contains("-outputOrder"))
      continue;
    const llvm::json::Object *perf = (*configs)[*config].getAsObject();
    std::optional<llvm::StringRef> solution =
        perf ? perf->getString("perf_config") : std::nullopt;
    if (solution && solution->starts_with("gemm:")) {
      shippedKey = problem->str();
      break;
    }
  }
  check(!shippedKey.empty(), "a conv row read from the shipped gfx1151.json");
  std::function<bool(llvm::StringRef)> builtIn =
      mlir::hip::rocMlirProblemCacheRowLookup("gfx1151", "");
  check(builtIn(shippedKey), "shipped table: its row hits");
  check(!builtIn(shippedKey + " -outputOrder=1,3,2"),
        "shipped table: the same problem stored in another order misses");
  check(!mlir::hip::rocMlirProblemCacheRowLookup("gfx1150", "")(shippedKey),
        "shipped gfx1151 table has no rows for gfx1150");
#endif

  if (g_failures) {
    llvm::errs() << g_failures << " check(s) failed\n";
    return 1;
  }
  return 0;
}
