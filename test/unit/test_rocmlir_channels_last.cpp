/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// hip-rocmlir-channels-last, GPU-free.
//
// The cube: an edge whose NHWC and NCHW types are the same (C == H == W, here
// 1x8x8x8). The producer stores the edge NHWC, so every reader must transpose
// its argument back to NCHW; a reader recognised as "already rewritten" by its
// argument type would read NHWC data as NCHW.
//
// KYXC filters: the OIHW <-> OHWI constant permutations (inline and
// memory-address carriers), the rewrite of a reader's constant filter to OHWI
// with a view back, and the gate's fallback to the OIHW filter of a reader
// whose KYXC key has no row.

#include "hip/Compiler/RocMlir/RocMlirKernelCompiler.h"
#include "hip/Dialect/Hip/IR/HipConstantData.h"
#include "hip/Dialect/Hip/IR/HipDialect.h"
#include "hip/InitAllPasses.h"
#include "hip/RocMlir/Transforms/Pipelines.h"
#include "hip/RocMlir/Transforms/RocMlirChannelsLast.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Pass/PassManager.h"

#include "llvm/Support/raw_ostream.h"

#include <cstdint>
#include <cstring>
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

// conv0 writes the 1x8x8x8 cube; conv1 and conv2 (different filters, so three
// distinct kernels) both read it.
constexpr llvm::StringLiteral kCube = R"mlir(
func.func @main_graph(%ctx: !hip.context, %in: tensor<1x4x8x8xf16>,
                      %w0: tensor<8x4x3x3xf16>, %b0: tensor<8xf16>,
                      %w1: tensor<16x8x3x3xf16>, %b1: tensor<16xf16>,
                      %w2: tensor<24x8x3x3xf16>, %b2: tensor<24xf16>)
    -> (tensor<1x16x8x8xf16>, tensor<1x24x8x8xf16>) {
  %e0 = tensor.empty() : tensor<1x8x8x8xf16>
  %c0 = hip.conv(%ctx) ins(%in, %w0, %b0 : tensor<1x4x8x8xf16>,
                                          tensor<8x4x3x3xf16>, tensor<8xf16>)
      outs(%e0 : tensor<1x8x8x8xf16>)
      {dilations = [1, 1], group = 1 : i64, kernel_shape = [3, 3],
       pads = [1, 1, 1, 1], strides = [1, 1]} : tensor<1x8x8x8xf16>
  %e1 = tensor.empty() : tensor<1x16x8x8xf16>
  %c1 = hip.conv(%ctx) ins(%c0, %w1, %b1 : tensor<1x8x8x8xf16>,
                                          tensor<16x8x3x3xf16>, tensor<16xf16>)
      outs(%e1 : tensor<1x16x8x8xf16>)
      {dilations = [1, 1], group = 1 : i64, kernel_shape = [3, 3],
       pads = [1, 1, 1, 1], strides = [1, 1]} : tensor<1x16x8x8xf16>
  %e2 = tensor.empty() : tensor<1x24x8x8xf16>
  %c2 = hip.conv(%ctx) ins(%c0, %w2, %b2 : tensor<1x8x8x8xf16>,
                                          tensor<24x8x3x3xf16>, tensor<24xf16>)
      outs(%e2 : tensor<1x24x8x8xf16>)
      {dilations = [1, 1], group = 1 : i64, kernel_shape = [3, 3],
       pads = [1, 1, 1, 1], strides = [1, 1]} : tensor<1x24x8x8xf16>
  return %c1, %c2 : tensor<1x16x8x8xf16>, tensor<1x24x8x8xf16>
}
)mlir";

// conv0 (constant w0, NCHW input) -> conv1 (constant w1): at min-spatial 16
// the 1x16x4x8 edge is stored NHWC, so conv1 reads an NHWC input.
constexpr llvm::StringLiteral kConstChain = R"mlir(
func.func @main_graph(%ctx: !hip.context, %in: tensor<1x8x4x8xf16>)
    -> tensor<1x16x4x8xf16> {
  %w0 = hip.constant {source_name = "w0", value = dense<0.25> : tensor<16x8x3x3xf16>}
      : tensor<16x8x3x3xf16>
  %b0 = hip.constant {value = dense<0.125> : tensor<16xf16>} : tensor<16xf16>
  %w1 = hip.constant {source_name = "w1", value = dense<0.5> : tensor<16x16x3x3xf16>}
      : tensor<16x16x3x3xf16>
  %b1 = hip.constant {value = dense<0.0625> : tensor<16xf16>} : tensor<16xf16>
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
constexpr int64_t kChainMinSpatial = 16;

// A conv behind a Transpose of the model: its input is channels-last without
// an edge of the pass.
constexpr llvm::StringLiteral kModelTranspose = R"mlir(
func.func @main_graph(%ctx: !hip.context, %in: tensor<1x4x8x16xf16>)
    -> tensor<1x8x4x8xf16> {
  %w = hip.constant {source_name = "w", value = dense<0.5> : tensor<8x16x3x3xf16>}
      : tensor<8x16x3x3xf16>
  %e0 = tensor.empty() : tensor<1x16x4x8xf16>
  %x = hip.transpose(%ctx) ins(%in : tensor<1x4x8x16xf16>)
      outs(%e0 : tensor<1x16x4x8xf16>) {perm = [0, 3, 1, 2]} : tensor<1x16x4x8xf16>
  %e1 = tensor.empty() : tensor<1x8x4x8xf16>
  %c = hip.conv(%ctx) ins(%x, %w : tensor<1x16x4x8xf16>, tensor<8x16x3x3xf16>)
      outs(%e1 : tensor<1x8x4x8xf16>)
      {dilations = [1, 1], group = 1 : i64, kernel_shape = [3, 3],
       pads = [1, 1, 1, 1], strides = [1, 1]} : tensor<1x8x4x8xf16>
  return %c : tensor<1x8x4x8xf16>
}
)mlir";

bool hasPerm(mlir::hip::TransposeOp transpose, std::vector<int64_t> perm) {
  std::vector<int64_t> got;
  for (mlir::Attribute a : transpose.getPerm())
    got.push_back(mlir::cast<mlir::IntegerAttr>(a).getInt());
  return got == perm;
}

std::string print(mlir::ModuleOp module) {
  std::string text;
  llvm::raw_string_ostream os(text);
  module.print(os);
  return text;
}

// f16 bit patterns 0, 1, 2, ... (all finite) laid out as `type`.
std::vector<uint16_t> iotaBits(mlir::RankedTensorType type) {
  std::vector<uint16_t> bits(type.getNumElements());
  for (size_t i = 0; i < bits.size(); ++i)
    bits[i] = static_cast<uint16_t>(i);
  return bits;
}

mlir::DenseElementsAttr rawAttr(mlir::RankedTensorType type,
                                const std::vector<uint16_t> &bits) {
  return mlir::DenseElementsAttr::getFromRawBuffer(
      type, llvm::ArrayRef<char>(reinterpret_cast<const char *>(bits.data()),
                                 bits.size() * sizeof(uint16_t)));
}

std::vector<uint16_t> bitsOf(mlir::DenseElementsAttr attr) {
  llvm::ArrayRef<char> raw = attr.getRawData();
  std::vector<uint16_t> bits(raw.size() / sizeof(uint16_t));
  std::memcpy(bits.data(), raw.data(), bits.size() * sizeof(uint16_t));
  return bits;
}

// OHWI[o][y][x][i] == OIHW[o][i][y][x] for every element.
bool isOhwiOf(const std::vector<uint16_t> &ohwi,
              const std::vector<uint16_t> &oihw, int64_t o, int64_t i,
              int64_t kh, int64_t kw) {
  if (ohwi.size() != oihw.size())
    return false;
  for (int64_t a = 0; a < o; ++a)
    for (int64_t b = 0; b < i; ++b)
      for (int64_t y = 0; y < kh; ++y)
        for (int64_t x = 0; x < kw; ++x)
          if (ohwi[((a * kh + y) * kw + x) * i + b] !=
              oihw[((a * i + b) * kh + y) * kw + x])
            return false;
  return true;
}

// The fusion with hip-rocmlir-channels-last on f16, as the provider adds it.
void addFusion(mlir::PassManager &pm, int64_t minSpatial, bool kyxc = false,
               bool memorySources = false) {
  mlir::hip::RocMlirChannelsLastPassOptions layout;
  layout.minSpatial = minSpatial;
  layout.kyxc = kyxc;
  layout.memorySources = memorySources;
  layout.accelTypes.push_back("f16");
  mlir::hip::addRocMlirFusionPasses(
      pm, mlir::hip::FuseRocMlirAnchorPassOptions(), "", /*winograd=*/false,
      mlir::hip::FuseRocMlirAttentionPassOptions(), layout);
}

void testCube(mlir::MLIRContext &context) {
  mlir::OwningOpRef<mlir::ModuleOp> module =
      mlir::parseSourceString<mlir::ModuleOp>(kCube, &context);
  check(static_cast<bool>(module), "the graph parses");
  if (!module)
    return;
  mlir::PassManager pm(&context);
  addFusion(pm, 16);
  check(mlir::succeeded(pm.run(*module)), "fusion with channels-last runs");

  int convKernels = 0;
  int producers = 0;   // conv kernels returning a transpose to NHWC
  int readers = 0;     // conv kernels reading the cube argument
  int readersBack = 0; // ... through a transpose back to NCHW
  module->walk([&](mlir::func::FuncOp kernel) {
    if (kernel.getSymName() == "main_graph")
      return;
    mlir::hip::ConvOp conv;
    kernel.walk([&](mlir::hip::ConvOp op) { conv = op; });
    if (!conv)
      return;
    ++convKernels;
    auto ret = llvm::cast<mlir::func::ReturnOp>(
        kernel.getBody().front().getTerminator());
    for (mlir::Value v : ret.getOperands())
      if (auto t = v.getDefiningOp<mlir::hip::TransposeOp>();
          t && hasPerm(t, {0, 2, 3, 1}))
        ++producers;
    // A reader: its conv reads the cube (through a view once rewritten).
    mlir::Value input = conv.getInput();
    auto type = llvm::dyn_cast<mlir::RankedTensorType>(input.getType());
    if (!type || type.getShape() != llvm::ArrayRef<int64_t>{1, 8, 8, 8})
      return;
    ++readers;
    if (auto t = input.getDefiningOp<mlir::hip::TransposeOp>();
        t && hasPerm(t, {0, 3, 1, 2}) &&
        llvm::isa<mlir::BlockArgument>(t.getInput()))
      ++readersBack;
  });
  check(convKernels == 3,
        "three conv kernels (got " + std::to_string(convKernels) + ")");
  check(producers == 1, "the producer stores the 1x8x8x8 edge NHWC (got " +
                            std::to_string(producers) + ")");
  check(readers == 2, "two kernels read the 1x8x8x8 edge (got " +
                          std::to_string(readers) + ")");
  check(readersBack == 2,
        "every reader transposes the NHWC argument back to NCHW (got " +
            std::to_string(readersBack) + " of 2)");
}

void testPermutations(mlir::MLIRContext &context) {
  mlir::OpBuilder builder(&context);
  mlir::OwningOpRef<mlir::ModuleOp> module =
      mlir::ModuleOp::create(builder.getUnknownLoc());
  builder.setInsertionPointToStart(module->getBody());
  const int64_t o = 4, i = 8, kh = 3, kw = 3;
  auto oihwType =
      mlir::RankedTensorType::get({o, i, kh, kw}, builder.getF16Type());
  auto ohwiType =
      mlir::RankedTensorType::get({o, kh, kw, i}, builder.getF16Type());
  const std::vector<uint16_t> oihw = iotaBits(oihwType);

  auto inlineConst = mlir::hip::ConstantOp::create(
      builder, builder.getUnknownLoc(), oihwType, rawAttr(oihwType, oihw));
  mlir::FailureOr<mlir::DenseElementsAttr> ohwi =
      mlir::hip::transposeOihwToOhwi(inlineConst, oihwType,
                                     /*memorySources=*/false);
  check(mlir::succeeded(ohwi) && ohwi->getType() == ohwiType,
        "OIHW -> OHWI of an inline constant has the OHWI type");
  if (mlir::succeeded(ohwi)) {
    check(isOhwiOf(bitsOf(*ohwi), oihw, o, i, kh, kw),
          "OIHW -> OHWI puts every element at OHWI[o][y][x][i]");
  }

  auto splat = mlir::hip::ConstantOp::create(
      builder, builder.getUnknownLoc(), oihwType,
      mlir::DenseElementsAttr::get(oihwType, builder.getF16FloatAttr(0.5)));
  mlir::FailureOr<mlir::DenseElementsAttr> splatOhwi =
      mlir::hip::transposeOihwToOhwi(splat, oihwType, false);
  check(mlir::succeeded(splatOhwi) && splatOhwi->isSplat() &&
            splatOhwi->getType() == ohwiType,
        "a splat stays a splat of the OHWI type");

  // A memory-address carrier is read only when its address is live.
  std::vector<uint16_t> live = oihw;
  auto memory = mlir::hip::ConstantOp::create(
      builder, builder.getUnknownLoc(), oihwType,
      builder.getI64IntegerAttr(
          static_cast<int64_t>(reinterpret_cast<uintptr_t>(live.data()))),
      builder.getI64IntegerAttr(
          static_cast<int64_t>(live.size() * sizeof(uint16_t))));
  check(mlir::failed(mlir::hip::transposeOihwToOhwi(memory, oihwType, false)),
        "a memory carrier is not read without memory-sources");
  mlir::FailureOr<mlir::DenseElementsAttr> fromMemory =
      mlir::hip::transposeOihwToOhwi(memory, oihwType, true);
  check(mlir::succeeded(fromMemory) &&
            isOhwiOf(bitsOf(*fromMemory), oihw, o, i, kh, kw),
        "a live memory carrier is read and permuted");

  auto dynamic = mlir::RankedTensorType::get(
      {mlir::ShapedType::kDynamic, i, kh, kw}, builder.getF16Type());
  check(
      mlir::failed(mlir::hip::transposeOihwToOhwi(inlineConst, dynamic, false)),
      "a dynamic filter type is refused");
}

struct ChainKernels {
  int convKernels = 0;
  // The reader's filter: an OHWI argument viewed back to OIHW by the conv.
  bool readerKyxc = false;
  // The producer's filter: its OIHW argument, used by the conv directly.
  bool producerOihw = false;
  int ohwiConstants = 0;       // in main_graph
  int oihwReaderConstants = 0; // 16x16x3x3 constants left in main_graph
  std::vector<uint16_t> ohwiBits;
};

ChainKernels inspectChain(mlir::ModuleOp module) {
  ChainKernels found;
  module.walk([&](mlir::func::FuncOp kernel) {
    if (kernel.getSymName() == "main_graph") {
      kernel.walk([&](mlir::hip::ConstantOp constant) {
        auto type =
            llvm::cast<mlir::RankedTensorType>(constant.getResult().getType());
        if (type.getShape() == llvm::ArrayRef<int64_t>{16, 3, 3, 16}) {
          ++found.ohwiConstants;
          if (auto value = llvm::dyn_cast_or_null<mlir::DenseElementsAttr>(
                  constant.getValueAttr()))
            found.ohwiBits = bitsOf(value);
        }
        if (type.getShape() == llvm::ArrayRef<int64_t>{16, 16, 3, 3})
          ++found.oihwReaderConstants;
      });
      return;
    }
    mlir::hip::ConvOp conv;
    kernel.walk([&](mlir::hip::ConvOp op) { conv = op; });
    if (!conv)
      return;
    ++found.convKernels;
    if (llvm::isa<mlir::BlockArgument>(conv.getInput())) {
      auto filter = llvm::dyn_cast<mlir::BlockArgument>(conv.getWeights());
      found.producerOihw =
          filter &&
          llvm::cast<mlir::RankedTensorType>(filter.getType()).getShape() ==
              llvm::ArrayRef<int64_t>{16, 8, 3, 3};
      return;
    }
    auto view = conv.getWeights().getDefiningOp<mlir::hip::TransposeOp>();
    found.readerKyxc =
        view && hasPerm(view, {0, 3, 1, 2}) &&
        llvm::isa<mlir::BlockArgument>(view.getInput()) &&
        llvm::cast<mlir::RankedTensorType>(view.getInput().getType())
                .getShape() == llvm::ArrayRef<int64_t>{16, 3, 3, 16};
  });
  return found;
}

mlir::OwningOpRef<mlir::ModuleOp> parseChain(mlir::MLIRContext &context,
                                             std::vector<uint16_t> *w1Bits) {
  mlir::OwningOpRef<mlir::ModuleOp> module =
      mlir::parseSourceString<mlir::ModuleOp>(kConstChain, &context);
  if (!module || !w1Bits)
    return module;
  // Distinct values in w1, so the test sees where each element lands.
  module->walk([&](mlir::hip::ConstantOp constant) {
    mlir::StringAttr name = constant.getSourceNameAttr();
    if (!name || name.getValue() != "w1")
      return;
    auto type =
        llvm::cast<mlir::RankedTensorType>(constant.getResult().getType());
    *w1Bits = iotaBits(type);
    constant.setValueAttr(rawAttr(type, *w1Bits));
  });
  return module;
}

void testKyxcRewrite(mlir::MLIRContext &context) {
  std::vector<uint16_t> w1;
  mlir::OwningOpRef<mlir::ModuleOp> module = parseChain(context, &w1);
  check(static_cast<bool>(module) && !w1.empty(), "the constant chain parses");
  if (!module)
    return;
  mlir::PassManager pm(&context);
  addFusion(pm, kChainMinSpatial, /*kyxc=*/true);
  check(mlir::succeeded(pm.run(*module)),
        "fusion with channels-last + KYXC runs");
  ChainKernels found = inspectChain(*module);
  check(found.convKernels == 2, "KYXC: two conv kernels");
  check(
      found.readerKyxc,
      "KYXC: the NHWC-input reader takes an OHWI filter, viewed back to OIHW");
  check(found.producerOihw,
        "KYXC: the NCHW-input producer keeps its OIHW filter");
  check(found.ohwiConstants == 1 && found.oihwReaderConstants == 0,
        "KYXC: main_graph passes one OHWI constant and drops the OIHW one");
  check(isOhwiOf(found.ohwiBits, w1, 16, 16, 3, 3),
        "KYXC: the OHWI constant holds w1 permuted element for element");

  mlir::OwningOpRef<mlir::ModuleOp> off = parseChain(context, nullptr);
  mlir::PassManager offPm(&context);
  addFusion(offPm, kChainMinSpatial);
  check(off && mlir::succeeded(offPm.run(*off)), "fusion without KYXC runs");
  if (!off)
    return;
  ChainKernels plain = inspectChain(*off);
  check(!plain.readerKyxc && plain.ohwiConstants == 0 &&
            plain.oihwReaderConstants == 1,
        "without KYXC every filter stays OIHW");
}

// The filter of a conv behind a Transpose of the model, held inline and as a
// memory address (an initializer above the clone threshold, as the EP passes
// it). A memory address is read only with memory-sources.
void testModelTranspose(mlir::MLIRContext &context) {
  struct Case {
    const char *what;
    bool memory, memorySources, turned;
  };
  for (const Case &c :
       {Case{"inline filter", false, false, true},
        Case{"memory filter", true, true, true},
        Case{"memory filter without memory-sources", true, false, false}}) {
    const std::string what = std::string("model Transpose, ") + c.what + ": ";
    mlir::OwningOpRef<mlir::ModuleOp> module =
        mlir::parseSourceString<mlir::ModuleOp>(kModelTranspose, &context);
    check(static_cast<bool>(module), what + "the graph parses");
    if (!module)
      return;
    std::vector<uint16_t> oihw;
    module->walk([&](mlir::hip::ConstantOp constant) {
      auto type =
          llvm::cast<mlir::RankedTensorType>(constant.getResult().getType());
      oihw = iotaBits(type);
      if (!c.memory) {
        constant.setValueAttr(rawAttr(type, oihw));
        return;
      }
      mlir::OpBuilder builder(constant);
      auto memory = mlir::hip::ConstantOp::create(
          builder, constant.getLoc(), type,
          builder.getI64IntegerAttr(
              static_cast<int64_t>(reinterpret_cast<uintptr_t>(oihw.data()))),
          builder.getI64IntegerAttr(
              static_cast<int64_t>(oihw.size() * sizeof(uint16_t))));
      constant.getResult().replaceAllUsesWith(memory.getResult());
      constant.erase();
    });
    mlir::PassManager pm(&context);
    addFusion(pm, kChainMinSpatial, /*kyxc=*/true, c.memorySources);
    check(mlir::succeeded(pm.run(*module)), what + "the fusion runs");

    int constants = 0;
    bool turned = false;
    module->walk([&](mlir::hip::ConstantOp constant) {
      ++constants;
      auto type =
          llvm::cast<mlir::RankedTensorType>(constant.getResult().getType());
      auto value = llvm::dyn_cast_or_null<mlir::DenseElementsAttr>(
          constant.getValueAttr());
      turned = type.getShape() == llvm::ArrayRef<int64_t>{8, 3, 3, 16} &&
               value && isOhwiOf(bitsOf(value), oihw, 8, 16, 3, 3);
    });
    check(constants == 1, what + "one filter constant is left");
    check(turned == c.turned, what + (c.turned ? "stored OHWI, permuted "
                                                 "element for element"
                                               : "stays OIHW"));
  }
}

// HIPDNN_EP_ROCMLIR_CHANNELS_LAST as the provider parses it.
void checkSetting(llvm::StringRef value, int64_t minSpatial) {
  mlir::hip::RocMlirChannelsLastSetting setting =
      mlir::hip::parseRocMlirChannelsLastSetting(value);
  check(setting.minSpatial == minSpatial,
        "CHANNELS_LAST='" + value.str() + "' -> min-spatial " +
            std::to_string(setting.minSpatial));
}

void testSetting() {
  checkSetting("", 0);
  checkSetting("0", 0);
  checkSetting("off", 0);
  checkSetting("1", 2);
  checkSetting("on", 2);
  checkSetting("force", 2);
  checkSetting("force:256", 256);
  checkSetting("65536", 65536);
  // The shared on / off rule: the negatives in any case are off, anything
  // else is on, also a value the parser does not know.
  checkSetting("OFF", 0);
  checkSetting("False", 0);
  checkSetting("no", 0);
  checkSetting(" 0 ", 0);
  checkSetting("true", 2);
  checkSetting("yes", 2);
  checkSetting("ON", 2);
  checkSetting("typo", 2);
  checkSetting("force:junk", 2);
}

} // namespace

int main() {
  mlir::MLIRContext context;
  mlir::DialectRegistry registry;
  hip::compiler::registerAllDialects(registry);
  context.appendDialectRegistry(registry);
  mlir::hip::registerRocMlirDialects(context);

  testCube(context);
  testPermutations(context);
  testKyxcRewrite(context);
  testModelTranspose(context);
  testSetting();

  if (g_failures) {
    llvm::errs() << g_failures << " check(s) failed\n";
    return 1;
  }
  return 0;
}
