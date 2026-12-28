/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// hip.multi_head_attention as a rocMLIR anchor, from the fusion to the
// embedded binary, compiled for gfx1151 without a GPU. The fusion outlines a
// supported operation into a kernel, alone or with the views and pointwise
// ops around it, and the embed stamps the kernel binary on the dispatch. The
// kernel reaches rocMLIR as one rock.attention, with the pointwise ops as its
// input and output fusions. When rocMLIR rejects the kernel (the high-level
// pipeline, the compile or a deferred compile fails), every op of the kernel
// goes back to main_graph as the fusion found it, so the HIP runtime runs the
// operation; in strict mode the module fails instead.

#include "rocmlir_attention_test.h"

#include "hip/Compiler/RocMlir/RocMlirAutotune.h"
#include "hip/Compiler/RocMlir/RocMlirKernelCompiler.h"
#include "hip/Dialect/Hip/IR/HipDialect.h"
#include "hip/Dialect/Hip/Transforms/Passes.h"
#include "hip/Dialect/Hip/Transforms/Pipelines.h"
#include "hip/InitAllPasses.h"
#include "hip/RocMlir/Transforms/Passes.h"
#include "hip/RocMlir/Transforms/Pipelines.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Pass/PassManager.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/Regex.h"
#include "llvm/Support/raw_ostream.h"

#include <algorithm>
#include <functional>
#include <string>
#include <vector>

namespace {

struct Graph {
  const char *name;
  const char *text;
  /// The kernels of the fusion, the attention kernel included.
  int kernels;
  /// The hip ops of the attention kernel besides the operation, as
  /// "name:count", and the fusions rocMLIR records for it.
  std::vector<const char *> kernelOps;
  std::vector<const char *> inputFusions;
  std::vector<const char *> outputFusions;
  /// The kernel arguments the autotune benchmark fills with a count of keys
  /// (autotuneKeyCountArguments), as {argument, count}.
  std::vector<std::pair<unsigned, int64_t>> keyCounts = {};
  /// Whether the kernel masks the later keys itself.
  bool nativeCausal = false;
  /// The fusion merges the Q, K and V projections in front of the operation.
  /// A rejected attention kernel then leaves the merged projection and its
  /// slices, not the three projections of the graph.
  bool mergedProjections = false;
};

// Cross attention with a projection bias and key lengths under a -inf filter
// (the kernel's last valid key), next to a matmul that reads its result: one
// attention kernel that holds the operation alone, and one matmul kernel.
constexpr const char *kAlone = R"mlir(
func.func @main_graph(%ctx: !hip.context, %q: tensor<2x8x32xf16>,
                      %k: tensor<2x6x32xf16>, %v: tensor<2x6x32xf16>,
                      %bias: tensor<96xf16>, %lengths: tensor<2xi32>,
                      %w: tensor<32x16xf16>) -> tensor<2x8x16xf16> {
  %e = tensor.empty() : tensor<2x8x32xf16>
  %a = hip.multi_head_attention(%ctx)
      ins(%q, %k, %v, %bias, %lengths : tensor<2x8x32xf16>, tensor<2x6x32xf16>,
          tensor<2x6x32xf16>, tensor<96xf16>, tensor<2xi32>)
      outs(%e : tensor<2x8x32xf16>)
      {num_heads = 4 : i64, mask_filter_value = 0xFF800000 : f32}
      : tensor<2x8x32xf16>
  %em = tensor.empty() : tensor<2x8x16xf16>
  %r = hip.matmul(%ctx) ins(%a, %w : tensor<2x8x32xf16>, tensor<32x16xf16>)
      outs(%em : tensor<2x8x16xf16>) : tensor<2x8x16xf16>
  return %r : tensor<2x8x16xf16>
}
)mlir";

// The same operation with a view or a pointwise op on each operand and on
// the result: a negate and a transpose on Q, a reshape on K, an add of two
// tensors on V, a reshape on the key lengths, and a transpose and a residual
// add on the result. One kernel holds all of it.
constexpr const char *kNeighbours = R"mlir(
func.func @main_graph(%ctx: !hip.context, %x: tensor<8x2x32xf16>,
                      %k0: tensor<2x6x4x8xf16>, %v0: tensor<2x6x32xf16>,
                      %v1: tensor<2x6x32xf16>, %bias: tensor<96xf16>,
                      %l0: tensor<2x1xi32>, %res: tensor<8x2x32xf16>)
    -> tensor<8x2x32xf16> {
  %en = tensor.empty() : tensor<8x2x32xf16>
  %n = hip.neg(%ctx) ins(%x : tensor<8x2x32xf16>)
      outs(%en : tensor<8x2x32xf16>) : tensor<8x2x32xf16>
  %eq = tensor.empty() : tensor<2x8x32xf16>
  %q = hip.transpose(%ctx) ins(%n : tensor<8x2x32xf16>)
      outs(%eq : tensor<2x8x32xf16>) {perm = [1, 0, 2]} : tensor<2x8x32xf16>
  %k = tensor.collapse_shape %k0 [[0], [1], [2, 3]]
      : tensor<2x6x4x8xf16> into tensor<2x6x32xf16>
  %ev = tensor.empty() : tensor<2x6x32xf16>
  %v = hip.add(%ctx) ins(%v0, %v1 : tensor<2x6x32xf16>, tensor<2x6x32xf16>)
      outs(%ev : tensor<2x6x32xf16>) -> tensor<2x6x32xf16>
  %lengths = tensor.collapse_shape %l0 [[0, 1]]
      : tensor<2x1xi32> into tensor<2xi32>
  %e = tensor.empty() : tensor<2x8x32xf16>
  %a = hip.multi_head_attention(%ctx)
      ins(%q, %k, %v, %bias, %lengths : tensor<2x8x32xf16>, tensor<2x6x32xf16>,
          tensor<2x6x32xf16>, tensor<96xf16>, tensor<2xi32>)
      outs(%e : tensor<2x8x32xf16>)
      {num_heads = 4 : i64, mask_filter_value = 0xFF800000 : f32}
      : tensor<2x8x32xf16>
  %et = tensor.empty() : tensor<8x2x32xf16>
  %t = hip.transpose(%ctx) ins(%a : tensor<2x8x32xf16>)
      outs(%et : tensor<8x2x32xf16>) {perm = [1, 0, 2]} : tensor<8x2x32xf16>
  %er = tensor.empty() : tensor<8x2x32xf16>
  %r = hip.add(%ctx) ins(%t, %res : tensor<8x2x32xf16>, tensor<8x2x32xf16>)
      outs(%er : tensor<8x2x32xf16>) -> tensor<8x2x32xf16>
  return %r : tensor<8x2x32xf16>
}
)mlir";

// A view on each side input (a reshape of the projection bias, a transpose
// of the key mask flags, a transpose and a reshape of the attention bias),
// and an activation and a cast on the result: the kernel stores f32.
constexpr const char *kSideViews = R"mlir(
func.func @main_graph(%ctx: !hip.context, %q: tensor<2x8x32xf16>,
                      %k: tensor<2x8x32xf16>, %v: tensor<2x8x32xf16>,
                      %b0: tensor<3x32xf16>, %m0: tensor<8x2xi32>,
                      %a0: tensor<8x8x4xf16>) -> tensor<2x8x32xf32> {
  %b = tensor.collapse_shape %b0 [[0, 1]] : tensor<3x32xf16> into tensor<96xf16>
  %em = tensor.empty() : tensor<2x8xi32>
  %m = hip.transpose(%ctx) ins(%m0 : tensor<8x2xi32>)
      outs(%em : tensor<2x8xi32>) {perm = [1, 0]} : tensor<2x8xi32>
  %et = tensor.empty() : tensor<4x8x8xf16>
  %at = hip.transpose(%ctx) ins(%a0 : tensor<8x8x4xf16>)
      outs(%et : tensor<4x8x8xf16>) {perm = [2, 0, 1]} : tensor<4x8x8xf16>
  %ab = tensor.expand_shape %at [[0, 1], [2], [3]] output_shape [1, 4, 8, 8]
      : tensor<4x8x8xf16> into tensor<1x4x8x8xf16>
  %e = tensor.empty() : tensor<2x8x32xf16>
  %a = hip.multi_head_attention(%ctx)
      ins(%q, %k, %v, %b, %m, %ab : tensor<2x8x32xf16>, tensor<2x8x32xf16>,
          tensor<2x8x32xf16>, tensor<96xf16>, tensor<2x8xi32>,
          tensor<1x4x8x8xf16>)
      outs(%e : tensor<2x8x32xf16>) {num_heads = 4 : i64} : tensor<2x8x32xf16>
  %es = tensor.empty() : tensor<2x8x32xf16>
  %s = hip.sigmoid(%ctx) ins(%a : tensor<2x8x32xf16>)
      outs(%es : tensor<2x8x32xf16>) : tensor<2x8x32xf16>
  %ex = tensor.empty() : tensor<2x8x32xf16>
  %x = hip.mul(%ctx) ins(%s, %a : tensor<2x8x32xf16>, tensor<2x8x32xf16>)
      outs(%ex : tensor<2x8x32xf16>) -> tensor<2x8x32xf16>
  %ec = tensor.empty() : tensor<2x8x32xf32>
  %r = hip.cast(%ctx) ins(%x : tensor<2x8x32xf16>)
      outs(%ec : tensor<2x8x32xf32>) {to = 1 : i64} : tensor<2x8x32xf32>
  return %r : tensor<2x8x32xf32>
}
)mlir";

// The result of the operation is read outside the kernel next to its
// epilogue, so the kernel has two results.
constexpr const char *kTwoResults = R"mlir(
func.func @main_graph(%ctx: !hip.context, %q: tensor<2x8x32xf16>,
                      %k: tensor<2x8x32xf16>, %v: tensor<2x8x32xf16>,
                      %res: tensor<2x8x32xf16>)
    -> (tensor<2x8x32xf16>, tensor<2x8x32xf16>) {
  %e = tensor.empty() : tensor<2x8x32xf16>
  %a = hip.multi_head_attention(%ctx)
      ins(%q, %k, %v : tensor<2x8x32xf16>, tensor<2x8x32xf16>,
          tensor<2x8x32xf16>)
      outs(%e : tensor<2x8x32xf16>) {num_heads = 4 : i64} : tensor<2x8x32xf16>
  %en = tensor.empty() : tensor<2x8x32xf16>
  %n = hip.neg(%ctx) ins(%a : tensor<2x8x32xf16>)
      outs(%en : tensor<2x8x32xf16>) : tensor<2x8x32xf16>
  %er = tensor.empty() : tensor<2x8x32xf16>
  %r = hip.add(%ctx) ins(%n, %res : tensor<2x8x32xf16>, tensor<2x8x32xf16>)
      outs(%er : tensor<2x8x32xf16>) -> tensor<2x8x32xf16>
  return %a, %r : tensor<2x8x32xf16>, tensor<2x8x32xf16>
}
)mlir";

// A causal mask next to key flags with the default filter value, -10000. The
// flags are a term and the causal mask is the one of the kernel.
constexpr const char *kCausalNative = R"mlir(
func.func @main_graph(%ctx: !hip.context, %q: tensor<2x8x32xf16>,
                      %k: tensor<2x8x32xf16>, %v: tensor<2x8x32xf16>,
                      %flags: tensor<2x8xi32>) -> tensor<2x8x32xf16> {
  %e = tensor.empty() : tensor<2x8x32xf16>
  %a = "hip.multi_head_attention"(%ctx, %q, %k, %v, %flags, %e) {
      operandSegmentSizes = array<i32: 1, 1, 1, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0>,
      num_heads = 4 : i64, unidirectional = 1 : i64
    } : (!hip.context, tensor<2x8x32xf16>, tensor<2x8x32xf16>,
         tensor<2x8x32xf16>, tensor<2x8xi32>, tensor<2x8x32xf16>)
      -> tensor<2x8x32xf16>
  return %a : tensor<2x8x32xf16>
}
)mlir";

// The same with the lowest float as the filter value. A row can then lose
// every earlier key to the flags; the causal mask stays the one of the
// kernel, and the term holds the padding alone.
constexpr const char *kCausalLowestFilter = R"mlir(
func.func @main_graph(%ctx: !hip.context, %q: tensor<2x8x32xf16>,
                      %k: tensor<2x8x32xf16>, %v: tensor<2x8x32xf16>,
                      %flags: tensor<2x8xi32>) -> tensor<2x8x32xf16> {
  %e = tensor.empty() : tensor<2x8x32xf16>
  %a = "hip.multi_head_attention"(%ctx, %q, %k, %v, %flags, %e) {
      operandSegmentSizes = array<i32: 1, 1, 1, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0>,
      num_heads = 4 : i64, unidirectional = 1 : i64,
      mask_filter_value = 0xFF7FFFFF : f32
    } : (!hip.context, tensor<2x8x32xf16>, tensor<2x8x32xf16>,
         tensor<2x8x32xf16>, tensor<2x8xi32>, tensor<2x8x32xf16>)
      -> tensor<2x8x32xf16>
  return %a : tensor<2x8x32xf16>
}
)mlir";

// The Q, K and V projections of one activation, each a gemm on [B*S, D]
// with its bias and a reshape, as an encoder block holds them, and key
// lengths under a -inf filter. The fusion
// merges the three into one gemm kernel, and the attention kernel reads Q, K
// and V as three slices of its one argument.
constexpr const char *kMergedProjections = R"mlir(
func.func @main_graph(%ctx: !hip.context, %x: tensor<16x32xf16>,
                      %bias: tensor<96xf16>, %lengths: tensor<2xi32>)
    -> tensor<2x8x32xf16> {
  %wq = hip.constant {value = dense<0.03125> : tensor<32x32xf16>} : tensor<32x32xf16>
  %wk = hip.constant {value = dense<0.0625> : tensor<32x32xf16>} : tensor<32x32xf16>
  %wv = hip.constant {value = dense<0.125> : tensor<32x32xf16>} : tensor<32x32xf16>
  %bq = hip.constant {value = dense<1.0> : tensor<32xf16>} : tensor<32xf16>
  %bk = hip.constant {value = dense<2.0> : tensor<32xf16>} : tensor<32xf16>
  %bv = hip.constant {value = dense<3.0> : tensor<32xf16>} : tensor<32xf16>
  %e0 = tensor.empty() : tensor<16x32xf16>
  %q0 = hip.gemm(%ctx) ins(%x, %wq, %bq : tensor<16x32xf16>,
      tensor<32x32xf16>, tensor<32xf16>)
      outs(%e0 : tensor<16x32xf16>) : tensor<16x32xf16>
  %q = tensor.expand_shape %q0 [[0, 1], [2]] output_shape [2, 8, 32]
      : tensor<16x32xf16> into tensor<2x8x32xf16>
  %e1 = tensor.empty() : tensor<16x32xf16>
  %k0 = hip.gemm(%ctx) ins(%x, %wk, %bk : tensor<16x32xf16>,
      tensor<32x32xf16>, tensor<32xf16>)
      outs(%e1 : tensor<16x32xf16>) : tensor<16x32xf16>
  %k = tensor.expand_shape %k0 [[0, 1], [2]] output_shape [2, 8, 32]
      : tensor<16x32xf16> into tensor<2x8x32xf16>
  %e2 = tensor.empty() : tensor<16x32xf16>
  %v0 = hip.gemm(%ctx) ins(%x, %wv, %bv : tensor<16x32xf16>,
      tensor<32x32xf16>, tensor<32xf16>)
      outs(%e2 : tensor<16x32xf16>) : tensor<16x32xf16>
  %v = tensor.expand_shape %v0 [[0, 1], [2]] output_shape [2, 8, 32]
      : tensor<16x32xf16> into tensor<2x8x32xf16>
  %e = tensor.empty() : tensor<2x8x32xf16>
  %a = hip.multi_head_attention(%ctx)
      ins(%q, %k, %v, %bias, %lengths : tensor<2x8x32xf16>, tensor<2x8x32xf16>,
          tensor<2x8x32xf16>, tensor<96xf16>, tensor<2xi32>)
      outs(%e : tensor<2x8x32xf16>)
      {num_heads = 4 : i64, mask_filter_value = 0xFF800000 : f32}
      : tensor<2x8x32xf16>
  return %a : tensor<2x8x32xf16>
}
)mlir";

// The operation alone already has input fusions: the projection bias is one
// add on each of Q, K and V, and the last valid key is the length, at least
// 1, minus one.
const Graph kGraphs[] = {
    // The lengths, argument 4, are a count of the 6 keys.
    {"alone",
     kAlone,
     2,
     {},
     {"addf", "addf", "addf", "maxsi", "addi"},
     {},
     {{4, 6}}},
    {"neighbours",
     kNeighbours,
     1,
     {"hip.neg:1", "hip.transpose:2", "hip.add:2", "tensor.collapse_shape:2"},
     {"negf", "addf", "addf", "addf", "addf", "maxsi", "addi"},
     {"addf"},
     {{5, 6}}},
    {"side views",
     kSideViews,
     1,
     {"hip.transpose:2", "tensor.collapse_shape:1", "tensor.expand_shape:1",
      "hip.sigmoid:1", "hip.mul:1", "hip.cast:1"},
     // The mask flags become the additive mask of the scores.
     {"addf", "addf", "addf", "cmpi", "select"},
     {"subf", "exp", "addf", "divf", "mulf", "extf"}},
    // rocMLIR folds the negate and the add into one subtract.
    {"two results", kTwoResults, 1, {"hip.neg:1", "hip.add:1"}, {}, {"subf"}},
    {"causal next to flags",
     kCausalNative,
     1,
     {},
     {"cmpi", "select"},
     {},
     {},
     /*nativeCausal=*/true},
    {"causal next to flags, lowest filter",
     kCausalLowestFilter,
     1,
     {},
     {"cmpi", "select"},
     {},
     {},
     /*nativeCausal=*/true},
    // The slices and reshapes are views: they add no fusion.
    {"merged projections",
     kMergedProjections,
     2,
     {"tensor.extract_slice:3", "tensor.expand_shape:3"},
     {"addf", "addf", "addf", "addi", "maxsi"},
     {},
     {{2, 8}},
     /*nativeCausal=*/false,
     /*mergedProjections=*/true},
};

// The kernel symbols without their number: the attention kernel takes one,
// so the kernels beside it are numbered differently without it.
std::string dropKernelNumbers(std::string graph) {
  llvm::Regex number("(kernel = @[a-z_0-9]*[a-z])_[0-9]+");
  std::string next;
  while ((next = number.sub("\\1", graph)) != graph)
    graph = next;
  return graph;
}

// The graph that a rejected attention kernel leaves when the fusion merged
// the projections in front of it: the fusion up to the merge, then every
// other kernel, with the operation a HIP op.
std::string printMergedWithoutAttentionKernel(mlir::MLIRContext &context,
                                              llvm::StringRef text) {
  mlir::OwningOpRef<mlir::ModuleOp> module =
      mlir::parseSourceString<mlir::ModuleOp>(text, &context);
  mlir::hip::FuseRocMlirAnchorPassOptions options;
  options.arch = "gfx1151";
  options.attention = false;
  mlir::PassManager pm(&context);
  pm.addNestedPass<mlir::func::FuncOp>(
      mlir::hip::createFuseRocMlirAttentionPass());
  pm.addNestedPass<mlir::func::FuncOp>(
      mlir::hip::createRocMlirMergeSiblingAnchorsPass());
  mlir::hip::addRocMlirFusionPasses(pm, options);
  if (!module || mlir::failed(pm.run(*module)))
    return "";
  dropBinaries(*module);
  return printGraph(*module);
}

bool isAttentionKernel(llvm::StringRef name) {
  return name.contains("multi_head_attention");
}

mlir::func::FuncOp attentionKernel(mlir::ModuleOp module) {
  for (auto func : module.getOps<mlir::func::FuncOp>())
    if (func->hasAttr("rock.kernel") && isAttentionKernel(func.getSymName()))
      return func;
  return nullptr;
}

void testGraph(mlir::MLIRContext &context, const Graph &graph) {
  const std::string name = graph.name;
  mlir::OwningOpRef<mlir::ModuleOp> original =
      mlir::parseSourceString<mlir::ModuleOp>(graph.text, &context);
  // The switch: off, the operation stays in main_graph.
  mlir::OwningOpRef<mlir::ModuleOp> off =
      fuse(context, graph.text, /*attention=*/false);
  mlir::OwningOpRef<mlir::ModuleOp> fused =
      fuse(context, graph.text, /*attention=*/true);
  if (!original || !off || !fused) {
    check(false, name + ": the graph parses and the fusion runs");
    return;
  }
  auto offMain = off->lookupSymbol<mlir::func::FuncOp>("main_graph");
  check(countOps(offMain, "hip.multi_head_attention") == 1 &&
            !attentionKernel(*off),
        name + ": attention=false keeps the operation in main_graph");

  // What the fusion outlines.
  auto main = fused->lookupSymbol<mlir::func::FuncOp>("main_graph");
  mlir::func::FuncOp kernel = attentionKernel(*fused);
  Counts outlined = count(*fused);
  check(kernel && outlined.kernels == graph.kernels &&
            outlined.dispatches == graph.kernels &&
            countOps(main, "hip.multi_head_attention") == 0,
        name + ": the fusion outlines the attention into a kernel");
  if (!kernel)
    return;
  check(countOps(kernel, "hip.multi_head_attention") == 1,
        name + ": the kernel holds one operation");
  for (llvm::StringRef entry : graph.kernelOps) {
    auto [op, number] = entry.split(':');
    unsigned expected = 0;
    number.getAsInteger(10, expected);
    check(countOps(kernel, op) == expected && countOps(main, op) == 0,
          name + ": the kernel holds every " + op.str());
  }
  const std::string kernelName = kernel.getSymName().str();

  // The kernel as rocMLIR compiles it: one rock.attention, and each pointwise
  // op as an input or an output fusion.
  {
    mlir::OwningOpRef<mlir::ModuleOp> module = fused->clone();
    mlir::OwningOpRef<mlir::ModuleOp> kernels =
        mlir::hip::takeRocMlirKernelsAsTosaModule(*module, "gfx1151");
    mlir::OwningOpRef<mlir::ModuleOp> single =
        kernels ? mlir::hip::takeRocMlirKernelModule(*kernels, kernelName)
                : nullptr;
    check(single && isTosaAttentionKernel(single->getOperation()),
          name + ": convert-hip-to-tosa leaves TOSA and one attention op");
    mlir::hip::CompiledKernel highLevel;
    bool ok = single &&
              mlir::hip::runRocMlirOnKernel(
                  *single, "gfx1151", /*stopAfterHighLevel=*/true, highLevel);
    check(ok, name + ": the kernel passes the rocMLIR high-level pipeline");
    if (ok) {
      llvm::StringRef ir = highLevel.highLevelMlir;
      check(countOps(single->getOperation(), "rock.attention") == 1 &&
                countOps(single->getOperation(), "rock.gemm") == 0 &&
                ir.count("hip.") == 0 && ir.count("tosa.") == 0,
            name + ": the kernel is one rock.attention and no hip or tosa op");
      check(holdsFusions(ir, "rock.input_fusions", graph.inputFusions),
            name + ": the input fusions");
      check(holdsFusions(ir, "rock.output_fusions", graph.outputFusions),
            name + ": the output fusions");
      check(ir.contains("causal") == graph.nativeCausal,
            name + ": the causal mask of the kernel");
      auto function = *single->getOps<mlir::func::FuncOp>().begin();
      llvm::DenseMap<unsigned, int64_t> keyCounts =
          mlir::hip::autotuneKeyCountArguments(function);
      bool sameCounts = keyCounts.size() == graph.keyCounts.size();
      for (auto [argument, number] : graph.keyCounts)
        sameCounts &= keyCounts.lookup(argument) == number;
      check(sameCounts, name + ": the arguments the benchmark fills with a "
                               "count of keys");
    }
  }

  llvm::SmallVector<std::string> reasons;
  auto onHipPath = [&](llvm::StringRef name, llvm::StringRef reason) {
    reasons.push_back((name + ": " + reason).str());
  };
  mlir::hip::RocMlirEmbedOptions options;
  options.arch = "gfx1151";
  options.onHipPath = onHipPath;

  // The default compile.
  {
    mlir::OwningOpRef<mlir::ModuleOp> module = fused->clone();
    check(mlir::succeeded(
              mlir::hip::compileAndEmbedRocMlirKernels(*module, options)),
          name + ": the attention kernel compiles");
    Counts counts = count(*module);
    check(counts.dispatches == graph.kernels &&
              counts.dispatchesWithBinary == graph.kernels &&
              countOps(module->getOperation(), "hip.multi_head_attention") ==
                  0 &&
              reasons.empty(),
          name + ": every dispatch carries a binary and nothing ran as hip "
                 "ops");
  }

  // Each stage that can reject the kernel, simulated for the attention
  // kernel alone; any other kernel compiles as usual.
  struct Rejection {
    const char *stage;
    mlir::hip::RocMlirEmbedOptions options;
  };
  auto compileOne = [](mlir::ModuleOp single, llvm::StringRef name,
                       mlir::hip::CompiledKernel &out) {
    return !isAttentionKernel(name) &&
           mlir::hip::compileRocMlirDefaultPerfConfig(single, "gfx1151", out);
  };
  // A deferred compile: `compileOne` queues the attention kernel, and the
  // finish step leaves it without a binary.
  auto queueOne = [](mlir::ModuleOp single, llvm::StringRef name,
                     mlir::hip::CompiledKernel &out) {
    return isAttentionKernel(name) ||
           mlir::hip::compileRocMlirDefaultPerfConfig(single, "gfx1151", out);
  };
  auto finish = [](llvm::StringMap<mlir::hip::CompiledKernel> &) {
    return true;
  };
  Rejection compileFails{"compile", options};
  compileFails.options.compileOne = compileOne;
  Rejection deferredFails{"deferred compile", options};
  deferredFails.options.compileOne = queueOne;
  deferredFails.options.finishCompiles = finish;

  // After a rejection main_graph computes its results with the ops of the
  // graph before the fusion; the other kernels stay dispatches, as in the
  // fusion without the attention anchor.
  dropBinaries(*off);
  const std::string restored =
      graph.mergedProjections
          ? dropKernelNumbers(
                printMergedWithoutAttentionKernel(context, graph.text))
      : graph.kernels == 1 ? printGraph(*original)
                           : printGraph(*off);

  for (const Rejection &rejection : {compileFails, deferredFails}) {
    const std::string stage = name + ": " + rejection.stage;
    mlir::OwningOpRef<mlir::ModuleOp> module = fused->clone();
    reasons.clear();
    check(mlir::succeeded(mlir::hip::compileAndEmbedRocMlirKernels(
              *module, rejection.options)),
          stage + " fails: the module still compiles");
    Counts counts = count(*module);
    check(counts.kernels == 0 && counts.dispatches == graph.kernels - 1 &&
              counts.dispatchesWithBinary == graph.kernels - 1,
          stage + " fails: the other kernels keep their binaries");
    dropBinaries(*module);
    const std::string found = graph.mergedProjections
                                  ? dropKernelNumbers(printGraph(*module))
                                  : printGraph(*module);
    if (found != restored)
      llvm::errs() << "expected:\n" << restored << "found:\n" << found;
    check(found == restored,
          stage + " fails: every op of the kernel is back in main_graph "
                  "unchanged");
    check(reasons.size() == 1 && isAttentionKernel(reasons[0]) &&
              llvm::StringRef(reasons[0])
                  .ends_with(std::string(": ") + rejection.stage),
          stage + " fails: reported with the kernel and the stage");

    mlir::hip::RocMlirEmbedOptions strictRejection = rejection.options;
    strictRejection.strict = true;
    mlir::OwningOpRef<mlir::ModuleOp> strictModule = fused->clone();
    mlir::ScopedDiagnosticHandler quiet(
        &context, [](mlir::Diagnostic &) { return mlir::success(); });
    check(mlir::failed(mlir::hip::compileAndEmbedRocMlirKernels(
              *strictModule, strictRejection)),
          stage + " fails, strict: the module fails");
  }
}

} // namespace

int main() {
  mlir::MLIRContext context;
  mlir::DialectRegistry registry;
  hip::compiler::registerAllDialects(registry);
  context.appendDialectRegistry(registry);
  mlir::hip::registerRocMlirDialects(context);

  for (const Graph &graph : kGraphs)
    testGraph(context, graph);

  if (g_failures) {
    llvm::errs() << g_failures << " check(s) failed\n";
    return 1;
  }
  llvm::outs() << "rocmlir attention kernel passed\n";
  return 0;
}
