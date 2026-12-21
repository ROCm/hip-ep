/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "Dialect/Hip/TestHipPasses.h"

#include "hip/Dialect/Hip/IR/HipDialect.h"

#ifdef ENABLE_ROCMLIRTRITON
#include "hip/Compiler/RocMlir/RocMlirKernelCompiler.h"
#include "hip/Compiler/RocMlirChannelsLastGate.h"

#include "llvm/Support/raw_ostream.h"
#endif

#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/Pass.h"

#include <algorithm>
#include <iterator>

namespace {

class TestMalformedReifyOp final
    : public mlir::Op<TestMalformedReifyOp, mlir::OpTrait::ZeroOperands,
                      mlir::OpTrait::VariadicResults,
                      mlir::ReifyRankedShapedTypeOpInterface::Trait> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(TestMalformedReifyOp)
  using Op::Op;

  static llvm::StringRef getOperationName() {
    return "hip.test_malformed_reify";
  }
  static llvm::ArrayRef<llvm::StringRef> getAttributeNames() {
    static const llvm::StringRef names[] = {"kind"};
    return names;
  }

  mlir::LogicalResult
  reifyResultShapes(mlir::OpBuilder &builder,
                    mlir::ReifiedRankedShapedTypeDims &reified) {
    auto kind = (*this)->getAttrOfType<mlir::StringAttr>("kind");
    if (!kind)
      return emitOpError("requires a string 'kind' attribute");

    reified.clear();
    if (kind.getValue() == "result_count")
      return mlir::success();
    if (kind.getValue() == "rank") {
      reified.push_back({builder.getIndexAttr(1)});
      return mlir::success();
    }
    if (kind.getValue() == "static_contradiction") {
      reified.push_back({builder.getIndexAttr(3), builder.getIndexAttr(4)});
      return mlir::success();
    }
    if (kind.getValue() == "negative_extent") {
      reified.push_back({builder.getIndexAttr(-2)});
      return mlir::success();
    }
    return emitOpError("unknown malformed-reifier fixture kind '")
           << kind.getValue() << "'";
  }
};

/// Probe the HipDpsOp shared default on a zero-result memref-mode operation.
struct TestHipDpsDefaultReifyPass final
    : public mlir::PassWrapper<TestHipDpsDefaultReifyPass,
                               mlir::OperationPass<mlir::ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(TestHipDpsDefaultReifyPass)

  llvm::StringRef getArgument() const final {
    return "test-hip-dps-default-reify";
  }
  llvm::StringRef getDescription() const final {
    return "Test the shared HIP DPS default reification contract";
  }

  void runOnOperation() final {
    mlir::IRRewriter rewriter(&getContext());
    mlir::WalkResult walkResult =
        getOperation().walk([&](mlir::hip::HipDpsOp op) -> mlir::WalkResult {
          mlir::Operation *operation = op.getOperation();
          if (operation->hasAttr("test.reify_rank_zero")) {
            auto reify =
                mlir::cast<mlir::ReifyRankedShapedTypeOpInterface>(operation);
            rewriter.setInsertionPoint(operation);
            mlir::ReifiedRankedShapedTypeDims reified;
            if (mlir::failed(reify.reifyResultShapes(rewriter, reified)) ||
                reified.size() != 1 || !reified.front().empty()) {
              operation->emitOpError(
                  "rank-zero reification must return one empty shape");
              return mlir::WalkResult::interrupt();
            }
            operation->setAttr("test.rank_zero_reified",
                               rewriter.getUnitAttr());
            return mlir::WalkResult::advance();
          }

          if (operation->hasAttr("test.default_reify_failure_atomic")) {
            auto dps = mlir::cast<mlir::DestinationStyleOpInterface>(operation);
            mlir::Operation::operand_range inits = dps.getDpsInits();
            if (operation->getNumResults() < 2 || inits.size() < 2) {
              operation->emitOpError(
                  "default-reify atomicity fixture requires two results");
              return mlir::WalkResult::interrupt();
            }

            mlir::Value secondInit = *std::next(inits.begin());
            mlir::Type initType = secondInit.getType();
            auto rankedInit = mlir::cast<mlir::RankedTensorType>(initType);
            llvm::SmallVector<int64_t> invalidShape(rankedInit.getShape());
            invalidShape.push_back(mlir::ShapedType::kDynamic);
            mlir::Type invalidType = mlir::RankedTensorType::get(
                invalidShape, rankedInit.getElementType(),
                rankedInit.getEncoding());
            secondInit.setType(invalidType);

            mlir::Block *block = operation->getBlock();
            size_t before = std::distance(block->begin(), block->end());
            rewriter.setInsertionPoint(operation);
            mlir::ReifiedRankedShapedTypeDims reified;
            mlir::LogicalResult status =
                op.reifyResultShapes(rewriter, reified);
            size_t after = std::distance(block->begin(), block->end());

            secondInit.setType(initType);
            if (mlir::succeeded(status)) {
              operation->emitOpError(
                  "rank-mismatched second init unexpectedly reified");
              return mlir::WalkResult::interrupt();
            }
            if (after != before || !reified.empty()) {
              operation->emitOpError("failed default reification mutated IR");
              return mlir::WalkResult::interrupt();
            }
            operation->setAttr("test.default_reify_failure_atomic_passed",
                               rewriter.getUnitAttr());
            return mlir::WalkResult::advance();
          }

          if (!operation->hasAttr("test.default_reify"))
            return mlir::WalkResult::advance();
          rewriter.setInsertionPoint(operation);
          mlir::ReifiedRankedShapedTypeDims reified;
          if (mlir::failed(op.reifyResultShapes(rewriter, reified))) {
            operation->emitOpError(
                "shared default reification unexpectedly failed");
            return mlir::WalkResult::interrupt();
          }
          if (!reified.empty()) {
            operation->emitOpError()
                << "shared default reification returned " << reified.size()
                << " vector(s) for a zero-result memref-mode op";
            return mlir::WalkResult::interrupt();
          }
          return mlir::WalkResult::advance();
        });
    if (walkResult.wasInterrupted())
      signalPassFailure();
  }
};

#ifdef ENABLE_ROCMLIRTRITON
/// Runs the rocMLIR fusion through the channels-last no-row gate, per model or
/// per edge, with a table in which every looked-up key has a row except the
/// miss-at'th one and any key containing miss-match, and prints the decision.
/// Keys are computed for gfx1151 with 20 WGPs; f16 is the accelerated type.
struct TestRocMlirChannelsLastGatePass final
    : public mlir::PassWrapper<TestRocMlirChannelsLastGatePass,
                               mlir::OperationPass<mlir::ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(TestRocMlirChannelsLastGatePass)

  TestRocMlirChannelsLastGatePass() = default;
  TestRocMlirChannelsLastGatePass(const TestRocMlirChannelsLastGatePass &pass)
      : PassWrapper(pass) {}

  llvm::StringRef getArgument() const final {
    return "test-hip-rocmlir-channels-last-gate";
  }
  llvm::StringRef getDescription() const final {
    return "Test the no-row gate of hip-rocmlir-channels-last";
  }
  void getDependentDialects(mlir::DialectRegistry &registry) const final {
    mlir::hip::registerRocMlirDialects(registry);
  }

  Option<int64_t> minSpatial{*this, "min-spatial",
                             llvm::cl::desc("hip-rocmlir-channels-last option"),
                             llvm::cl::init(16)};
  Option<int64_t> missAt{
      *this, "miss-at",
      llvm::cl::desc("Index of the looked-up key that has no row; -1: none"),
      llvm::cl::init(-1)};
  Option<std::string> missMatch{
      *this, "miss-match",
      llvm::cl::desc("Keys containing this text ('_' for a space) have no row"),
      llvm::cl::init("")};
  Option<bool> checkAll{*this, "check-all", llvm::cl::desc("Look up every key"),
                        llvm::cl::init(false)};
  Option<bool> perEdge{*this, "per-edge",
                       llvm::cl::desc("Decide per edge, not per model"),
                       llvm::cl::init(false)};
  Option<bool> kyxc{*this, "kyxc", llvm::cl::desc("KYXC filters"),
                    llvm::cl::init(false)};

  void runOnOperation() final {
    int64_t index = 0;
    std::string match = missMatch;
    std::replace(match.begin(), match.end(), '_', ' ');
    auto hasRow = [&](llvm::StringRef key) {
      return index++ != missAt && (match.empty() || !key.contains(match));
    };
    mlir::hip::RocMlirChannelsLastOptions layout;
    layout.accelTypes.push_back("f16");
    layout.kyxcFilters = kyxc;
    mlir::hip::RocMlirChannelsLastGateResult result;
    if (mlir::failed(mlir::hip::runRocMlirFusionWithChannelsLastGate(
            getOperation(), mlir::hip::FuseRocMlirAnchorPassOptions(),
            /*reportPath=*/"", /*winograd=*/false,
            mlir::hip::FuseRocMlirAttentionPassOptions(), minSpatial, "gfx1151",
            /*numCU=*/20, hasRow, checkAll, perEdge, result, layout)))
      return signalPassFailure();
    llvm::errs() << "channels-last gate: decision="
                 << (result.edgesKept == result.edges ? "nhwc"
                     : result.edgesKept == 0          ? "nchw"
                                                      : "mixed")
                 << " changed=" << result.changedKernels
                 << " checked=" << result.keysChecked
                 << " missing=" << result.keysWithoutRows.size()
                 << " edges=" << result.edges << " kept=" << result.edgesKept
                 << " rounds=" << result.rounds << "\n";
    for (const std::string &key : result.keysWithoutRows)
      llvm::errs() << "no row: " << key << "\n";
  }
};
#endif

} // namespace

void mlir::hip::test::registerHipTestPasses(DialectRegistry &registry) {
  registry.addExtension(+[](MLIRContext *, HipDialect *dialect) {
    RegisteredOperationName::insert<TestMalformedReifyOp>(*dialect);
  });
  PassRegistration<TestHipDpsDefaultReifyPass>();
#ifdef ENABLE_ROCMLIRTRITON
  PassRegistration<TestRocMlirChannelsLastGatePass>();
#endif
}
