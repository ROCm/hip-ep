/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "Passes.h"

#include "Patterns.h"
#include "SourceDialects.h"
#include "TorchShape.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/raw_ostream.h"

#include "TargetDialects.h"
#include "hip/Conversion/UnsupportedOps.h"
#include "hip/Dialect/Hip/IR/HipDialect.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Func/Transforms/FuncConversions.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/DialectConversion.h"
#include "torch-mlir/Dialect/Torch/IR/TorchDialect.h"
#include "torch-mlir/Dialect/Torch/IR/TorchOps.h"
#include <set>

using namespace mlir;
namespace Torch = mlir::torch::Torch;

namespace {

RankedTensorType toBuiltinTensor(Torch::ValueTensorType type) {
  if (!type.hasSizes() || !type.hasDtype())
    return {};
  Type dtype = type.getDtype();
  if (auto integer = dyn_cast<IntegerType>(dtype);
      integer && integer.isSigned())
    dtype = IntegerType::get(type.getContext(), integer.getWidth());
  if (!isa<IntegerType, FloatType>(dtype))
    return {};
  SmallVector<int64_t> shape(type.getSizes());
  for (auto &dim : shape)
    if (dim == Torch::kUnknownSize)
      dim = ShapedType::kDynamic;
  return RankedTensorType::get(shape, dtype);
}

class ConstantIntLowering : public OpConversionPattern<Torch::ConstantIntOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(Torch::ConstantIntOp op, OpAdaptor,
                  ConversionPatternRewriter &rewriter) const override {
    rewriter.replaceOpWithNewOp<arith::ConstantIntOp>(
        op, op.getValueAttr().getValue().getSExtValue(), 64);
    return success();
  }
};

class ConstantBoolLowering : public OpConversionPattern<Torch::ConstantBoolOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(Torch::ConstantBoolOp op, OpAdaptor,
                  ConversionPatternRewriter &rewriter) const override {
    rewriter.replaceOpWithNewOp<arith::ConstantIntOp>(op, op.getValue(), 1);
    return success();
  }
};

class NoneLowering : public OpConversionPattern<Torch::ConstantNoneOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(Torch::ConstantNoneOp op, OneToNOpAdaptor,
                  ConversionPatternRewriter &rewriter) const override {
    rewriter.replaceOpWithMultiple(op, {ValueRange()});
    return success();
  }
};

class IntListLowering : public OpConversionPattern<Torch::PrimListConstructOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(Torch::PrimListConstructOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto list = dyn_cast<Torch::ListType>(op.getResult().getType());
    if (!list ||
        !isa<Torch::IntType, Torch::FloatType>(list.getContainedType()))
      return failure();
    auto type =
        getTypeConverter()->convertType<RankedTensorType>(op.getResult());
    if (!type)
      return rewriter.notifyMatchFailure(op, "expected a list of integers");
    rewriter.replaceOpWithNewOp<tensor::FromElementsOp>(op, type,
                                                        adaptor.getElements());
    return success();
  }
};

void populateFrontendPatterns(RewritePatternSet &patterns,
                              const TypeConverter &converter) {
  auto &context = *patterns.getContext();
  patterns.add<ConstantIntLowering, ConstantBoolLowering, IntListLowering,
               NoneLowering>(converter, &context);
  hip::pytorch::populateActivationPatterns(patterns, converter);
  hip::pytorch::populateArithmeticPatterns(patterns, converter);
  hip::pytorch::populateAttentionPatterns(patterns, converter);
  hip::pytorch::populateConstantPatterns(patterns, converter);
  hip::pytorch::populateConvolutionPatterns(patterns, converter);
  hip::pytorch::populateCopyPatterns(patterns, converter);
  hip::pytorch::populateElementwisePatterns(patterns, converter);
  hip::pytorch::populateEmbeddingPatterns(patterns, converter);
  hip::pytorch::populateIndexingPatterns(patterns, converter);
  hip::pytorch::populateLayerNormPatterns(patterns, converter);
  hip::pytorch::populateLayoutPatterns(patterns, converter);
  hip::pytorch::populateMatmulPatterns(patterns, converter);
  hip::pytorch::populateOperatorDecompositionPatterns(patterns, converter);
  hip::pytorch::populatePoolingPatterns(patterns, converter);
  hip::pytorch::populateReductionPatterns(patterns, converter);
  hip::pytorch::populateResamplingPatterns(patterns, converter);
  hip::pytorch::populateSortPatterns(patterns, converter);
  hip::pytorch::populateStaticScalarPatterns(patterns, converter);
  hip::pytorch::populateCreationPatterns(patterns, converter);
  hip::pytorch::populateStableMathPatterns(patterns, converter);
  hip::pytorch::populateTensorPatterns(patterns, converter);
}

class ConvertTorchToHipPass
    : public PassWrapper<ConvertTorchToHipPass, OperationPass<ModuleOp>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(ConvertTorchToHipPass)

  StringRef getArgument() const override { return "convert-torch-to-hip"; }
  StringRef getDescription() const override {
    return "Lower a Torch backend-contract module to tensor-mode HIP IR";
  }

  void getDependentDialects(DialectRegistry &registry) const override {
    hip::pytorch::registerTargetDialects(registry);
  }

  void runOnOperation() override {
    if (failed(hip::pytorch::attachSymbolicShapes(getOperation())))
      return signalPassFailure();
    hip::pytorch::refineStaticSliceShapes(getOperation());
    hip::pytorch::foldStaticIndexCoordinates(getOperation());
    auto &context = getContext();
    TypeConverter converter;
    converter.addConversion([](Type type) -> Type {
      if (type.getDialect().getNamespace() ==
          Torch::TorchDialect::getDialectNamespace())
        return {};
      return type;
    });
    converter.addConversion(toBuiltinTensor);
    converter.addConversion([](Torch::IntType type) -> Type {
      return IntegerType::get(type.getContext(), 64);
    });
    converter.addConversion([](Torch::BoolType type) -> Type {
      return IntegerType::get(type.getContext(), 1);
    });
    converter.addConversion(
        [](Type type, SmallVectorImpl<Type> &) -> std::optional<LogicalResult> {
          if (isa<Torch::NoneType, Torch::DeviceType, Torch::StringType>(type))
            return success();
          return std::nullopt;
        });
    converter.addConversion([](Torch::FloatType type) -> Type {
      return Float64Type::get(type.getContext());
    });
    converter.addConversion(
        [](Value value,
           SmallVectorImpl<Type> &types) -> std::optional<LogicalResult> {
          auto list = dyn_cast<Torch::ListType>(value.getType());
          if (!list)
            return std::nullopt;
          auto construct = value.getDefiningOp<Torch::PrimListConstructOp>();
          if (!construct ||
              !isa<Torch::IntType, Torch::FloatType>(list.getContainedType()))
            return failure();
          Type element = isa<Torch::IntType>(list.getContainedType())
                             ? Type(IntegerType::get(value.getContext(), 64))
                             : Type(Float64Type::get(value.getContext()));
          types.push_back(RankedTensorType::get(
              {static_cast<int64_t>(construct.getElements().size())}, element));
          return success();
        });

    hip::pytorch::addIndexingTypeConversions(converter);
    hip::pytorch::addStaticLayoutTypeConversions(converter);

    ConversionTarget target(context);
    target.addLegalOp<ModuleOp>();
    target.addLegalDialect<arith::ArithDialect, hip::HipDialect,
                           tensor::TensorDialect>();
    target.addIllegalDialect<Torch::TorchDialect>();
    target.addDynamicallyLegalOp<func::FuncOp>([&](func::FuncOp function) {
      return converter.isSignatureLegal(function.getFunctionType()) &&
             converter.isLegal(&function.getBody());
    });
    target.addDynamicallyLegalOp<func::ReturnOp>([&](func::ReturnOp op) {
      return converter.isLegal(op.getOperandTypes());
    });

    RewritePatternSet patterns(&context);
    populateFunctionOpInterfaceTypeConversionPattern<func::FuncOp>(patterns,
                                                                   converter);
    populateReturnOpTypeConversionPattern(patterns, converter);
    populateFrontendPatterns(patterns, converter);
    // The proofs read the shape symbols of the entry arguments; the argument
    // attributes are dropped when the conversion is done.
    hip::pytorch::SymbolicShapeScope symbolicShapes;
    FrozenRewritePatternSet frozen(std::move(patterns));
    LogicalResult converted =
        applyFullConversion(getOperation(), target, frozen);
    if (failed(converted))
      hip::markUnsupportedOps(getOperation(), target, frozen);
    getOperation().walk([](func::FuncOp func) {
      for (unsigned index : llvm::seq(func.getNumArguments()))
        func.removeArgAttr(index, hip::pytorch::kSymbolicShapeArgAttr);
    });
    if (failed(converted))
      signalPassFailure();
  }
};

} // namespace

std::unique_ptr<Pass> hip::pytorch::createConvertTorchToHipPass() {
  return std::make_unique<ConvertTorchToHipPass>();
}

void hip::pytorch::registerConvertTorchToHipPass() {
  PassRegistration<ConvertTorchToHipPass>();
}

std::string hip::pytorch::buildTorchCapabilityDocument() {
  DialectRegistry registry;
  registerSourceDialects(registry);
  MLIRContext context(registry);
  context.getOrLoadDialect<Torch::TorchDialect>();
  TypeConverter converter;
  RewritePatternSet patterns(&context);
  populateFrontendPatterns(patterns, converter);
  std::set<std::string> names;
  std::set<std::string> structuralNames;
  for (const auto &pattern : patterns.getNativePatterns()) {
    auto root = pattern->getRootKind();
    if (!root)
      continue;
    auto name = root->getStringRef();
    if (!name.consume_front("torch."))
      continue;
    if (name.starts_with("constant.") || name.starts_with("prim.") ||
        name == "vtensor.literal")
      structuralNames.insert(name.str());
    else if (name != "operator")
      names.insert(name.str());
  }
  llvm::json::Array lowered;
  for (const auto &name : names)
    lowered.push_back(name);
  llvm::json::Array structural;
  for (const auto &name : structuralNames)
    structural.push_back(name);
  llvm::json::Array operators;
  for (llvm::StringRef name : hip::pytorch::getLoweredTorchOperators())
    operators.push_back(name);
  llvm::json::Array keepWhole;
  // These stay whole so the importer does not decompose them into ops this
  // frontend would then need to lower one by one: attention, and the norms
  // whose decomposition needs FP64 sums and divisions with no kernel here. The
  // norms are the native forms, which the lowering patterns match.
  for (llvm::StringRef name :
       {"aten.scaled_dot_product_attention", "aten.native_layer_norm",
        "aten.native_group_norm"})
    keepWhole.push_back(name);
  // "dynamic" is additive: it says the shaped run calls accept graphs with
  // symbolic sizes, so the schema version is unchanged.
  llvm::json::Object document{{"schema", 3},
                              {"dynamic", true},
                              {"lowered", std::move(lowered)},
                              {"keep_whole", std::move(keepWhole)},
                              {"operators", std::move(operators)},
                              {"structural", std::move(structural)}};
  std::string text;
  llvm::raw_string_ostream os(text);
  os << llvm::json::Value(std::move(document));
  return text;
}
