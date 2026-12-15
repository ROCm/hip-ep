#pragma once

#include "hip/Dialect/IR/HipDialect.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/PatternMatch.h"
#include "src/Dialect/xir/ir/xir_ops.hpp"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringSet.h"

namespace mlir::hip {

struct ConversionState {
  unsigned nextName = 0;
  llvm::StringSet<> names;
};

void populateXirCanonicalizationPatterns(mlir::RewritePatternSet &patterns,
                                        ConversionState &state);
void populateXirLayoutReusePatterns(mlir::RewritePatternSet &patterns);

class XIRConversionPattern : public mlir::RewritePattern {
public:
  XIRConversionPattern(llvm::StringRef operation, mlir::MLIRContext *context,
                       ConversionState &state)
      : RewritePattern(operation, 1, context), state(state) {}
  mlir::LogicalResult
  matchAndRewrite(mlir::Operation *operation,
                  mlir::PatternRewriter &rewriter) const final;

protected:
  virtual mlir::LogicalResult
  convert(mlir::Operation *operation,
          mlir::PatternRewriter &rewriter) const = 0;
  ConversionState &state;
};

mlir::LogicalResult checkTensor(mlir::Operation *owner, mlir::Type type);
mlir::LogicalResult checkAttributes(mlir::Operation *operation,
                                    llvm::ArrayRef<llvm::StringRef> supported);
mlir::FailureOr<llvm::SmallVector<int64_t>>
getArray(mlir::Operation *operation, llvm::StringRef name, size_t size);
mlir::LogicalResult validateHipOperation(mlir::Operation *operation);
void propagateTransposeResultNames(mlir::Value input, mlir::Operation *output,
                                   llvm::ArrayRef<int32_t> permutations);

class XIRBuilder {
public:
  XIRBuilder(mlir::Operation *operation, mlir::PatternRewriter &builder,
             ConversionState &state)
      : source(operation->getParentOfType<mlir::func::FuncOp>()),
        builder(builder), state(state) {}

  mlir::Operation *create(llvm::StringRef name, mlir::Type type,
                          mlir::ValueRange operands,
                          llvm::ArrayRef<mlir::NamedAttribute> attributes,
                          mlir::Location location);
  mlir::Value transpose(mlir::Value input, llvm::ArrayRef<int32_t> permutations,
                        mlir::Location location);
  mlir::FailureOr<mlir::Value> convertConv(mlir::Operation *operation,
                                           mlir::ValueRange inputs,
                                           mlir::RankedTensorType resultType);
  mlir::FailureOr<mlir::Value> convertBinary(mlir::Operation *operation,
                                             mlir::ValueRange inputs,
                                             mlir::RankedTensorType resultType);
  mlir::FailureOr<mlir::Value> convertActivation(mlir::Operation *operation,
                                              mlir::ValueRange inputs,
                                              mlir::RankedTensorType resultType);
  mlir::FailureOr<mlir::Value> convertMatmul(mlir::Operation *operation,
                                          mlir::ValueRange inputs,
                                          mlir::RankedTensorType resultType);
  mlir::FailureOr<mlir::Value> convertInstanceNorm(mlir::Operation *operation,
                                                mlir::ValueRange inputs,
                                                mlir::RankedTensorType resultType);
  mlir::FailureOr<mlir::Value> convertLayerNorm(mlir::Operation *operation,
                                             mlir::ValueRange inputs,
                                             mlir::RankedTensorType resultType);
  mlir::FailureOr<mlir::Value> convertPad(mlir::Operation *operation,
                                       mlir::ValueRange inputs,
                                       mlir::RankedTensorType resultType);
  mlir::FailureOr<mlir::Value> convertL2RmsNorm(mlir::Operation *operation,
                                             mlir::ValueRange inputs,
                                             mlir::RankedTensorType resultType);
  mlir::FailureOr<mlir::Value> convertQuantizedL2(mlir::Operation *operation,
                                               mlir::ValueRange inputs,
                                               mlir::RankedTensorType resultType);
  mlir::FailureOr<mlir::Value> convertReduction(mlir::Operation *operation,
                                       mlir::ValueRange inputs,
                                       mlir::RankedTensorType resultType);
  mlir::FailureOr<mlir::Value> convertPool(mlir::Operation *operation,
                                        mlir::ValueRange inputs,
                                        mlir::RankedTensorType resultType);
  mlir::FailureOr<mlir::Value> convertResize(mlir::Operation *operation,
                                          mlir::ValueRange inputs,
                                          mlir::RankedTensorType resultType);
  mlir::FailureOr<mlir::Value>
  convertQuantization(mlir::Operation *operation, mlir::ValueRange inputs,
                      mlir::RankedTensorType resultType);
  mlir::FailureOr<mlir::Value>
  convertTranspose(mlir::Operation *operation, mlir::ValueRange inputs,
                   mlir::RankedTensorType resultType);
  mlir::FailureOr<mlir::Value> convertConcat(mlir::Operation *operation,
                                             mlir::ValueRange inputs,
                                             mlir::RankedTensorType resultType);

private:
  mlir::func::FuncOp source;
  mlir::PatternRewriter &builder;
  ConversionState &state;
};

using ConversionMethod = mlir::FailureOr<mlir::Value> (XIRBuilder::*)(
    mlir::Operation *, mlir::ValueRange, mlir::RankedTensorType);
mlir::LogicalResult rewriteHipOperation(mlir::Operation *operation,
                                        mlir::PatternRewriter &rewriter,
                                        ConversionState &state,
                                        ConversionMethod convert);

void populateConstantConversionPatterns(mlir::RewritePatternSet &patterns,
                                        ConversionState &state);
void populateConvConversionPatterns(mlir::RewritePatternSet &patterns,
                                    ConversionState &state);
void populatePoolConversionPatterns(mlir::RewritePatternSet &patterns,
                                    ConversionState &state);
void populateResizeConversionPatterns(mlir::RewritePatternSet &patterns,
                                      ConversionState &state);
void populateElementwiseConversionPatterns(mlir::RewritePatternSet &patterns,
                                           ConversionState &state);
void populateActivationConversionPatterns(mlir::RewritePatternSet &patterns,
                                          ConversionState &state);
void populateMatmulConversionPatterns(mlir::RewritePatternSet &patterns,
                                      ConversionState &state);
void populateNormalizationConversionPatterns(mlir::RewritePatternSet &patterns,
                                             ConversionState &state);
void populatePadConversionPatterns(mlir::RewritePatternSet &patterns,
                                   ConversionState &state);
void populateReductionConversionPatterns(mlir::RewritePatternSet &patterns,
                                         ConversionState &state);
void populateShapeConversionPatterns(mlir::RewritePatternSet &patterns,
                                     ConversionState &state);
void populateQdqConversionPatterns(mlir::RewritePatternSet &patterns,
                                   ConversionState &state);
void populateTransposeConversionPatterns(mlir::RewritePatternSet &patterns,
                                         ConversionState &state);
void populateConcatConversionPatterns(mlir::RewritePatternSet &patterns,
                                      ConversionState &state);

}
