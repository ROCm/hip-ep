/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#ifndef HIP_FRONTEND_PYTORCH_PATTERNS_H
#define HIP_FRONTEND_PYTORCH_PATTERNS_H

#include "mlir/IR/AffineMap.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/StringRef.h"

#include <cstdint>
#include <string>
#include <vector>

namespace mlir {
class ModuleOp;
namespace func {
class FuncOp;
} // namespace func
class RewritePatternSet;
class TypeConverter;
namespace torch::Torch {
class OperatorOp;
} // namespace torch::Torch
} // namespace mlir

namespace mlir::hip::pytorch {

void populateConvolutionPatterns(RewritePatternSet &patterns,
                                 const TypeConverter &converter);

void populateCopyPatterns(RewritePatternSet &patterns,
                          const TypeConverter &converter);
void populateConstantPatterns(RewritePatternSet &patterns,
                              const TypeConverter &converter);
void populateElementwisePatterns(RewritePatternSet &patterns,
                                 const TypeConverter &converter);
void populateMatmulPatterns(RewritePatternSet &patterns,
                            const TypeConverter &converter);
void populateStaticScalarPatterns(mlir::RewritePatternSet &,
                                  const mlir::TypeConverter &);
void populateCreationPatterns(RewritePatternSet &, const TypeConverter &);
void populateStableMathPatterns(RewritePatternSet &, const TypeConverter &);
void populateTensorPatterns(RewritePatternSet &patterns,
                            const TypeConverter &converter);

void populateEmbeddingPatterns(RewritePatternSet &patterns,
                               const TypeConverter &converter);

void populateActivationPatterns(RewritePatternSet &patterns,
                                const TypeConverter &converter);
void populateSortPatterns(RewritePatternSet &patterns,
                          const TypeConverter &converter);
void populateArithmeticPatterns(RewritePatternSet &patterns,
                                const TypeConverter &converter);
void populateAttentionPatterns(RewritePatternSet &patterns,
                               const TypeConverter &converter);
void addIndexingTypeConversions(TypeConverter &converter);
void addStaticLayoutTypeConversions(TypeConverter &converter);
void populateIndexingPatterns(RewritePatternSet &patterns,
                              const TypeConverter &converter);
void foldStaticIndexCoordinates(ModuleOp module);
void refineStaticSliceShapes(ModuleOp module);

/// Turns torch.export's shape-symbol ops (torch.symbolic_int,
/// torch.bind_symbolic_shape) into the facts the conversion proofs read
/// (TorchShape.h) and erases them. Runtime asserts that hold for every size
/// the export admits are erased too; any other one is an error and the result
/// is failure. Call before convert-torch-to-hip runs its patterns, inside a
/// SymbolicShapeScope.
LogicalResult attachSymbolicShapes(ModuleOp module);

/// The shape symbols of an exported program as the runtime needs them,
/// collected before attachSymbolicShapes erases them. Expressions are in
/// terms of AffineSymbolExpr(i), the i-th entry of `symbols`; a null map means
/// the export recorded no expression for that tensor.
struct SymbolicSignature {
  struct Symbol {
    std::string name;
    int64_t min = 0;
    int64_t max = 0;
  };
  std::vector<Symbol> symbols;
  /// One per function argument from `firstTensorArg` on, and one per result.
  std::vector<AffineMap> inputs;
  std::vector<AffineMap> outputs;
};
SymbolicSignature collectSymbolicSignature(func::FuncOp func,
                                           unsigned firstTensorArg);
void populateLayoutPatterns(RewritePatternSet &patterns,
                            const TypeConverter &converter);
void populatePoolingPatterns(RewritePatternSet &patterns,
                             const TypeConverter &converter);
void populateResamplingPatterns(RewritePatternSet &patterns,
                                const TypeConverter &converter);
void populateReductionPatterns(RewritePatternSet &patterns,
                               const TypeConverter &converter);
void populateLayerNormPatterns(RewritePatternSet &patterns,
                               const TypeConverter &converter);

/// The `torch.operator` names the frontend lowers, as "aten.<op>[.<overload>]"
/// (sorted). The capability document publishes this list.
llvm::ArrayRef<llvm::StringLiteral> getLoweredTorchOperators();

/// True if `op` is the importer's `torch.operator "torch.<name>"` with
/// `numOperands` operands, `numResults` results and no regions. False for a
/// `name` that is not in getLoweredTorchOperators(), so no pattern can lower an
/// operator the capability document omits. Every `torch.operator` pattern
/// starts with this check.
bool matchAtenOperator(torch::Torch::OperatorOp op, llvm::StringRef name,
                       unsigned numOperands, unsigned numResults);

/// Rewrites unregistered composite ATen operators (`torch.operator`) into
/// registered Torch ops that the other patterns lower.
void populateOperatorDecompositionPatterns(RewritePatternSet &patterns,
                                           const TypeConverter &converter);

} // namespace mlir::hip::pytorch

#endif // HIP_FRONTEND_PYTORCH_PATTERNS_H
