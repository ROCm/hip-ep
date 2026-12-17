/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#ifndef HIP_FRONTEND_PYTORCH_PATTERNS_H
#define HIP_FRONTEND_PYTORCH_PATTERNS_H

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/StringRef.h"

namespace mlir {
class ModuleOp;
class RewritePatternSet;
class TypeConverter;
namespace torch::Torch {
class OperatorOp;
} // namespace torch::Torch
} // namespace mlir

namespace mlir::hip::pytorch {

void populateCopyPatterns(RewritePatternSet &patterns,
                          const TypeConverter &converter);
void populateConstantPatterns(RewritePatternSet &patterns,
                              const TypeConverter &converter);
void populateElementwisePatterns(RewritePatternSet &patterns,
                                 const TypeConverter &converter);
void populateStaticScalarPatterns(mlir::RewritePatternSet &,
                                  const mlir::TypeConverter &);
void populateCreationPatterns(RewritePatternSet &, const TypeConverter &);
void populateTensorPatterns(RewritePatternSet &patterns,
                            const TypeConverter &converter);

void populateActivationPatterns(RewritePatternSet &patterns,
                                const TypeConverter &converter);
void populateArithmeticPatterns(RewritePatternSet &patterns,
                                const TypeConverter &converter);
void addIndexingTypeConversions(TypeConverter &converter);
void addStaticLayoutTypeConversions(TypeConverter &converter);
void populateIndexingPatterns(RewritePatternSet &patterns,
                              const TypeConverter &converter);
void refineStaticSliceShapes(ModuleOp module);
void populateLayoutPatterns(RewritePatternSet &patterns,
                            const TypeConverter &converter);
void populateReductionPatterns(RewritePatternSet &patterns,
                               const TypeConverter &converter);

} // namespace mlir::hip::pytorch

#endif // HIP_FRONTEND_PYTORCH_PATTERNS_H
