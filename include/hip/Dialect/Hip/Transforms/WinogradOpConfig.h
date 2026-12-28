/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#ifndef HIP_DIALECT_HIP_TRANSFORMS_WINOGRADOPCONFIG_H
#define HIP_DIALECT_HIP_TRANSFORMS_WINOGRADOPCONFIG_H

#include "hip/Dialect/Hip/Transforms/WinogradConfig.h"
#include <llvm/ADT/StringSet.h>
#include <llvm/Support/raw_ostream.h>

namespace mlir::hip {
class WinogradConvOp;

void configureWinogradOp(WinogradConvOp op, int64_t eightWaveWork,
                         bool oddClass, llvm::raw_ostream *log,
                         llvm::StringSet<> &logged);

} // namespace mlir::hip
#endif
