/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#ifndef HIP_FRONTEND_PYTORCH_PASSES_H
#define HIP_FRONTEND_PYTORCH_PASSES_H

#include <memory>
#include <string>

namespace mlir {
class Pass;
}

namespace mlir::hip::pytorch {

/// Lower a Torch backend module whose graph functions already take a HIP
/// context. Fail if any operation or type remains outside the target.
std::unique_ptr<Pass> createConvertTorchToHipPass();

/// Describe the registered ATen lowerings and the tested import policy.
std::string buildTorchCapabilityDocument();

} // namespace mlir::hip::pytorch

#endif // HIP_FRONTEND_PYTORCH_PASSES_H
