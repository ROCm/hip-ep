#pragma once

#include <memory>

namespace mlir {
class Pass;
}

namespace mlir::hip {
std::unique_ptr<mlir::Pass> createConvertHipToXIRPass();
void registerHipToXIRPass();
}
