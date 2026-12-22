/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// The operator registry: which provider owns an operation.

#include "OperatorProvider.h"

#include "mlir/IR/Operation.h"
#include "llvm/Support/ErrorHandling.h"

namespace mlir::hip::loom {

OperatorProvider::~OperatorProvider() = default;

void OperatorRegistry::add(std::unique_ptr<OperatorProvider> provider) {
  for (StringRef name : provider->getOperationNames())
    for (const auto &existing : providers)
      for (StringRef owned : existing->getOperationNames())
        if (owned == name)
          llvm::report_fatal_error(llvm::Twine("Loom operators ") +
                                   existing->getName() + " and " +
                                   provider->getName() + " both own " + name);
  providers.push_back(std::move(provider));
}

const OperatorProvider *OperatorRegistry::getOwner(Operation *op) const {
  StringRef name = op->getName().getStringRef();
  for (const auto &provider : providers)
    for (StringRef owned : provider->getOperationNames())
      if (owned == name)
        return provider.get();
  return nullptr;
}

} // namespace mlir::hip::loom
