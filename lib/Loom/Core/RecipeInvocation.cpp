/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#include "RecipeInvocation.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/Endian.h"
#include "llvm/Support/SHA256.h"

using namespace llvm;

namespace mlir::hip::loom {

std::string RecipeInvocation::digest(StringRef packageIdentity,
                                     StringRef target,
                                     ArrayRef<std::string> environment) const {
  SHA256 hash;
  auto number = [&](uint64_t value) {
    uint8_t encoded[8];
    support::endian::write64le(encoded, value);
    hash.update(encoded);
  };
  auto field = [&](StringRef value) {
    number(value.size());
    hash.update(value);
  };
  auto arguments = [&](ArrayRef<RecipeArgument> args) {
    number(args.size());
    for (const auto &arg : args) {
      number(static_cast<uint64_t>(arg.kind));
      field(arg.prefix);
      field(arg.value);
    }
  };

  // V1 uses little-endian 64-bit counts and byte lengths. The version,
  // package identity, target and root precede the ordered link arguments,
  // name-ordered inputs, entry, prepare target, ordered compiler arguments and
  // ordered environment. Paths stay relative to the package or scratch so
  // moving either directory preserves the digest. Package identity covers
  // the contents of package-relative files.
  field("hip-ep-loom-recipe-v1");
  field(packageIdentity);
  field(target);
  field(rootRecipe);
  arguments(linkArguments);
  number(inputs.size());
  for (const auto &[name, bytes] : inputs) {
    field(name);
    field(bytes);
  }
  field(entry);
  field(prepareTarget);
  arguments(compileArguments);
  number(environment.size());
  for (const auto &entry : environment)
    field(entry);
  return toHex(hash.final(), true);
}

} // namespace mlir::hip::loom
