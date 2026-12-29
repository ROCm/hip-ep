/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// Unpacks one gzip member (RFC 1952, RFC 1951). The shipped problem-cache
// tables are embedded gzipped: they are repetitive text and shrink about
// twelvefold. The build has no zlib (LLVM is configured without it), and one
// small read per process does not need a fast one.

#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace mlir::hip {

// False, with \p error set and \p output empty, when \p data is not a single
// complete gzip member, when its CRC-32 or length does not match, or when it
// unpacks to more than \p maxOutput bytes.
bool gunzip(const uint8_t *data, size_t size, size_t maxOutput,
            std::vector<uint8_t> &output, std::string &error);

} // namespace mlir::hip
