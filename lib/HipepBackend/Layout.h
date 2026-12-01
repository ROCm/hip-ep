/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// Layout - where a described tensor's elements lie in its memory. The code
// writes each output's elements one after another; a view of other strides (a
// sort's first k indices of each row, which a mixture of experts' router hands
// its experts) is written aside and copied to where its rows lie.

#ifndef HIPEP_BACKEND_LAYOUT_H
#define HIPEP_BACKEND_LAYOUT_H

#include "Graph.h"

#include <cstddef>
#include <cstdint>
#include <optional>

namespace hipep_backend {

/// Whether a tensor's elements lie one after another (ggml_is_contiguous): the
/// stride of a dimension of one element says nothing.
bool isDense(const capture::SplitDescription::Tensor &t);

/// The bytes of a tensor's elements one after another: what the code writes
/// of an output.
size_t denseBytes(const capture::SplitDescription::Tensor &t);

/// How a tensor's elements, one after another, are copied to where they lie:
/// for each plane (i2, i3), at i2 * planeStride[0] + i3 * planeStride[1],
/// `rows` rows of `rowBytes`, each `pitch` bytes after the one before.
struct RowCopy {
  size_t rowBytes = 0;
  size_t pitch = 0;
  int64_t rows = 0;
  int64_t planes[2] = {0, 0};
  size_t planeStride[2] = {0, 0};
};

/// The copy of a tensor whose rows each lie one after another, or none (a
/// transposed view, or rows over each other).
std::optional<RowCopy> rowCopy(const capture::SplitDescription::Tensor &t);

} // namespace hipep_backend

#endif // HIPEP_BACKEND_LAYOUT_H
