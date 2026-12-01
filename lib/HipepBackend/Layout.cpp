/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "Layout.h"

#include "hip/Frontend/Ggml/GgmlTensor.h"

#include <algorithm>

namespace hipep_backend {
namespace {

hip::ggml::TypeLayout layoutOf(const capture::SplitDescription::Tensor &t) {
  return hip::ggml::typeLayout(t.type).value_or(hip::ggml::TypeLayout{0, 1});
}

/// Whether a row's elements (or blocks) lie one after another.
bool rowIsDense(const capture::SplitDescription::Tensor &t) {
  const hip::ggml::TypeLayout layout = layoutOf(t);
  return t.ne[0] == layout.blockElements ||
         t.nb[0] == static_cast<size_t>(layout.typeSize);
}

/// The bytes of one row's elements one after another.
size_t rowBytesOf(const capture::SplitDescription::Tensor &t) {
  const hip::ggml::TypeLayout layout = layoutOf(t);
  return static_cast<size_t>(std::max<int64_t>(t.ne[0], 0)) *
         static_cast<size_t>(layout.typeSize) /
         std::max<size_t>(static_cast<size_t>(layout.blockElements), 1);
}

} // namespace

bool isDense(const capture::SplitDescription::Tensor &t) {
  if (!rowIsDense(t))
    return false;
  size_t next = rowBytesOf(t);
  for (int d = 1; d < 4; ++d) {
    if (t.ne[d] == 1)
      continue;
    if (t.nb[d] != next)
      return false;
    next *= static_cast<size_t>(std::max<int64_t>(t.ne[d], 0));
  }
  return true;
}

size_t denseBytes(const capture::SplitDescription::Tensor &t) {
  size_t bytes = rowBytesOf(t);
  for (int d = 1; d < 4; ++d)
    bytes *= static_cast<size_t>(std::max<int64_t>(t.ne[d], 0));
  return bytes;
}

std::optional<RowCopy> rowCopy(const capture::SplitDescription::Tensor &t) {
  if (!rowIsDense(t))
    return std::nullopt;
  RowCopy copy;
  copy.rowBytes = rowBytesOf(t);
  copy.rows = t.ne[1];
  // One row steps nowhere; rows nearer than a row's bytes lie over each
  // other.
  copy.pitch = t.ne[1] == 1 ? copy.rowBytes : t.nb[1];
  if (copy.pitch < copy.rowBytes)
    return std::nullopt;
  copy.planes[0] = t.ne[2];
  copy.planes[1] = t.ne[3];
  copy.planeStride[0] = t.nb[2];
  copy.planeStride[1] = t.nb[3];
  return copy;
}

} // namespace hipep_backend
