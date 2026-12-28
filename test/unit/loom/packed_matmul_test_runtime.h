/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// Minimal runtime-state functions for tests that compile the packed-matmul
// launcher (lib/Loom/Runtime/packed_matmul.cpp) into the test executable:
// op-state slots in a map, one test stream, and a recorded error flag.
// Include from exactly one translation unit.

#ifndef HIP_TEST_UNIT_RUNTIME_PACKED_MATMUL_TEST_RUNTIME_H
#define HIP_TEST_UNIT_RUNTIME_PACKED_MATMUL_TEST_RUNTIME_H

#include "../../../lib/Runtime/runtime_state_internal.h"

#include <hip/hip_runtime.h>

#include <cstdint>
#include <map>

extern "C" int32_t wrap_packed_matmul(RuntimeState *, int32_t, const void *,
                                      int64_t, void *, void *, void *, void *,
                                      int64_t, int64_t);
extern "C" int8_t hipdnn_ep_op_state_construct_packed_matmul(RuntimeState *,
                                                             int32_t);

namespace packed_test {
inline std::map<int, OpState *> slots;
inline hipStream_t stream = nullptr;
inline int errorFlag = 0;

/// Deletes every op state the launcher created.
inline void releaseSlots() {
  for (auto &[slot, value] : slots)
    if (value)
      value->deletor(value);
  slots.clear();
}
} // namespace packed_test

extern "C" void *hipdnn_ep_op_state_get(RuntimeState *, int slot) {
  auto it = packed_test::slots.find(slot);
  return it == packed_test::slots.end() ? nullptr : it->second;
}
void hipdnn_ep_op_state_set(RuntimeState *, int32_t slot, OpState *value) {
  if (packed_test::slots[slot])
    packed_test::slots[slot]->deletor(packed_test::slots[slot]);
  packed_test::slots[slot] = value;
}
void *hipdnn_ep_state_get_stream(RuntimeState *) { return packed_test::stream; }
int hipdnn_ep_state_set_error_flag(RuntimeState *, int code) {
  packed_test::errorFlag = code;
  return 0;
}

#endif // HIP_TEST_UNIT_RUNTIME_PACKED_MATMUL_TEST_RUNTIME_H
