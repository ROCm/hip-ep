/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#pragma once

#include <cstdint>
#include <string>
#include <vector>

// Resource layout of one serialized packed-projection command program.
struct CommandSummary {
  struct ParameterRoot {
    // Source signature binding supplying the fixed buffer.
    uint32_t sourceBinding = 0;
    uint32_t fixedBuffer = 0;
    uint64_t bytes = 0;
    uint64_t alignment = 0;
  };
  struct Parameter {
    std::string key;
    uint32_t fixedBuffer = 0;
    uint64_t offset = 0;
    uint64_t bytes = 0;
  };
  uint64_t transientBytes = 0;
  // Host-computed XYZ workgroup-count tuples.
  uint64_t launchTupleCount = 0;
  // Scalar kernel arguments computed by the host issue function.
  uint32_t issueValueCount = 0;
  uint32_t fixedBufferCount = 0;
  uint32_t rebindableBindingCount = 0;
  uint32_t executableCount = 0;
  // Source signature ordinals of the rebindable bindings, in root order.
  std::vector<uint32_t> externalSourceBindings;
  std::vector<ParameterRoot> parameterRoots;
  std::vector<Parameter> parameters;
};

// Validates |artifact| and returns its resource layout.
CommandSummary summarizeCommand(const std::vector<uint8_t> &artifact);

// Dispatch bindings of a packed-projection command, as JSON.
struct DispatchBindings {
  std::string json;
  // Exact scalar kernel arguments, in first-use order. The host launch
  // function returns them after the grid words and the issue values.
  std::vector<int64_t> constants;
};

// Exports the static-indirect command subset used by packed matmul: per
// dispatch, its executable, host grid slot and argument sources. Every scalar
// argument refers to a host launch result: an issue value or an exact
// constant. Unsupported commands or operands fail preparation instead of
// being guessed at launch.
DispatchBindings writeDispatchBindings(const std::vector<uint8_t> &artifact);
