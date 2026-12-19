/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#include "DispatchBindings.h"

#include "iree/base/alignment.h"
#include "iree/base/api.h"
#include "loom/runtime/command/format.h"
#include "loom/runtime/command/program.h"

#include <cstdint>
#include <sstream>
#include <stdexcept>
#include <string>

namespace {

void require(bool value, const std::string &message) {
  if (!value)
    throw std::runtime_error(message);
}

loom_cmd_program_t parse(const std::vector<uint8_t> &artifact) {
  loom_cmd_program_t program{};
  auto status = loom_cmd_program_parse(
      iree_make_const_byte_span(artifact.data(), artifact.size()), &program);
  if (!iree_status_is_ok(status)) {
    iree_status_fprint(stderr, status);
    iree_status_ignore(status);
    throw std::runtime_error("invalid prepared command");
  }
  return program;
}

uint32_t argumentByteLength(loom_cmd_program_argument_kind_t kind) {
  switch (kind) {
  case LOOM_CMD_PROGRAM_ARGUMENT_KIND_BUFFER:
    return LOOM_CMD_PROGRAM_BUFFER_REF_SIZE;
  case LOOM_CMD_PROGRAM_ARGUMENT_KIND_B8:
    return 1;
  case LOOM_CMD_PROGRAM_ARGUMENT_KIND_B16:
    return 2;
  case LOOM_CMD_PROGRAM_ARGUMENT_KIND_B32:
    return 4;
  case LOOM_CMD_PROGRAM_ARGUMENT_KIND_B64:
  case LOOM_CMD_PROGRAM_ARGUMENT_KIND_INDEX:
  case LOOM_CMD_PROGRAM_ARGUMENT_KIND_OFFSET:
    return 8;
  default:
    throw std::runtime_error("unknown command argument kind");
  }
}

// Returns the issue value patched into payload byte |offset|, if any.
bool findIssueValue(const loom_cmd_program_t &program, uint32_t offset,
                    uint32_t &ordinal) {
  for (uint32_t i = 0; i < program.issue_arguments.count; ++i) {
    const auto record = loom_cmd_program_issue_argument_at(&program, i);
    if (record.argument_offset == offset) {
      ordinal = record.value_ordinal;
      return true;
    }
  }
  return false;
}

// Reads the exact scalar stored at |cursor| as a signed value.
int64_t exactScalar(loom_cmd_program_argument_kind_t kind,
                    const uint8_t *cursor) {
  switch (kind) {
  case LOOM_CMD_PROGRAM_ARGUMENT_KIND_B8:
    return int8_t(cursor[0]);
  case LOOM_CMD_PROGRAM_ARGUMENT_KIND_B16:
    return int16_t(iree_unaligned_load_le_u16(cursor));
  case LOOM_CMD_PROGRAM_ARGUMENT_KIND_B32:
    return int32_t(iree_unaligned_load_le_u32(cursor));
  case LOOM_CMD_PROGRAM_ARGUMENT_KIND_B64:
  case LOOM_CMD_PROGRAM_ARGUMENT_KIND_INDEX:
  case LOOM_CMD_PROGRAM_ARGUMENT_KIND_OFFSET:
    return int64_t(iree_unaligned_load_le_u64(cursor));
  default:
    throw std::runtime_error("unsupported packed scalar");
  }
}

} // namespace

CommandSummary summarizeCommand(const std::vector<uint8_t> &artifact) {
  const auto program = parse(artifact);
  const auto &requirements = program.requirements;
  require(requirements.launch_counts.required_byte_length % 12 == 0,
          "launch counts must be XYZ tuples");
  CommandSummary summary;
  summary.transientBytes = requirements.transient.required_byte_length;
  summary.launchTupleCount =
      requirements.launch_counts.required_byte_length / 12;
  summary.issueValueCount = program.issue_value_count;
  summary.fixedBufferCount = requirements.fixed_buffer_count;
  summary.rebindableBindingCount = requirements.rebindable_binding_count;
  summary.executableCount = requirements.executable_count;
  // Source bindings keep signature order; rebindable roots must be dense.
  for (uint32_t source = 0; source < program.launch_bindings.count; ++source) {
    const auto binding = loom_cmd_program_launch_binding_at(&program, source);
    if (binding.role != LOOM_CMD_PROGRAM_BUFFER_ROLE_REBINDABLE)
      continue;
    require(binding.root_index == summary.externalSourceBindings.size(),
            "source external binding indices are not dense");
    summary.externalSourceBindings.push_back(source);
  }
  for (uint32_t i = 0; i < program.parameter_roots.count; ++i) {
    const auto root = loom_cmd_program_parameter_root_at(&program, i);
    CommandSummary::ParameterRoot entry;
    entry.fixedBuffer = root.fixed_buffer_index;
    entry.bytes = root.required_byte_length;
    entry.alignment = root.minimum_alignment;
    bool found = false;
    for (uint32_t source = 0; source < program.launch_bindings.count;
         ++source) {
      const auto binding = loom_cmd_program_launch_binding_at(&program, source);
      if (binding.role == LOOM_CMD_PROGRAM_BUFFER_ROLE_FIXED &&
          binding.root_index == root.fixed_buffer_index) {
        entry.sourceBinding = source;
        found = true;
      }
    }
    require(found, "parameter root has no source binding");
    summary.parameterRoots.push_back(entry);
  }
  for (uint32_t i = 0; i < program.parameters.count; ++i) {
    const auto parameter = loom_cmd_program_parameter_at(&program, i);
    summary.parameters.push_back(
        {std::string(parameter.key.data, parameter.key.size),
         parameter.fixed_buffer_index, parameter.byte_offset,
         parameter.byte_length});
  }
  return summary;
}

DispatchBindings writeDispatchBindings(const std::vector<uint8_t> &artifact) {
  const auto program = parse(artifact);
  const auto &requirements = program.requirements;
  require(requirements.transient.required_byte_length == 0 &&
              requirements.launch_counts.required_byte_length % 12 == 0,
          "packed projection requires host XYZ tuples and no scratch");
  const uint64_t gridWords =
      requirements.launch_counts.required_byte_length / 4;
  const uint64_t constantBase = gridWords + program.issue_value_count;
  DispatchBindings bindings;
  std::ostringstream out;
  out << '[';
  for (uint32_t i = 0; i < program.commands.count; ++i) {
    const auto command = loom_cmd_program_command_at(&program, i);
    require(loom_cmd_program_command_kind_base(command.kind) ==
                LOOM_CMD_PROGRAM_COMMAND_KIND_DISPATCH_INDIRECT_STATIC,
            "expected a host-selected dispatch");
    const auto &dispatch = command.payload.dispatch_indirect;
    const auto grid = loom_cmd_program_buffer_ref_at(
        &program, dispatch.workgroup_count_buffer_ref);
    require(grid.role == LOOM_CMD_PROGRAM_BUFFER_ROLE_REBINDABLE &&
                grid.root_index == requirements.launch_counts.binding_index &&
                grid.byte_offset % 12 == 0 && grid.byte_length == 12 &&
                grid.byte_offset / 4 < gridWords &&
                dispatch.entry_index == dispatch.executable_index,
            "invalid host grid or executable binding");
    const auto schema = loom_cmd_program_entry_schema_at(
        &program, command.argument_schema_index);
    require(schema.entry_index == dispatch.entry_index,
            "dispatch entry schema mismatch");
    if (i)
      out << ',';
    out << "{\"unit\":" << dispatch.executable_index
        << ",\"grid\":" << grid.byte_offset / 4 << ",\"arguments\":[";
    const auto data =
        loom_cmd_program_command_argument_data(&program, &command);
    const uint8_t *cursor = data.data;
    for (uint32_t j = 0; j < schema.argument_count; ++j) {
      if (j)
        out << ',';
      const auto kind =
          loom_cmd_program_entry_schema_kind_at(&program, &schema, j);
      if (kind == LOOM_CMD_PROGRAM_ARGUMENT_KIND_BUFFER) {
        const auto role = iree_unaligned_load_le_u32(
            cursor + LOOM_CMD_PROGRAM_BUFFER_REF_ROLE_OFFSET);
        const auto root = iree_unaligned_load_le_u32(
            cursor + LOOM_CMD_PROGRAM_BUFFER_REF_ROOT_INDEX_OFFSET);
        const auto offset = iree_unaligned_load_le_u64(
            cursor + LOOM_CMD_PROGRAM_BUFFER_REF_BYTE_OFFSET_OFFSET);
        const auto length = iree_unaligned_load_le_u64(
            cursor + LOOM_CMD_PROGRAM_BUFFER_REF_BYTE_LENGTH_OFFSET);
        require(offset == 0 && length != 0, "unsupported packed buffer slice");
        uint32_t source = 0;
        for (; source < program.launch_bindings.count; ++source) {
          const auto binding =
              loom_cmd_program_launch_binding_at(&program, source);
          if (binding.role == role && binding.root_index == root)
            break;
        }
        require(source < program.launch_bindings.count && source < 4,
                "unknown packed buffer binding");
        out << "{\"buffer\":" << source << ",\"bytes\":" << length << '}';
      } else {
        // The runtime passes each scalar from one 32-bit host word, so only
        // scalars that fit it: booleans and bytes (B8), 32-bit words, and
        // index and offset values, which are 32-bit on every target the
        // compiler accepts (it checks the target's index bit width).
        require(kind == LOOM_CMD_PROGRAM_ARGUMENT_KIND_B8 ||
                    kind == LOOM_CMD_PROGRAM_ARGUMENT_KIND_B32 ||
                    kind == LOOM_CMD_PROGRAM_ARGUMENT_KIND_INDEX ||
                    kind == LOOM_CMD_PROGRAM_ARGUMENT_KIND_OFFSET,
                "packed scalar argument " + std::to_string(j) +
                    " is neither 8- nor 32-bit");
        // Scalars reach the kernel as host launch results: issue values
        // follow the grid words, exact constants follow the issue values.
        const auto offset =
            static_cast<uint32_t>(cursor - program.argument_data.data);
        uint32_t ordinal = 0;
        uint64_t result = 0;
        if (findIssueValue(program, offset, ordinal)) {
          result = gridWords + ordinal;
        } else {
          const int64_t value = exactScalar(kind, cursor);
          // The runtime passes every scalar as a 32-bit kernel argument and
          // refuses results above INT32_MAX; reject them here instead.
          require(value >= 0 && value <= INT32_MAX,
                  "exact packed scalar " + std::to_string(value) +
                      " does not fit a 32-bit kernel argument");
          size_t index = 0;
          while (index < bindings.constants.size() &&
                 bindings.constants[index] != value)
            ++index;
          if (index == bindings.constants.size())
            bindings.constants.push_back(value);
          result = constantBase + index;
        }
        out << "{\"result\":" << result << '}';
      }
      cursor += argumentByteLength(kind);
    }
    out << "]}";
  }
  out << "]\n";
  bindings.json = out.str();
  return bindings;
}
