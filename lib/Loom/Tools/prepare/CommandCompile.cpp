/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// Native command preparation. Schedules, dependency specialization, launch
// arithmetic and transient placement are owned by Loom's command compiler.
//
// hip-loom-prepare builds one linked packed-projection command root through
// the public loomc command-product API with issue scalars, so the projection
// row count M stays open until launch. It writes:
//
//   prepared.json    bindings, parameters and the device units of the root
//   unit-N.loom      kernel request source of executable requirement N
//   dispatches.json  per-dispatch unit, grid slot and argument sources
//   launch.json      host issue functions (launch counts, then scalar kernel
//                    arguments) for HIP-EP's host launch translator
//
// GPU code generation happens afterwards, with loom-compile on each unit.

#include "DispatchBindings.h"
#include "HostLaunchExport.h"
#include "loom/ir/module.h"
#include "loom/ops/func/ops.h"
#include "loomc/interop.h"
#include "loomc/loomc.h"
#include "loomc/target/amdgpu.h"
#include "loomc/target/cmd.h"

#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

void require(bool condition, const std::string &message) {
  if (!condition)
    throw std::runtime_error(message);
}

std::string toString(loomc_string_view_t view) {
  return view.data ? std::string(view.data, view.size) : std::string();
}

// Throws with the status message and every diagnostic in |result|.
void check(loomc_status_t status, const loomc_result_t *result = nullptr) {
  std::ostringstream message;
  bool failed = !loomc_status_is_ok(status);
  if (failed) {
    char text[4096] = {0};
    loomc_host_size_t length = 0;
    loomc_status_format(status, sizeof(text), text, &length);
    message << text;
  }
  loomc_status_free(status);
  if (result && !loomc_result_succeeded(result)) {
    failed = true;
    for (loomc_host_size_t i = 0; i < loomc_result_diagnostic_count(result);
         ++i) {
      const auto *diagnostic = loomc_result_diagnostic_at(result, i);
      message << '\n'
              << toString(diagnostic->code) << ": "
              << toString(diagnostic->message);
    }
  }
  if (failed)
    throw std::runtime_error(message.str());
}

std::string readFile(const fs::path &path) {
  std::ifstream file(path, std::ios::binary);
  require(bool(file), "cannot open " + path.string());
  return std::string(std::istreambuf_iterator<char>(file), {});
}

void writeFile(const fs::path &path, const void *data, size_t length) {
  std::ofstream file(path, std::ios::binary);
  file.write(static_cast<const char *>(data), std::streamsize(length));
  file.close();
  require(bool(file), "cannot write " + path.string());
}

// Owning wrapper for one loomc handle.
template <typename T, void (*Release)(T *)> struct Handle {
  T *value = nullptr;
  Handle() = default;
  Handle(const Handle &) = delete;
  Handle &operator=(const Handle &) = delete;
  ~Handle() {
    if (value)
      Release(value);
  }
};
using Context = Handle<loomc_context_t, loomc_context_release>;
using Workspace = Handle<loomc_workspace_t, loomc_workspace_release>;
using Source = Handle<loomc_source_t, loomc_source_release>;
using Module = Handle<loomc_module_t, loomc_module_release>;
using Result = Handle<loomc_result_t, loomc_result_release>;
using Product = Handle<loomc_product_t, loomc_product_release>;
using Environment =
    Handle<loomc_target_environment_t, loomc_target_environment_release>;
using Profile = Handle<loomc_target_profile_t, loomc_target_profile_release>;

// Kernel requests published while the command product is built. Each request
// carries the closed source of one executable requirement.
struct RequestList {
  std::vector<loomc_request_t *> values;
  RequestList() = default;
  RequestList(const RequestList &) = delete;
  RequestList &operator=(const RequestList &) = delete;
  ~RequestList() {
    for (auto *request : values)
      loomc_request_release(request);
  }
  static loomc_status_t accept(void *data, loomc_request_t *request) {
    static_cast<RequestList *>(data)->values.push_back(request);
    return loomc_ok_status();
  }
};

struct Options {
  fs::path input;
  std::string root;
  fs::path output;
  fs::path configFile;
  std::string target;
};

// Compiler handles shared by the preparation steps. Members are released in
// reverse declaration order, so the context outlives the workspace.
struct Compiler {
  Environment environment;
  Profile profile;
  Context context;
  Workspace workspace;
  std::string config;
};

void createCompiler(Compiler &compiler, const Options &options) {
  const auto allocator = loomc_allocator_system();
  loomc_context_target_options_t targetOptions{};
  targetOptions.type = LOOMC_STRUCTURE_TYPE_CONTEXT_TARGET_OPTIONS;
  targetOptions.structure_size = sizeof(targetOptions);
  loomc_context_options_t contextOptions{};
  contextOptions.type = LOOMC_STRUCTURE_TYPE_CONTEXT_OPTIONS;
  contextOptions.structure_size = sizeof(contextOptions);
  contextOptions.next = &targetOptions;
  if (!options.target.empty()) {
    check(loomc_target_environment_create_amdgpu(allocator,
                                                 &compiler.environment.value));
    targetOptions.target_environment = compiler.environment.value;
    loomc_amdgpu_profile_options_t profileOptions{};
    profileOptions.type = LOOMC_STRUCTURE_TYPE_AMDGPU_PROFILE_OPTIONS;
    profileOptions.structure_size = sizeof(profileOptions);
    profileOptions.identifier = loomc_make_cstring_view("hip-loom-prepare");
    profileOptions.identity.target =
        loomc_make_cstring_view(options.target.c_str());
    check(loomc_target_profile_create_amdgpu(compiler.environment.value,
                                             &profileOptions, allocator,
                                             &compiler.profile.value));
  }
  check(loomc_context_create(options.target.empty() ? nullptr : &contextOptions,
                             allocator, &compiler.context.value));
  check(loomc_workspace_create(nullptr, allocator, &compiler.workspace.value));
  if (!options.configFile.empty())
    compiler.config = readFile(options.configFile);
}

// Parses |bytes| as a module in |format|; |identifier| names it in locations.
void loadModule(Compiler &compiler, loomc_source_format_t format,
                const std::string &identifier, loomc_byte_span_t bytes,
                Module &module) {
  const auto allocator = loomc_allocator_system();
  loomc_source_options_t sourceOptions{};
  sourceOptions.type = LOOMC_STRUCTURE_TYPE_SOURCE_OPTIONS;
  sourceOptions.structure_size = sizeof(sourceOptions);
  sourceOptions.format = format;
  sourceOptions.identifier = loomc_make_cstring_view(identifier.c_str());
  sourceOptions.contents = bytes;
  sourceOptions.storage = LOOMC_SOURCE_STORAGE_COPY;
  Source source;
  check(loomc_source_create(&sourceOptions, allocator, &source.value));
  Result result;
  check(loomc_module_deserialize_from_source(
            compiler.context.value, compiler.workspace.value, source.value,
            nullptr, allocator, &module.value, &result.value),
        result.value);
}

std::vector<uint8_t> artifactBytes(const loomc_artifact_t &artifact) {
  const auto allocator = loomc_allocator_system();
  loomc_byte_span_t bytes = loomc_byte_span_empty();
  check(loomc_byte_sequence_clone(artifact.contents, allocator, &bytes));
  std::vector<uint8_t> copy(bytes.data, bytes.data + bytes.data_length);
  loomc_allocator_free(allocator, const_cast<uint8_t *>(bytes.data));
  return copy;
}

struct PreparedRoot {
  Product product;
  RequestList requests;
  std::vector<uint8_t> command;
  std::vector<uint8_t> issue;
  // Root-local executable requirements, in command executable order: their
  // product requirement ordinals and kernel symbols.
  std::vector<loomc_requirement_ordinal_t> entryOrdinals;
  std::vector<std::string> entrySymbols;
};

// Builds the command program for |options.root| with M left open until issue.
void buildCommand(Compiler &compiler, const Options &options,
                  PreparedRoot &prepared) {
  const auto allocator = loomc_allocator_system();
  const std::string text = readFile(options.input);
  // Command locations use the file name, so builds from different
  // directories produce identical products.
  Module module;
  loadModule(compiler, LOOMC_SOURCE_FORMAT_TEXT,
             options.input.filename().string(),
             loomc_make_byte_span(const_cast<char *>(text.data()), text.size()),
             module);
  const auto root = loomc_make_cstring_view(options.root.c_str());
  loomc_cmd_program_module_options_t commandOptions{};
  commandOptions.type = LOOMC_STRUCTURE_TYPE_CMD_PROGRAM_MODULE_OPTIONS;
  commandOptions.structure_size = sizeof(commandOptions);
  commandOptions.provider_name = loomc_make_cstring_view("hip-loom-prepare");
  commandOptions.root_symbols = &root;
  commandOptions.root_symbol_count = 1;
  commandOptions.flags = LOOMC_CMD_PROGRAM_PRODUCT_FLAG_ISSUE_SCALARS;
  commandOptions.config.json_object =
      loomc_make_string_view(compiler.config.data(), compiler.config.size());
  commandOptions.target_profile = compiler.profile.value;
  commandOptions.request_sink.publish = RequestList::accept;
  commandOptions.request_sink.user_data = &prepared.requests;
  Result result;
  check(loomc_cmd_program_product_build_module(
            compiler.workspace.value, module.value, &commandOptions, allocator,
            &prepared.product.value, &result.value),
        result.value);
  require(loomc_cmd_program_product_program_count(prepared.product.value) == 1,
          "expected one command program");
  loomc_cmd_program_t program{};
  require(
      loomc_cmd_program_product_program_at(prepared.product.value, 0, &program),
      "missing command program");
  prepared.command = artifactBytes(program.artifact);
  for (loomc_host_size_t i = 0; i < program.entry_requirement_count; ++i) {
    loomc_cmd_entry_requirement_t requirement{};
    require(loomc_cmd_program_product_entry_requirement_at(
                prepared.product.value, program.entry_requirement_ordinals[i],
                &requirement),
            "missing entry requirement");
    prepared.entryOrdinals.push_back(program.entry_requirement_ordinals[i]);
    prepared.entrySymbols.push_back(toString(requirement.symbol));
  }
  loomc_artifact_t issue{};
  require(loomc_cmd_program_product_issue_artifact_at(prepared.product.value, 0,
                                                      &issue),
          "packed projection needs a host issue function for M");
  prepared.issue = artifactBytes(issue);
}

// Returns the published request bound to product requirement |ordinal|.
loomc_request_t *findRequest(const RequestList &requests,
                             loomc_requirement_ordinal_t ordinal) {
  loomc_request_t *found = nullptr;
  for (auto *request : requests.values) {
    for (loomc_host_size_t i = 0; i < loomc_request_binding_count(request);
         ++i) {
      loomc_request_binding_t binding{};
      if (!loomc_request_binding_at(request, i, &binding) ||
          binding.requirement_ordinal != ordinal)
        continue;
      require(found == nullptr || found == request,
              "several requests bind one executable requirement");
      found = request;
    }
  }
  require(found != nullptr,
          "no kernel request binds an executable requirement");
  return found;
}

// Writes each executable requirement's request source as text Loom.
void writeUnits(Compiler &compiler, const PreparedRoot &prepared,
                const fs::path &output) {
  const auto allocator = loomc_allocator_system();
  for (size_t i = 0; i < prepared.entrySymbols.size(); ++i) {
    auto *request = findRequest(prepared.requests, prepared.entryOrdinals[i]);
    Module module;
    Result result;
    check(loomc_module_deserialize_from_source(
              compiler.context.value, compiler.workspace.value,
              loomc_request_source(request), nullptr, allocator, &module.value,
              &result.value),
          result.value);
    Source text;
    check(loomc_module_print_text_to_source(module.value, nullptr, allocator,
                                            &text.value));
    const auto contents = loomc_source_contents(text.value);
    writeFile(output / ("unit-" + std::to_string(i) + ".loom"), contents.data,
              contents.data_length);
  }
}

// Exports launch_counts, then arguments, then the exact kernel arguments as
// one host function and returns its input count.
size_t writeHostLaunch(Compiler &compiler, const PreparedRoot &prepared,
                       const std::vector<int64_t> &constants,
                       const fs::path &output) {
  Module module;
  loadModule(compiler, LOOMC_SOURCE_FORMAT_BYTECODE, "issue.loombc",
             loomc_make_byte_span(const_cast<uint8_t *>(prepared.issue.data()),
                                  prepared.issue.size()),
             module);
  loomc_module_interop_view_t view{};
  Result result;
  check(loomc_module_get_interop_view(module.value, loomc_allocator_system(),
                                      &view, &result.value),
        result.value);
  const loom_module_t *native = view.module;
  std::vector<loom_op_t *> functions;
  for (const char *name : {"launch_counts", "arguments"}) {
    const auto nameId =
        loom_module_lookup_string(native, iree_make_cstring_view(name));
    if (nameId == LOOM_STRING_ID_INVALID)
      continue;
    const auto symbolId = loom_module_find_symbol(native, nameId);
    if (symbolId == LOOM_SYMBOL_ID_INVALID)
      continue;
    functions.push_back(native->symbols.entries[symbolId].defining_op);
  }
  require(!functions.empty(), "host issue module has no functions");
  uint16_t inputCount = 0;
  loom_func_like_arg_ids(
      loom_func_like_cast(const_cast<loom_module_t *>(native),
                          functions.front()),
      &inputCount);
  const auto text = exportHostLaunch(native, functions, constants);
  writeFile(output / "launch.json", text.data(), text.size());
  return inputCount;
}

void writeDescriptor(const Options &options, const PreparedRoot &prepared,
                     const CommandSummary &command, size_t constantCount,
                     size_t hostInputCount, const fs::path &output) {
  std::ostringstream out;
  out << "{\"schema_version\":2,\"root\":\"" << options.root
      << "\",\"host_launch\":\"launch.json\""
      << ",\"transient_bytes\":" << command.transientBytes
      << ",\"launch_tuple_count\":" << command.launchTupleCount
      << ",\"host_scalar_count\":" << command.issueValueCount + constantCount
      << ",\"host_argument_count\":" << hostInputCount
      << ",\"fixed_buffer_count\":" << command.fixedBufferCount
      << ",\"rebindable_binding_count\":" << command.rebindableBindingCount
      << ",\"external_source_bindings\":[";
  for (size_t i = 0; i < command.externalSourceBindings.size(); ++i)
    out << (i ? "," : "") << command.externalSourceBindings[i];
  out << "],\"parameter_roots\":[";
  for (size_t i = 0; i < command.parameterRoots.size(); ++i) {
    const auto &root = command.parameterRoots[i];
    out << (i ? "," : "") << "{\"source_binding\":" << root.sourceBinding
        << ",\"fixed_buffer\":" << root.fixedBuffer
        << ",\"bytes\":" << root.bytes << ",\"alignment\":" << root.alignment
        << '}';
  }
  out << "],\"parameters\":[";
  for (size_t i = 0; i < command.parameters.size(); ++i) {
    const auto &parameter = command.parameters[i];
    out << (i ? "," : "") << "{\"key\":\"" << parameter.key
        << "\",\"fixed_buffer\":" << parameter.fixedBuffer
        << ",\"offset\":" << parameter.offset
        << ",\"bytes\":" << parameter.bytes << '}';
  }
  // Dispatches name root-local executables, and units follow that order.
  out << "],\"dependency_units\":[";
  for (size_t i = 0; i < prepared.entrySymbols.size(); ++i)
    out << (i ? "," : "") << i;
  out << "],\"units\":[";
  for (size_t i = 0; i < prepared.entrySymbols.size(); ++i)
    out << (i ? "," : "") << "{\"source\":\"unit-" << i << ".loom\",\"root\":\""
        << prepared.entrySymbols[i] << "\"}";
  out << "]}\n";
  const auto text = out.str();
  writeFile(output / "prepared.json", text.data(), text.size());
}

void prepare(const Options &options) {
  require(!fs::exists(options.output), "refusing to overwrite command output");
  Compiler compiler;
  createCompiler(compiler, options);
  PreparedRoot prepared;
  buildCommand(compiler, options, prepared);
  const auto command = summarizeCommand(prepared.command);
  require(command.executableCount == prepared.entrySymbols.size(),
          "command executables do not match its entry requirements");
  fs::create_directories(options.output);
  writeUnits(compiler, prepared, options.output);
  const auto dispatches = writeDispatchBindings(prepared.command);
  writeFile(options.output / "dispatches.json", dispatches.json.data(),
            dispatches.json.size());
  const size_t hostInputCount =
      writeHostLaunch(compiler, prepared, dispatches.constants, options.output);
  // Publish the descriptor only after every other product is written.
  writeDescriptor(options, prepared, command, dispatches.constants.size(),
                  hostInputCount, options.output);
}

} // namespace

int main(int argc, char **argv) {
  Options options;
  std::vector<std::string> positional;
  for (int i = 1; i < argc; ++i) {
    const std::string argument = argv[i];
    if (argument.rfind("--target=", 0) == 0) {
      options.target = argument.substr(9);
    } else if (argument.rfind("--", 0) == 0) {
      std::cerr << "unexpected argument: " << argument << '\n';
      return 2;
    } else {
      positional.push_back(argument);
    }
  }
  if (positional.size() < 3 || positional.size() > 4) {
    std::cerr << "usage: hip-loom-prepare LINKED.loom ROOT NEW-DIRECTORY "
                 "[CONFIG.json] [--target=gfx1151]\n"
                 "Builds the command program for ROOT with the row count open "
                 "until launch. Writes prepared.json, unit-N.loom, "
                 "dispatches.json and launch.json to NEW-DIRECTORY, which "
                 "must not exist. CONFIG.json holds config bindings.\n";
    return 2;
  }
  options.input = positional[0];
  options.root = positional[1];
  options.output = positional[2];
  if (positional.size() == 4)
    options.configFile = positional[3];
  try {
    prepare(options);
  } catch (const std::exception &error) {
    std::cerr << options.input.string() << ": " << error.what() << '\n';
    return 1;
  }
  return 0;
}
