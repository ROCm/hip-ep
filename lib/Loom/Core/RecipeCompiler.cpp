/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#include "RecipeCompiler.h"
#include "ToolRunner.h"
#include "Utf8Path.h"
#include "llvm/ADT/SmallString.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/Process.h"
#include "llvm/Support/raw_ostream.h"

#include <optional>

using namespace llvm;
namespace fs = std::filesystem;

namespace mlir::hip::loom {
namespace {
Expected<std::string> readBytes(const fs::path &path) {
  auto buffer = MemoryBuffer::getFile(utf8(path), false, false);
  if (!buffer)
    return createFileError(utf8(path), buffer.getError());
  return (*buffer)->getBuffer().str();
}

Error writeBytes(const fs::path &path, StringRef bytes) {
  std::error_code ec;
  raw_fd_ostream out(utf8(path), ec);
  if (ec)
    return createFileError(utf8(path), ec);
  out << bytes;
  out.close();
  if (out.has_error()) {
    ec = out.error();
    out.clear_error();
    return createFileError(utf8(path), ec);
  }
  return Error::success();
}

void appendArguments(std::vector<std::string> &arguments,
                     ArrayRef<RecipeArgument> recipeArguments,
                     const fs::path &package, const fs::path &scratch,
                     const fs::path &object = {},
                     const fs::path &manifest = {}) {
  for (const auto &argument : recipeArguments) {
    switch (argument.kind) {
    case RecipeArgument::Kind::Literal:
      arguments.push_back(argument.prefix + argument.value);
      break;
    case RecipeArgument::Kind::PackagePath:
      arguments.push_back(argument.prefix +
                          utf8(package / pathFromUtf8(argument.value)));
      break;
    case RecipeArgument::Kind::ScratchPath:
      arguments.push_back(argument.prefix +
                          utf8(scratch / pathFromUtf8(argument.value)));
      break;
    case RecipeArgument::Kind::UnitObject:
      arguments.push_back(argument.prefix + utf8(object));
      break;
    case RecipeArgument::Kind::UnitManifest:
      arguments.push_back(argument.prefix + utf8(manifest));
      break;
    }
  }
}
} // namespace

std::vector<std::string> recipeEnvironment() {
  std::vector<std::string> environment{"LC_ALL=C"};
#ifdef _WIN32
  for (const char *name : {"SystemRoot", "SystemDrive", "WINDIR"})
    if (auto value = sys::Process::GetEnv(name))
      environment.push_back(std::string(name) + "=" + *value);
#endif
  return environment;
}

RecipeCompiler::RecipeCompiler(fs::path package, RecipeInvocation invocation,
                               std::vector<std::string> environment)
    : package(std::move(package)), invocation(std::move(invocation)),
      environment(std::move(environment)) {}

RecipeCompiler::~RecipeCompiler() {
  if (!scratch.empty())
    sys::fs::remove_directories(utf8(scratch));
}

Error RecipeCompiler::run(StringRef tool, const fs::path &log,
                          std::vector<std::string> arguments) const {
  return runCompilerTool(package, log, tool, std::move(arguments), 600,
                         environment);
}

Expected<size_t> RecipeCompiler::prepare(function_ref<bool()> shouldRun) {
  SmallString<128> name;
  if (auto ec = sys::fs::createUniqueDirectory("hip-loom-recipe", name))
    return createFileError("creating compiler scratch", ec);
  scratch = pathFromUtf8(name);
#ifdef _WIN32
  environment.push_back("TMP=" + utf8(scratch));
  environment.push_back("TEMP=" + utf8(scratch));
  environment.push_back("PATH=" + utf8(package / "bin"));
#else
  environment.push_back("TMPDIR=" + utf8(scratch));
  environment.push_back("LD_LIBRARY_PATH=" + utf8(package / "bin"));
#endif
  for (const auto &[file, bytes] : invocation.inputs)
    if (auto error = writeBytes(scratch / pathFromUtf8(file), bytes))
      return error;

  auto linked = scratch / "linked.loom";
  auto bundle = scratch / "bundle";
  auto log = scratch / "tool.stderr";
  std::vector<std::string> linkArguments{
      utf8(package / pathFromUtf8(invocation.rootRecipe))};
  appendArguments(linkArguments, invocation.linkArguments, package, scratch);
  if (!shouldRun())
    return createStringError("Loom compilation cancelled");
  if (auto error = run("loom-link", log, std::move(linkArguments)))
    return error;
  if (!shouldRun())
    return createStringError("Loom compilation cancelled");
  if (auto error = run("hip-loom-prepare", log,
                       {utf8(linked), invocation.entry, utf8(bundle),
                        "--target=" + invocation.prepareTarget}))
    return error;

  auto preparedBytes = readBytes(bundle / "prepared.json");
  if (!preparedBytes)
    return preparedBytes.takeError();
  auto prepared = json::parse(*preparedBytes);
  if (!prepared)
    return prepared.takeError();
  const auto *plan = prepared->getAsObject();
  const auto *sources = plan ? plan->getArray("units") : nullptr;
  if (!sources)
    return createStringError("missing prepared units");
  for (const auto &source : *sources) {
    const auto *object = source.getAsObject();
    auto file = object ? object->getString("source") : std::nullopt;
    if (!file || file->empty())
      return createStringError("missing prepared unit source");
    auto path = pathFromUtf8(*file);
    if (path.filename() != path || path.extension() != ".loom")
      return createStringError("invalid prepared unit source");
    auto stem = "compiled-" + std::to_string(units.size());
    units.push_back(
        {bundle / path, bundle / (stem + ".hsaco"), bundle / (stem + ".json")});
  }
  return units.size();
}

Error RecipeCompiler::compileUnit(size_t index) {
  const auto &unit = units[index];
  std::vector<std::string> arguments{utf8(unit.source)};
  appendArguments(arguments, invocation.compileArguments, package, scratch,
                  unit.object, unit.manifest);
  auto log = unit.object;
  log.replace_extension(".stderr");
  return run("loom-compile", log, std::move(arguments));
}

Expected<RecipeOutputs> RecipeCompiler::collect() const {
  RecipeOutputs outputs;
  auto append = [&](const fs::path &file) -> Error {
    auto bytes = readBytes(file);
    if (!bytes)
      return bytes.takeError();
    outputs.files.try_emplace(utf8(file.filename()), std::move(*bytes));
    return Error::success();
  };
  for (const char *file : {"prepared.json", "launch.json", "dispatches.json"})
    if (auto error = append(scratch / "bundle" / file))
      return error;
  for (const auto &unit : units) {
    if (auto error = append(unit.object))
      return error;
    if (auto error = append(unit.manifest))
      return error;
  }
  return outputs;
}

} // namespace mlir::hip::loom
