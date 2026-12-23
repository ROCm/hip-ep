/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#include "PreparedProjection.h"
#include "Utf8Path.h"
#include "packed_matmul_image_generated.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/BinaryFormat/ELF.h"
#include "llvm/BinaryFormat/MsgPackDocument.h"
#include "llvm/Object/ELF.h"

#include <optional>

using namespace llvm;
namespace fb = ::hip::packed;
namespace mlir::hip::loom {
namespace {
Expected<StringRef> readOutput(const RecipeOutputs &outputs, StringRef name) {
  auto it = outputs.files.find(name.str());
  if (it == outputs.files.end())
    return createStringError("missing recipe output " + name);
  return StringRef(it->second);
}

Expected<json::Value> readJson(const RecipeOutputs &outputs, StringRef name) {
  auto bytes = readOutput(outputs, name);
  if (!bytes)
    return bytes.takeError();
  return json::parse(*bytes);
}

const json::Object *singleObject(const json::Object &o, StringRef key) {
  auto *a = o.getArray(key);
  return a && a->size() == 1 ? a->front().getAsObject() : nullptr;
}

// One explicit kernel argument as the code object's AMDGPU metadata
// describes it.
struct KernelArgument {
  std::string valueKind;
  uint64_t size = 0;
};

std::optional<uint64_t> metadataInteger(msgpack::DocNode &node) {
  if (node.getKind() == msgpack::Type::UInt)
    return node.getUInt();
  if (node.getKind() == msgpack::Type::Int && node.getInt() >= 0)
    return static_cast<uint64_t>(node.getInt());
  return std::nullopt;
}

// The explicit arguments of kernel |name|, in order, from the AMDGPU metadata
// note of an HSA code object. HIP places each kernel parameter from this
// metadata, so it is the layout the runtime's launch has to match.
Expected<SmallVector<KernelArgument>> kernelArguments(StringRef object,
                                                      StringRef name) {
  auto file = object::ELF64LEFile::create(object);
  if (!file)
    return file.takeError();
  auto sections = file->sections();
  if (!sections)
    return sections.takeError();
  for (const auto &section : *sections) {
    if (section.sh_type != ELF::SHT_NOTE)
      continue;
    Error err = Error::success();
    for (const auto &note : file->notes(section, err)) {
      if (note.getName() != "AMDGPU" ||
          note.getType() != ELF::NT_AMDGPU_METADATA)
        continue;
      msgpack::Document document;
      if (!document.readFromBlob(
              toStringRef(note.getDesc(section.sh_addralign)),
              /*Multi=*/false) ||
          document.getRoot().getKind() != msgpack::Type::Map)
        return createStringError("unreadable AMDGPU metadata for " + name);
      auto &kernels = document.getRoot().getMap()["amdhsa.kernels"];
      if (kernels.getKind() != msgpack::Type::Array)
        break;
      for (auto &kernel : kernels.getArray()) {
        if (kernel.getKind() != msgpack::Type::Map)
          continue;
        auto &fields = kernel.getMap();
        auto &kernelName = fields[".name"];
        if (kernelName.getKind() != msgpack::Type::String ||
            kernelName.getString() != name)
          continue;
        auto &args = fields[".args"];
        if (args.getKind() != msgpack::Type::Array)
          return createStringError("no argument metadata for " + name);
        SmallVector<KernelArgument> arguments;
        for (auto &arg : args.getArray()) {
          if (arg.getKind() != msgpack::Type::Map)
            return createStringError("bad argument metadata for " + name);
          auto &argFields = arg.getMap();
          auto &kind = argFields[".value_kind"];
          auto size = metadataInteger(argFields[".size"]);
          if (kind.getKind() != msgpack::Type::String || !size)
            return createStringError("bad argument metadata for " + name);
          // Hidden arguments (implicit kernel arguments) follow the explicit
          // ones; HIP fills them.
          if (kind.getString().starts_with("hidden_"))
            continue;
          arguments.push_back({kind.getString().str(), *size});
        }
        return arguments;
      }
    }
    if (err)
      return std::move(err);
  }
  return createStringError("no AMDGPU kernel metadata for " + name);
}

bool hasExpectedBindings(const json::Object &plan, int64_t bytes) {
  auto *external = plan.getArray("external_source_bindings");
  auto *fixed = singleObject(plan, "parameter_roots");
  auto *data = singleObject(plan, "parameters");
  return plan.getInteger("transient_bytes") == 0 &&
         plan.getInteger("host_argument_count") == 1 && external &&
         *external == json::Array{1, 2, 3} && fixed &&
         fixed->getInteger("source_binding") == 0 &&
         fixed->getInteger("fixed_buffer") == 0 &&
         fixed->getInteger("bytes") == bytes &&
         fixed->getInteger("alignment") == 256 && data &&
         data->getString("key") == "data/codebooks.bin" &&
         data->getInteger("fixed_buffer") == 0 &&
         data->getInteger("offset") == 0 && data->getInteger("bytes") == bytes;
}

std::optional<size_t> resolveUnit(const json::Object &plan,
                                  const json::Object &command) {
  const auto *deps = plan.getArray("dependency_units"),
             *units = plan.getArray("units");
  auto index = command.getInteger("unit");
  if (!deps || !units || !index || *index < 0 ||
      static_cast<size_t>(*index) >= deps->size())
    return std::nullopt;
  auto unit = (*deps)[*index].getAsUINT64();
  if (!unit || *unit >= units->size())
    return std::nullopt;
  return *unit;
}

Expected<PreparedDeviceUnit> readUnit(const json::Object &unit, size_t index) {
  auto name = unit.getString("root"), source = unit.getString("source");
  if (!name || name->empty() ||
      !llvm::all_of(*name, [](char c) { return isAlnum(c) || c == '_'; }) ||
      !source || source->empty() ||
      pathFromUtf8(*source).filename() != pathFromUtf8(*source) ||
      pathFromUtf8(*source).extension() != ".loom")
    return createStringError("invalid prepared device unit");

  auto stem = "compiled-" + std::to_string(index);
  return PreparedDeviceUnit{name->str(), stem + ".hsaco", stem + ".json"};
}

Expected<std::unique_ptr<fb::DispatchT>>
makeDispatch(const RecipeOutputs &outputs, const PreparedDeviceUnit &unit,
             const json::Object &command, const fb::ImageT &projection,
             unsigned gridCount) {
  StringRef name = unit.entry;
  auto details = readJson(outputs, unit.manifest);
  if (!details)
    return details.takeError();
  const auto *obj = details->getAsObject();
  const auto *target = obj ? singleObject(*obj, "targets") : nullptr;
  const auto *function = obj ? singleObject(*obj, "functions") : nullptr;
  if (!target || !function ||
      target->getString("processor") != projection.processor ||
      target->getInteger("index_bitwidth") != 32 ||
      function->getString("name") != name)
    return createStringError("wrong device target or entry for " + name);
  auto targetName = target->getString("name");
  auto *targets = function->getArray("targets");
  if (!targets || !targetName || *targets != json::Array{*targetName})
    return createStringError("wrong target binding for " + name);
  auto *execution = function->getObject("execution");
  auto *workgroup = execution ? execution->getArray("workgroup_size") : nullptr;
  if (!workgroup || workgroup->size() != 3)
    return createStringError("expected a 3D workgroup for " + name);
  auto dispatch = std::make_unique<fb::DispatchT>();
  dispatch->entry = unit.entry;
  unsigned threads = 1;
  for (const auto &value : *workgroup) {
    auto axis = value.getAsUINT64();
    if (!axis || !*axis || *axis > 1024 / threads)
      return createStringError("invalid workgroup for " + name);
    dispatch->workgroup.push_back(*axis);
    threads *= *axis;
  }
  auto grid = command.getInteger("grid");
  if (!grid || *grid < 0 || *grid >= 3 * gridCount || *grid % 3)
    return createStringError("invalid host grid tuple");
  dispatch->grid_result = *grid;
  const auto *arguments = command.getArray("arguments");
  // The runtime launches at most kMaxDispatchArguments arguments
  // (lib/Loom/Runtime/packed_matmul_image.h).
  constexpr size_t kMaxDispatchArguments = 16;
  if (!arguments || arguments->size() < 3 ||
      arguments->size() > kMaxDispatchArguments)
    return createStringError("invalid packed argument count");
  unsigned scalars = 0;
  // A buffer argument's length as hip-loom-prepare writes it and the image
  // stores it; kWholeBuffer passes the whole runtime buffer.
  constexpr uint64_t kWholeBuffer = UINT64_MAX;
  // The bytes each source holds where the compiler knows them (tables and
  // packed weights); activations and output vary with M.
  const std::optional<uint64_t> lengths[] = {
      projection.tables.size(), std::nullopt, projection.packed_bytes,
      std::nullopt};
  for (const auto &value : *arguments) {
    const auto *arg = value.getAsObject();
    if (!arg)
      return createStringError("expected prepared argument");
    auto binding = std::make_unique<fb::ArgumentT>();
    if (auto buffer = arg->getInteger("buffer")) {
      const auto *bytes = arg->get("bytes");
      auto length = bytes ? bytes->getAsUINT64() : std::nullopt;
      if (*buffer < 0 || *buffer >= 4 || !length ||
          (*length != kWholeBuffer && *length != lengths[*buffer]) ||
          arg->get("result"))
        return createStringError("unsupported buffer binding for " + name);
      binding->source = static_cast<fb::ArgumentSource>(*buffer);
      binding->bytes = *length;
    } else {
      auto index = arg->getInteger("result");
      if (!index || *index < 3 * gridCount || *index >= projection.result_count)
        return createStringError("invalid host scalar for " + name);
      binding->source = fb::ArgumentSource::HostIndex;
      binding->index = *index;
      ++scalars;
    }
    dispatch->arguments.push_back(std::move(binding));
  }
  const auto *abi = function->getObject("interface");
  if (!abi || abi->getInteger("parameter_count") != arguments->size() ||
      abi->getInteger("binding_count") != arguments->size() - scalars)
    return createStringError("native argument layout mismatch for " + name);
  auto object = readOutput(outputs, unit.hsaco);
  if (!object)
    return object.takeError();
  StringRef bytes = *object;
  if (!bytes.starts_with("\177ELF"))
    return createStringError("expected AMDGPU ELF object for " + name);
  // Each argument as the runtime passes it
  // (lib/Loom/Runtime/packed_matmul.cpp): a buffer as one 64-bit global
  // pointer, a scalar from one 32-bit host word. HIP copies each parameter's
  // metadata size from the runtime's slot, so a wider scalar would read past
  // it.
  auto kernelArgs = kernelArguments(bytes, name);
  if (!kernelArgs)
    return kernelArgs.takeError();
  if (kernelArgs->size() != dispatch->arguments.size())
    return createStringError("kernel argument count mismatch for " + name);
  for (auto [index, binding] : llvm::enumerate(dispatch->arguments)) {
    const KernelArgument &arg = (*kernelArgs)[index];
    const bool scalar = binding->source == fb::ArgumentSource::HostIndex;
    if (scalar ? arg.valueKind != "by_value" || arg.size == 0 || arg.size > 4
               : arg.valueKind != "global_buffer" || arg.size != 8)
      return createStringError(
          "kernel argument " + std::to_string(index) + " of " + name + " is " +
          arg.valueKind + " (" + std::to_string(arg.size) +
          " bytes); the runtime passes " +
          (scalar ? "a 32-bit scalar" : "a 64-bit pointer"));
  }
  dispatch->code_object.assign(bytes.bytes_begin(), bytes.bytes_end());
  return dispatch;
}
} // namespace

Expected<PreparedProjection>
readPreparedProjection(const RecipeOutputs &outputs, const ProjectionSpec &spec,
                       StringRef codebooks) {
  auto prepared = readJson(outputs, "prepared.json");
  if (!prepared)
    return prepared.takeError();
  auto host = readJson(outputs, "launch.json");
  if (!host)
    return host.takeError();
  auto dispatches = readJson(outputs, "dispatches.json");
  if (!dispatches)
    return dispatches.takeError();
  const auto *plan = prepared->getAsObject();
  if (!plan || plan->getString("root") != "packed_" + spec.storage ||
      !hasExpectedBindings(*plan, codebooks.size()))
    return createStringError(
        "unexpected prepared root or external/fixed bindings");
  auto *launch = host->getAsObject();
  auto *results = launch ? launch->getArray("results") : nullptr;
  auto *commands = dispatches->getAsArray();
  auto tuples = plan->getInteger("launch_tuple_count"),
       scalars = plan->getInteger("host_scalar_count");
  if (!results || results->size() > 65535 || !commands || commands->empty() ||
      !tuples || commands->size() != *tuples ||
      commands->size() > results->size() / 3 || !scalars ||
      *scalars != results->size() - 3 * commands->size())
    return createStringError("packed host result/dispatch count mismatch");
  std::vector<PreparedDeviceUnit> units;
  units.reserve(commands->size());
  for (const auto &value : *commands) {
    const auto *command = value.getAsObject();
    auto index = command ? resolveUnit(*plan, *command) : std::nullopt;
    auto *unit =
        index ? (*plan->getArray("units"))[*index].getAsObject() : nullptr;
    if (!unit)
      return createStringError("missing prepared dispatch unit");
    auto entry = readUnit(*unit, *index);
    if (!entry)
      return entry.takeError();
    units.push_back(std::move(*entry));
  }
  return PreparedProjection{std::move(*launch), std::move(*commands),
                            std::move(units)};
}

Expected<CompiledProjection> assembleProjection(PreparedProjection &prepared,
                                                const ProjectionSpec &spec,
                                                StringRef codebooks,
                                                const RecipeOutputs &outputs) {
  fb::ImageT projection;
  projection.version = 1;
  projection.processor = spec.processor;
  projection.compute_units = spec.activeCUs;
  projection.n = spec.n;
  projection.k = spec.k;
  projection.packed_bytes = spec.packedBytes;
  projection.storage_bytes = spec.storage == "f16" ? 2 : 4;
  projection.result_count = prepared.host.getArray("results")->size();
  projection.tables.assign(codebooks.bytes_begin(), codebooks.bytes_end());
  std::vector<bool> seen(prepared.units.size());
  for (size_t index = 0; index < prepared.units.size(); ++index) {
    auto dispatch = makeDispatch(outputs, prepared.units[index],
                                 *prepared.commands[index].getAsObject(),
                                 projection, prepared.units.size());
    if (!dispatch)
      return dispatch.takeError();
    unsigned ordinal = (*dispatch)->grid_result / 3;
    if (seen[ordinal])
      return createStringError("duplicate prepared grid tuple");
    seen[ordinal] = true;
    projection.dispatches.push_back(std::move(*dispatch));
  }
  flatbuffers::FlatBufferBuilder builder;
  fb::FinishImageBuffer(builder, fb::Image::Pack(builder, &projection));
  return CompiledProjection{std::move(prepared.host),
                            {builder.GetBufferPointer(),
                             builder.GetBufferPointer() + builder.GetSize()}};
}
} // namespace mlir::hip::loom
