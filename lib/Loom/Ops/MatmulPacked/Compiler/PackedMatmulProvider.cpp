/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// Packed matmul as a Loom operator (docs/design/loom-backend.md, "Operator
// providers"): the provider that compiles each hip.matmul_packed into a
// packed-matmul image and host grid function, and the encodings it accepts,
// which the frontends ask before they emit the operation.

#include "hip/Loom/Loom.h"

#include "DeviceTarget.h"
#include "HostLaunchLowering.h"
#include "OperatorProvider.h"
#include "PackedCompiler.h"
#include "PackedMatmulLowering.h"
#include "PackedToolchain.h"
#include "Providers.h"
#include "hip/Dialect/Hip/IR/HipDialect.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/SymbolTable.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/StringSwitch.h"

#include <map>
#include <optional>

namespace mlir::hip::loom {
namespace {

/// The only arithmetic the recipes implement.
constexpr Arithmetic kArithmetic = Arithmetic::F16OperandsF32AccumulateReassoc;

/// The encoding's GGUF type id, which the recipes switch on, or nullopt when
/// no recipe decodes it.
std::optional<int64_t> decoderFormat(StringRef encoding) {
  return llvm::StringSwitch<std::optional<int64_t>>(encoding)
#define HIP_LOOM_PACKED_DECODER(NAME, TYPE, BYTES, ELEMENTS, PAIRED)           \
  .Case(NAME, TYPE)
#include "Formats.def"
#undef HIP_LOOM_PACKED_DECODER
      .Default(std::nullopt);
}

bool hasDenseRows(MemRefType type) {
  SmallVector<int64_t> strides;
  int64_t offset;
  return succeeded(type.getStridesAndOffset(strides, offset)) &&
         strides.size() == 2 && strides[1] == 1 &&
         strides[0] == type.getDimSize(1);
}

/// Symbols for the image and grid function of one invocation.
struct CompiledSymbols {
  std::string image, grid;
};

ProjectionSpec projectionSpec(PackedMatmulOp op, const DeviceTarget &device,
                              int64_t format, StringRef storage) {
  int64_t blockElements = op.getGroupSize();
  int64_t n = op.getN(), k = op.getK();
  int64_t rowBytes = cast<MemRefType>(op.getPacked().getType()).getDimSize(1);
  // The op verifier has checked the row size against the encoding and N * row
  // bytes for overflow.
  return {device.processor,
          storage.str(),
          device.computeUnits,
          format,
          n,
          k,
          blockElements,
          rowBytes / (k / blockElements),
          n * rowBytes};
}

struct PackedProduct {
  std::vector<uint8_t> image;
  OwningOpRef<LLVM::LLVMFuncOp> grid;
};

/// A cache hit must supply both a valid device image and a lowerable host
/// graph. Keep the grid detached until every scheduled invocation has joined.
llvm::Expected<PackedProduct> buildProduct(const std::filesystem::path &package,
                                           const ProjectionSpec &spec,
                                           const RecipeOutputs &outputs,
                                           Location location, size_t sequence) {
  auto compiled = assemblePackedProjection(package, spec, outputs);
  if (!compiled)
    return compiled.takeError();
  auto grid =
      buildHostLaunch(compiled->host, location,
                      "__hip_packed_" + std::to_string(sequence) + "_grid");
  if (!grid)
    return grid.takeError();
  return PackedProduct{std::move(compiled->image), std::move(*grid)};
}

/// Add one compiled image and grid function in product order on the pass
/// thread.
CompiledSymbols addCompiledProjection(PackedMatmulOp op, ModuleOp module,
                                      PackedProduct &compiled,
                                      size_t sequence) {
  // The symbol table renames either symbol if the module already has it.
  SymbolTable table(module);
  OpBuilder builder(module.getContext());
  builder.setInsertionPointToStart(module.getBody());
  const std::string base = "__hip_packed_" + std::to_string(sequence);
  auto grid = compiled.grid.release();
  builder.insert(grid);
  grid.setLinkage(LLVM::Linkage::Internal);
  auto bytes = builder.getStringAttr(
      llvm::toStringRef(llvm::ArrayRef<uint8_t>(compiled.image)));
  auto image = LLVM::GlobalOp::create(
      builder, op.getLoc(),
      LLVM::LLVMArrayType::get(builder.getI8Type(), bytes.size()),
      /*isConstant=*/true, LLVM::Linkage::Internal, base + "_image", bytes,
      /*alignment=*/16);
  CompiledSymbols symbols;
  symbols.grid = table.insert(grid).str();
  symbols.image = table.insert(image).str();
  return symbols;
}

class PackedMatmulPlan final : public CompilePlan {
public:
  explicit PackedMatmulPlan(std::filesystem::path package)
      : package(std::move(package)) {}

  llvm::Error addOperations(ArrayRef<Operation *> operations,
                            CompileSession &session) {
    std::map<RecipeCompiler *, size_t> indices;
    for (Operation *operation : operations) {
      auto op = cast<PackedMatmulOp>(operation);
      unsigned bits =
          cast<MemRefType>(op.getInput().getType()).getElementTypeBitWidth();
      auto spec = projectionSpec(op, session.getTarget(),
                                 *decoderFormat(op.getEncoding()),
                                 bits == 16 ? "f16" : "f32");
      auto invocation = makePackedInvocation(package, spec);
      if (!invocation)
        return invocation.takeError();
      auto *work = session
                       .internRecipe(package, HIP_LOOM_PACKAGE_ID,
                                     std::move(*invocation))
                       .first;
      auto [it, inserted] = indices.try_emplace(work, specs.size());
      if (inserted) {
        firstUse.push_back(op);
        specs.push_back(std::move(spec));
        workItems.push_back(work);
        auto &product = cachedProducts.emplace_back();
        if (!session.lookup(work,
                            [&](RecipeOutputs &&outputs) {
                              auto assembled =
                                  buildProduct(package, specs.back(), outputs,
                                               op.getLoc(), it->second);
                              if (!assembled) {
                                llvm::consumeError(assembled.takeError());
                                return false;
                              }
                              product.emplace(std::move(*assembled));
                              return true;
                            }) &&
            session.schedule(work))
          planned.push_back({work, operation});
      }
      ops.push_back(operation);
      operationProducts.push_back(it->second);
    }
    return llvm::Error::success();
  }

  ArrayRef<PlannedProduct> getProducts() const override { return planned; }

  LogicalResult materialize(CompileSession &session) override {
    SmallVector<CompiledSymbols> products;
    for (auto [index, work] : llvm::enumerate(workItems)) {
      auto &product = cachedProducts[index];
      if (!product) {
        auto outputs = work->collect();
        if (!outputs)
          return firstUse[index].emitOpError("Loom compilation failed: ")
                 << llvm::toString(outputs.takeError());
        auto location = firstUse[index].getLoc();
        auto assembled =
            buildProduct(package, specs[index], *outputs, location, index);
        if (!assembled)
          return firstUse[index].emitOpError("Loom compilation failed: ")
                 << llvm::toString(assembled.takeError());
        product.emplace(std::move(*assembled));
        session.stage(work, std::move(*outputs),
                      [package = package, spec = specs[index], location,
                       index = index](const RecipeOutputs &existing) {
                        auto other = buildProduct(package, spec, existing,
                                                  location, index);
                        if (other)
                          return true;
                        llvm::consumeError(other.takeError());
                        return false;
                      });
      }
      products.push_back(addCompiledProjection(
          firstUse[index], session.getModule(), *product, index));
    }
    for (auto [op, index] : llvm::zip_equal(ops, operationProducts)) {
      op->setAttr(
          "hip.packed.image",
          FlatSymbolRefAttr::get(op->getContext(), products[index].image));
      op->setAttr(
          "hip.packed.grid",
          FlatSymbolRefAttr::get(op->getContext(), products[index].grid));
    }
    return success();
  }

private:
  SmallVector<Operation *> ops;
  std::filesystem::path package;
  SmallVector<PackedMatmulOp> firstUse;
  SmallVector<ProjectionSpec> specs;
  SmallVector<size_t> operationProducts;
  SmallVector<RecipeCompiler *> workItems;
  SmallVector<std::optional<PackedProduct>> cachedProducts;
  SmallVector<PlannedProduct> planned;
};

/// Packed matmul as a Loom operator: it owns hip.matmul_packed, compiles one
/// image per distinct recipe invocation and lowers the operations to
/// wrap_packed_matmul.
class PackedMatmulProvider final : public OperatorProvider {
public:
  StringRef getName() const override { return "packed matmul"; }

  ArrayRef<StringRef> getOperationNames() const override {
    static const StringRef names[] = {PackedMatmulOp::getOperationName()};
    return names;
  }

  llvm::Error checkTarget(const DeviceTarget &target) const override {
    return checkPackedProcessor(target.processor);
  }

  Probe probe(Operation *operation,
              const CompileSession &session) const override {
    auto op = cast<PackedMatmulOp>(operation);
    auto input = dyn_cast<MemRefType>(op.getInput().getType());
    auto output = dyn_cast<MemRefType>(op.getOutput().getType());
    auto weights = dyn_cast<MemRefType>(op.getPacked().getType());
    if (!input || !output || !weights || !hasDenseRows(input) ||
        !hasDenseRows(output) || !hasDenseRows(weights))
      return reject("Loom requires bufferized operands with dense rows");
    // The runtime keeps one launch state per operation, so the operation
    // must run in a public top-level function nothing else calls.
    ModuleOp module = session.getModule();
    auto entry = dyn_cast<func::FuncOp>(op->getParentOp());
    if (!entry || entry->getParentOp() != module.getOperation() ||
        entry.isPrivate() || !SymbolTable::symbolKnownUseEmpty(entry, module))
      return reject("Loom compiles only operations in an entry function");
    if (op.getArithmetic() != kArithmetic ||
        input.getElementType() != output.getElementType())
      return reject(("Loom requires arithmetic " +
                     stringifyArithmetic(kArithmetic) +
                     " and matching activation and output storage")
                        .str());
    if (!decoderFormat(op.getEncoding()))
      return reject(
          ("no Loom recipe decodes encoding " + op.getEncoding()).str());
    if (llvm::Error error = checkPackedDimensions(op.getN(), op.getK()))
      return reject(llvm::toString(std::move(error)));
    return {};
  }

  llvm::Expected<std::unique_ptr<CompilePlan>>
  plan(ArrayRef<Operation *> ops, CompileSession &session) const override {
    auto package = verifiedCompilerPackage();
    if (!package)
      return package.takeError();
    auto plan = std::make_unique<PackedMatmulPlan>(std::move(*package));
    if (auto error = plan->addOperations(ops, session))
      return error;
    return std::unique_ptr<CompilePlan>(std::move(plan));
  }

  void populateLoweringPatterns(const LLVMTypeConverter &converter,
                                RewritePatternSet &patterns) const override {
    populatePackedMatmulLoweringPatterns(converter, patterns);
  }

private:
  static Probe reject(std::string reason) {
    return {Disposition::Rejected, std::move(reason)};
  }
};

} // namespace

std::vector<std::string> getAcceptedEncodings() {
  // Accept nothing unless the package compiles for the current device (Loom
  // recipes for its family and a toolchain target) and its CU count is
  // readable; the frontend then keeps its native path.
  auto device = queryCurrentDevice();
  if (!device) {
    llvm::consumeError(device.takeError());
    return {};
  }
  if (auto err = checkPackedProcessor(device->processor)) {
    llvm::consumeError(std::move(err));
    return {};
  }
  return {
#define HIP_LOOM_PACKED_DECODER(NAME, TYPE, BYTES, ELEMENTS, PAIRED) NAME,
#include "Formats.def"
#undef HIP_LOOM_PACKED_DECODER
  };
}

void registerPackedMatmulProvider(OperatorRegistry &registry) {
  registry.add(std::make_unique<PackedMatmulProvider>());
}

} // namespace mlir::hip::loom
