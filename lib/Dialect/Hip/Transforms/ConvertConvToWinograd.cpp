/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
//===- ConvertConvToWinograd.cpp - 3x3 hip.conv to AMDMLSS Winograd -------===//
//
// AMDMLSS ships hand-written Winograd convolution kernels and, for a given
// convolution and GPU, returns a loadable code object together with an
// argument descriptor: one entry per kernel argument, in argument order, that
// says whether the argument is an immediate (with its value), the pointer of
// an input or of the output, or a null pointer. The descriptor is the whole
// kernel ABI, so this pass packs it into a byte buffer once, at compile time,
// and hip.winograd_conv carries that buffer with the offsets of its pointer
// slots. The lowering then only stores the operand pointers.
//
// Before:
//   %y = hip.conv(%ctx) ins(%x, %w, %b : tensor<1x64x56x56xf32>,
//                       tensor<64x64x3x3xf32>, tensor<64xf32>)
//                   outs(%o : tensor<1x64x56x56xf32>)
//        {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
//         dilations = [1, 1], group = 1} : tensor<1x64x56x56xf32>
// After:
//   %y = hip.winograd_conv(%ctx) ins(%x, %w, %b : ...) outs(%o : ...)
//        {code_object = "\7FELF...", kernel_name = "main", grid_size = 20,
//         block_size = 256, kernargs = array<i8: ...>,
//         pointer_offsets = array<i64: 32, 40, 88, 48>}
//
//===----------------------------------------------------------------------===//

#include "hip/Dialect/Hip/IR/HipDialect.h"
#include "hip/Dialect/Hip/Transforms/Passes.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/MathExtras.h"

#ifdef HIPDNN_EP_ENABLE_AMDMLSS
#include <amdmlss/amdmlss_api.h>

#include "llvm/ADT/Twine.h"
#include "llvm/Object/ELFObjectFile.h"
#include "llvm/Object/ObjectFile.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/Path.h"
#include "llvm/TargetParser/Triple.h"

#include <dlfcn.h>
#include <type_traits>
#endif

#include <array>
#include <cstdint>
#include <cstring>
#include <map>
#include <mutex>
#include <optional>
#include <string>

namespace mlir {
namespace hip {

#define GEN_PASS_DEF_CONVERTCONVTOWINOGRADPASS
#include "hip/Dialect/Hip/Transforms/Passes.h.inc"

namespace {

/// A scratch buffer the kernel needs besides the convolution's operands.
struct WinogradScratch {
  int64_t bytes;
  bool zeroInit;
};

/// A selected kernel and its packed argument buffer. `pointerOffsets` holds
/// the byte offset of the input, weights, bias (when the problem has one),
/// output and scratch pointers, in that order.
struct WinogradKernel {
  std::string codeObject;
  std::string kernelName;
  int64_t gridSize = 0;
  int64_t blockSize = 0;
  SmallVector<int8_t> kernargs;
  SmallVector<WinogradScratch, 2> scratch;
  SmallVector<int64_t, 4> pointerOffsets;
};

#ifdef HIPDNN_EP_ENABLE_AMDMLSS

/// The shape of a convolution AMDMLSS selects a kernel for. Everything else
/// (3x3 filter, unit strides and dilations, one group, dense NCHW layout) is
/// fixed by the match.
struct WinogradProblem {
  bool isF16;
  bool hasBias;
  uint32_t n, c, h, w, k, outH, outW;
  uint32_t padTop, padLeft, padBottom, padRight;

  auto key() const {
    return std::make_tuple(isF16, hasBias, n, c, h, w, k, outH, outW, padTop,
                           padLeft, padBottom, padRight);
  }
  bool operator<(const WinogradProblem &other) const {
    return key() < other.key();
  }
};

std::optional<uint32_t> staticDim(int64_t dim) {
  if (ShapedType::isDynamic(dim) || dim < 0 || dim > UINT32_MAX)
    return std::nullopt;
  return static_cast<uint32_t>(dim);
}

SmallVector<int64_t> intArray(ArrayAttr attr) {
  return llvm::map_to_vector(
      attr, [](Attribute value) { return cast<IntegerAttr>(value).getInt(); });
}

/// The problem of `conv` when it is a tensor 2D convolution that the Winograd
/// kernels can take: 3x3 filter, unit strides and dilations, one group, and
/// static f32 or f16 operands of one element type.
std::optional<WinogradProblem> matchProblem(ConvOp conv) {
  auto inputType = dyn_cast<RankedTensorType>(conv.getInput().getType());
  auto weightsType = dyn_cast<RankedTensorType>(conv.getWeights().getType());
  auto outputType = dyn_cast<RankedTensorType>(conv.getOutput().getType());
  if (!inputType || !weightsType || !outputType || inputType.getRank() != 4 ||
      weightsType.getRank() != 4 || outputType.getRank() != 4 ||
      !inputType.hasStaticShape() || !weightsType.hasStaticShape() ||
      !outputType.hasStaticShape())
    return std::nullopt;
  Type element = inputType.getElementType();
  if (!element.isF32() && !element.isF16())
    return std::nullopt;
  if (weightsType.getElementType() != element ||
      outputType.getElementType() != element)
    return std::nullopt;

  if (conv.getGroup() != 1 ||
      intArray(conv.getKernelShape()) != SmallVector<int64_t>{3, 3} ||
      intArray(conv.getStrides()) != SmallVector<int64_t>{1, 1} ||
      intArray(conv.getDilations()) != SmallVector<int64_t>{1, 1})
    return std::nullopt;
  SmallVector<int64_t> pads = intArray(conv.getPads());
  if (pads.size() != 4 || llvm::any_of(pads, [](int64_t pad) {
        return pad < 0 || pad > UINT32_MAX;
      }))
    return std::nullopt;

  ArrayRef<int64_t> in = inputType.getShape();
  ArrayRef<int64_t> wt = weightsType.getShape();
  ArrayRef<int64_t> out = outputType.getShape();
  if (wt[1] != in[1] || wt[2] != 3 || wt[3] != 3 || out[0] != in[0] ||
      out[1] != wt[0])
    return std::nullopt;

  bool hasBias = static_cast<bool>(conv.getBias());
  if (hasBias) {
    auto biasType = dyn_cast<RankedTensorType>(conv.getBias().getType());
    if (!biasType || biasType.getRank() != 1 || !biasType.hasStaticShape() ||
        biasType.getDimSize(0) != wt[0] || biasType.getElementType() != element)
      return std::nullopt;
  }

  WinogradProblem problem{};
  problem.isF16 = element.isF16();
  problem.hasBias = hasBias;
  std::array<std::pair<uint32_t *, int64_t>, 11> fields = {{
      {&problem.n, in[0]},
      {&problem.c, in[1]},
      {&problem.h, in[2]},
      {&problem.w, in[3]},
      {&problem.k, wt[0]},
      {&problem.outH, out[2]},
      {&problem.outW, out[3]},
      // ONNX pads are [top, left, bottom, right].
      {&problem.padTop, pads[0]},
      {&problem.padLeft, pads[1]},
      {&problem.padBottom, pads[2]},
      {&problem.padRight, pads[3]},
  }};
  for (auto [field, value] : fields) {
    std::optional<uint32_t> dim = staticDim(value);
    if (!dim)
      return std::nullopt;
    *field = *dim;
  }
  return problem;
}

/// The operand whose pointer fills a descriptor entry, as an index into
/// WinogradKernel::pointerOffsets.
enum class PointerSlot { Input = 0, Weights = 1, Bias = 2 };

/// AMDMLSS keeps a process-wide last-error state and context table, so its
/// calls are serialized across the threads a pass manager runs on.
std::mutex &amdmlssMutex() {
  static std::mutex mutex;
  return mutex;
}

/// The AMDMLSS entry points the pass calls, resolved from libamdmlss.so.
struct AmdmlssApi {
  decltype(&::mlssGetLastError) getLastError;
  decltype(&::mlssGetOptimalDeviceFeatures) getOptimalDeviceFeatures;
  decltype(&::mlssCreateContext) createContext;
  decltype(&::mlssSetParameterByEnum) setParameterByEnum;
  decltype(&::mlssMakeBinaryQuery) makeBinaryQuery;
  decltype(&::mlssGetBinaries) getBinaries;
  decltype(&::mlssVectorRetrieveData) vectorRetrieveData;
};

/// Opens `name` (a path, or a soname to look up only among the loaded
/// objects with RTLD_NOLOAD), appending dlerror() to `error` on failure.
void *openLibrary(const char *name, int flags, std::string &error) {
  if (void *handle = dlopen(name, RTLD_NOW | RTLD_LOCAL | flags))
    return handle;
  if (!(flags & RTLD_NOLOAD)) {
    const char *reason = dlerror();
    error += std::string("\n  ") + (reason ? reason : name);
  }
  return nullptr;
}

/// Loads libamdmlss.so and its entry points on first use; null, with the
/// reason in `error`, when it cannot. Call with amdmlssMutex() held.
///
/// AMDMLSS is loaded rather than linked. libamdmlss.so needs HIP, whose comgr
/// needs the ROCm SDK's libLLVM.so. An executable that links them while it
/// links LLVM statically exports its own LLVM symbols, libLLVM.so binds to
/// those, and both run the same static destructors at exit. Loaded here, they
/// stay out of every link and out of every process that never runs the pass.
const AmdmlssApi *loadAmdmlss(std::string &error) {
  static std::optional<AmdmlssApi> api;
  static std::string loadError;
  static bool attempted = false;
  if (!attempted) {
    attempted = true;
    // libamdmlss.so finds DXC beside itself but not HIP: load the SDK's HIP
    // first, unless the process already has one, so its dependency resolves to
    // that single runtime.
    bool haveHip =
        openLibrary(HIPDNN_EP_AMDMLSS_HIP_SONAME, RTLD_NOLOAD, loadError) ||
        openLibrary(HIPDNN_EP_AMDMLSS_HIP_LIBRARY, 0, loadError);
    // An install keeps libamdmlss.so beside the library holding this pass;
    // a build-tree tool uses the one it was configured with.
    void *handle = nullptr;
    static const char anchor = 0;
    Dl_info self;
    if (haveHip && dladdr(&anchor, &self) && self.dli_fname) {
      std::string beside =
          (llvm::Twine(llvm::sys::path::parent_path(self.dli_fname)) +
           "/libamdmlss.so")
              .str();
      if (llvm::sys::fs::exists(beside))
        handle = openLibrary(beside.c_str(), 0, loadError);
    }
    if (haveHip && !handle)
      handle = openLibrary(HIPDNN_EP_AMDMLSS_LIBRARY, 0, loadError);
    if (handle) {
      AmdmlssApi resolved{};
      bool complete = true;
      auto resolve = [&](auto &entry, const char *symbol) {
        entry = reinterpret_cast<std::remove_reference_t<decltype(entry)>>(
            dlsym(handle, symbol));
        if (!entry) {
          loadError += std::string("\n  missing ") + symbol;
          complete = false;
        }
      };
      resolve(resolved.getLastError, "mlssGetLastError");
      resolve(resolved.getOptimalDeviceFeatures,
              "mlssGetOptimalDeviceFeatures");
      resolve(resolved.createContext, "mlssCreateContext");
      resolve(resolved.setParameterByEnum, "mlssSetParameterByEnum");
      resolve(resolved.makeBinaryQuery, "mlssMakeBinaryQuery");
      resolve(resolved.getBinaries, "mlssGetBinaries");
      resolve(resolved.vectorRetrieveData, "mlssVectorRetrieveData");
      if (complete)
        api = resolved;
    }
  }
  if (!api)
    error = "cannot load AMDMLSS:" + loadError;
  return api ? &*api : nullptr;
}

/// The loaded AMDMLSS entry points, for code that runs after loadAmdmlss()
/// succeeded.
const AmdmlssApi &mlss() {
  std::string unused;
  return *loadAmdmlss(unused);
}

/// "gfx1151" as the AMDMLSS asic name "MLSS_GFX1151".
std::string mlssAsic(StringRef gfx) {
  gfx.consume_front("gfx");
  return "MLSS_GFX" + gfx.upper();
}

/// The GPU AMDMLSS selects for this machine: its "gfx1151" name and the
/// compute-unit count AMDMLSS sizes Winograd grids from. Call with
/// amdmlssMutex() held.
struct WinogradDevice {
  std::string gfx;
  uint32_t numCUs;
};
std::optional<WinogradDevice> queryDevice() {
  MLSSdevicefeatures device{};
  if (mlss().getOptimalDeviceFeatures(&device) != MLSS_SUCCESS ||
      !device.m_gfx) {
    (void)mlss().getLastError();
    return std::nullopt;
  }
  StringRef asic(device.m_gfx);
  asic.consume_front("MLSS_");
  return WinogradDevice{asic.lower(), device.m_numCUs};
}

/// Whether `codeObject` is an AMDGPU code object built for exactly `gfx`. For
/// some backends and GPUs AMDMLSS returns code for another processor, or an
/// ELF with no processor at all, which the HIP runtime then refuses to load at
/// the first launch; such a kernel is not taken.
bool targetsGfx(StringRef codeObject, StringRef gfx) {
  llvm::Expected<std::unique_ptr<llvm::object::ObjectFile>> object =
      llvm::object::ObjectFile::createELFObjectFile(
          llvm::MemoryBufferRef(codeObject, "winograd"));
  if (!object) {
    llvm::consumeError(object.takeError());
    return false;
  }
  auto *elf = dyn_cast<llvm::object::ELFObjectFileBase>(object->get());
  if (!elf || elf->getArch() != llvm::Triple::amdgpu)
    return false;
  std::optional<StringRef> processor = elf->tryGetCPUName();
  return processor && *processor == gfx;
}

/// Byte alignment of the buffers hip-pool-allocs hands out (its default
/// `alignment`), and so of a scratch buffer.
constexpr uint32_t kPoolAlignment = 256;

/// Byte width of an argument of AMDMLSS type `type`, or 0 when it has none.
unsigned argBytes(const MLSSarg &arg) {
  if (arg.m_isPointer)
    return sizeof(uint64_t);
  switch (arg.m_type) {
  case MLSS_BOOL:
  case MLSS_INT8:
  case MLSS_UINT8:
    return 1;
  case MLSS_INT16:
  case MLSS_UINT16:
  case MLSS_FLOAT16:
  case MLSS_BFLOAT16:
    return 2;
  case MLSS_INT32:
  case MLSS_UINT32:
  case MLSS_FLOAT32:
    return 4;
  case MLSS_INT64:
  case MLSS_UINT64:
  case MLSS_FLOAT64:
    return 8;
  default:
    return 0;
  }
}

/// Packs the descriptor of `binary` the way the HSA kernel argument segment
/// lays it out: arguments in place order, each aligned to its own size.
/// Fails when an argument is not resolved to an immediate, a null pointer or
/// an operand pointer, or when an operand pointer is missing or repeated.
std::optional<WinogradKernel> packKernel(const MLSSbinary &binary, bool hasBias,
                                         StringRef gfx) {
  if (!binary.m_attr.m_isHsaBinary || !binary.m_attr.m_isNonRelocatable ||
      !binary.m_binaries || binary.m_binarySize == 0 || !binary.m_pKernelName ||
      binary.m_grid.m_x == 0 || binary.m_grid.m_y != 1 ||
      binary.m_grid.m_z != 1 || binary.m_blocks.m_x == 0 ||
      binary.m_blocks.m_y != 1 || binary.m_blocks.m_z != 1 ||
      binary.m_sharedMemInBytes != 0)
    return std::nullopt;
  StringRef codeObject(static_cast<const char *>(binary.m_binaries),
                       binary.m_binarySize);
  if (!targetsGfx(codeObject, gfx))
    return std::nullopt;

  MLSSvoid *data = nullptr;
  MLSSsize count = 0;
  MLSSenum type = 0;
  if (mlss().vectorRetrieveData(binary.m_argList, &data, &count, &type) !=
          MLSS_SUCCESS ||
      !data || count == 0)
    return std::nullopt;
  SmallVector<const MLSSarg *> args;
  for (const MLSSarg &arg :
       llvm::ArrayRef(static_cast<const MLSSarg *>(data), count))
    args.push_back(&arg);
  llvm::stable_sort(args, [](const MLSSarg *a, const MLSSarg *b) {
    return a->m_place < b->m_place;
  });

  // Input pointer slots by source index (input, weights, bias), then output.
  constexpr int64_t kUnset = -1;
  std::array<int64_t, 4> slots = {kUnset, kUnset, kUnset, kUnset};
  constexpr size_t kOutputSlot = 3;
  // Scratch buffers by allocation id, in argument order, with their slots.
  SmallVector<int32_t, 2> scratchIds;
  SmallVector<int64_t, 2> scratchSlots;
  SmallVector<WinogradScratch, 2> scratch;
  SmallVector<int8_t> buffer;
  for (const MLSSarg *arg : args) {
    unsigned bytes = argBytes(*arg);
    if (bytes == 0)
      return std::nullopt;
    size_t offset = llvm::alignTo(buffer.size(), bytes);
    buffer.resize(offset + bytes, 0);
    switch (arg->m_valueKind) {
    case MLSS_ARG_VALUE_IMMEDIATE: {
      // Immediates hold their bits in the low bytes of m_value; the kernel
      // argument segment is little-endian.
      uint64_t value = arg->m_value;
      for (unsigned byte : llvm::seq(0u, bytes))
        buffer[offset + byte] = static_cast<int8_t>(value >> (8 * byte));
      break;
    }
    case MLSS_ARG_VALUE_NULL:
      if (!arg->m_isPointer)
        return std::nullopt;
      break;
    case MLSS_ARG_VALUE_INPUT:
    case MLSS_ARG_VALUE_OUTPUT: {
      if (!arg->m_isPointer)
        return std::nullopt;
      size_t slot = kOutputSlot;
      if (arg->m_valueKind == MLSS_ARG_VALUE_INPUT) {
        if (arg->m_sourceIndex < 0 ||
            arg->m_sourceIndex > static_cast<int32_t>(PointerSlot::Bias) ||
            (!hasBias &&
             arg->m_sourceIndex == static_cast<int32_t>(PointerSlot::Bias)))
          return std::nullopt;
        slot = static_cast<size_t>(arg->m_sourceIndex);
      }
      if (slots[slot] != kUnset)
        return std::nullopt;
      slots[slot] = static_cast<int64_t>(offset);
      break;
    }
    case MLSS_ARG_VALUE_SCRATCH: {
      // Pooled buffers start on a kPoolAlignment boundary, and the lowering
      // can only zero them; one allocation feeds one argument.
      const bool aligned = arg->m_alignment <= kPoolAlignment &&
                           llvm::isPowerOf2_32(std::max(arg->m_alignment, 1u));
      if (!arg->m_isPointer || arg->m_sizeInBytes == 0 ||
          arg->m_sizeInBytes > static_cast<uint64_t>(INT64_MAX) || !aligned ||
          (arg->m_flags & ~MLSS_ARG_FLAG_ZERO_INITIALIZE) != 0 ||
          llvm::is_contained(scratchIds, arg->m_sourceIndex))
        return std::nullopt;
      scratchIds.push_back(arg->m_sourceIndex);
      scratchSlots.push_back(static_cast<int64_t>(offset));
      scratch.push_back({static_cast<int64_t>(arg->m_sizeInBytes),
                         (arg->m_flags & MLSS_ARG_FLAG_ZERO_INITIALIZE) != 0});
      break;
    }
    default:
      // Unspecified values: the descriptor does not say what to pass.
      return std::nullopt;
    }
  }
  buffer.resize(llvm::alignTo(buffer.size(), sizeof(uint64_t)), 0);

  WinogradKernel kernel;
  for (size_t slot : {static_cast<size_t>(PointerSlot::Input),
                      static_cast<size_t>(PointerSlot::Weights)}) {
    if (slots[slot] == kUnset)
      return std::nullopt;
    kernel.pointerOffsets.push_back(slots[slot]);
  }
  if (hasBias) {
    if (slots[static_cast<size_t>(PointerSlot::Bias)] == kUnset)
      return std::nullopt;
    kernel.pointerOffsets.push_back(
        slots[static_cast<size_t>(PointerSlot::Bias)]);
  }
  if (slots[kOutputSlot] == kUnset)
    return std::nullopt;
  kernel.pointerOffsets.push_back(slots[kOutputSlot]);
  llvm::append_range(kernel.pointerOffsets, scratchSlots);
  kernel.scratch = std::move(scratch);

  kernel.codeObject = codeObject.str();
  kernel.kernelName = binary.m_pKernelName;
  kernel.gridSize = binary.m_grid.m_x;
  kernel.blockSize = binary.m_blocks.m_x;
  kernel.kernargs = std::move(buffer);
  return kernel;
}

/// Asks AMDMLSS for `backend`'s loadable code object for `problem`. Each
/// query needs its own context: AMDMLSS generates and caches the binaries of
/// a context on its first query.
std::optional<WinogradKernel> queryBackend(StringRef gfx,
                                           const WinogradProblem &problem,
                                           MLSSsupportedBackends backend) {
  const std::string asic = mlssAsic(gfx);
  MLSSstring opName = const_cast<MLSSstring>(MLSS_CONV);
  MLSScontext context = 0;
  if (mlss().createContext(&context, const_cast<MLSSstring>(asic.c_str()),
                           opName) != MLSS_SUCCESS)
    return std::nullopt;

  const MLSSuint32 one = 1, zero = 0, kernelSize = 3;
  const MLSSuint32 inputCStride = problem.h * problem.w;
  const MLSSuint32 outputKStride = problem.outH * problem.outW;
  const MLSSuint32 filterCStride = kernelSize * kernelSize;
  const MLSSuint32 inputNStride = problem.c * inputCStride;
  const MLSSuint32 filterKStride = problem.c * filterCStride;
  const MLSSuint32 outputNStride = problem.k * outputKStride;
  const MLSSbool hasBias = problem.hasBias;
  // ONNX Conv correlates: the filter is not flipped.
  const MLSSbool crossCorrelation = true;
  const MLSSbool backward = false;
  const MLSSuint32 dataType = problem.isF16 ? MLSS_FLOAT16 : MLSS_FLOAT32;
  // f16 data accumulates in f32, as the HIP convolution kernel does.
  const MLSSuint32 precision = problem.isF16
                                   ? MLSS_PRECISION_FLOAT16_ADD_FLOAT32
                                   : MLSS_PRECISION_FLOAT32;
  const MLSSuint32 activation = MLSS_ACTIVATION_IDENTITY;

  const std::pair<MLSSenum, const void *> parameters[] = {
      {MLSS_ATTR_CONV_N, &problem.n},
      {MLSS_ATTR_CONV_C, &problem.c},
      {MLSS_ATTR_CONV_H, &problem.h},
      {MLSS_ATTR_CONV_W, &problem.w},
      {MLSS_ATTR_CONV_K, &problem.k},
      {MLSS_ATTR_CONV_R, &kernelSize},
      {MLSS_ATTR_CONV_S, &kernelSize},
      {MLSS_ATTR_CONV_OUTH, &problem.outH},
      {MLSS_ATTR_CONV_OUTW, &problem.outW},
      {MLSS_ATTR_CONV_STARTPADY, &problem.padTop},
      {MLSS_ATTR_CONV_STARTPADX, &problem.padLeft},
      {MLSS_ATTR_CONV_ENDPADY, &problem.padBottom},
      {MLSS_ATTR_CONV_ENDPADX, &problem.padRight},
      {MLSS_ATTR_CONV_OUTPADX, &zero},
      {MLSS_ATTR_CONV_OUTPADY, &zero},
      {MLSS_ATTR_CONV_CONVSTRIDEX, &one},
      {MLSS_ATTR_CONV_CONVSTRIDEY, &one},
      {MLSS_ATTR_CONV_DILATIONX, &one},
      {MLSS_ATTR_CONV_DILATIONY, &one},
      {MLSS_ATTR_CONV_INPUTSTRIDEX, &one},
      {MLSS_ATTR_CONV_INPUTSTRIDEY, &one},
      {MLSS_ATTR_CONV_FILTERSTRIDEX, &one},
      {MLSS_ATTR_CONV_FILTERSTRIDEY, &one},
      {MLSS_ATTR_CONV_GROUPS, &one},
      {MLSS_ATTR_CONV_HASBIAS, &hasBias},
      {MLSS_ATTR_CONV_CROSSCORRELATION, &crossCorrelation},
      {MLSS_ATTR_CONV_BACKWARD, &backward},
      {MLSS_ATTR_CONV_DNSTRIDE, &inputNStride},
      {MLSS_ATTR_CONV_DCSTRIDE, &inputCStride},
      {MLSS_ATTR_CONV_DHSTRIDE, &problem.w},
      {MLSS_ATTR_CONV_FKSTRIDE, &filterKStride},
      {MLSS_ATTR_CONV_FCSTRIDE, &filterCStride},
      {MLSS_ATTR_CONV_FRSTRIDE, &kernelSize},
      {MLSS_ATTR_CONV_FSSTRIDE, &one},
      {MLSS_ATTR_CONV_ONSTRIDE, &outputNStride},
      {MLSS_ATTR_CONV_OKSTRIDE, &outputKStride},
      {MLSS_ATTR_CONV_OHSTRIDE, &problem.outW},
      {MLSS_ATTR_CONV_DOFFSET, &zero},
      {MLSS_ATTR_CONV_FOFFSET, &zero},
      {MLSS_ATTR_CONV_OOFFSET, &zero},
      {MLSS_ATTR_CONV_BOFFSET, &zero},
      {MLSS_ATTR_CONV_DATATYPE, &dataType},
      {MLSS_ATTR_CONV_PRECISION, &precision},
      {MLSS_ATTR_CONV_ACTIVATION, &activation},
  };
  for (auto [parameter, value] : parameters)
    if (mlss().setParameterByEnum(&context, opName, parameter, value) !=
        MLSS_SUCCESS)
      return std::nullopt;

  MLSSbinary *binaries = nullptr;
  MLSSsize numBinaries = 0;
  if (mlss().getBinaries(
          context,
          mlss().makeBinaryQuery(MLSS_BINARY_KIND_HSA_NON_RELOCATABLE, backend,
                                 false),
          &binaries, &numBinaries) != MLSS_SUCCESS)
    return std::nullopt;
  for (const MLSSbinary &binary : llvm::ArrayRef(binaries, numBinaries))
    if (std::optional<WinogradKernel> kernel =
            packKernel(binary, problem.hasBias, gfx))
      return kernel;
  return std::nullopt;
}

/// The first Winograd kernel for `problem` on `arch` (this machine's GPU when
/// empty), in AMDMLSS's own backend order.
std::optional<WinogradKernel> selectKernel(StringRef arch,
                                           const WinogradProblem &problem) {
  std::lock_guard<std::mutex> lock(amdmlssMutex());
  std::string gfx = arch.split(':').first.str();
  if (gfx.empty()) {
    std::optional<WinogradDevice> device = queryDevice();
    if (!device)
      return std::nullopt;
    gfx = device->gfx;
  }
  for (MLSSsupportedBackends backend :
       {MLSS_BACKEND_WINOGRAD_RAGE, MLSS_BACKEND_WINOGRAD_FURY,
        MLSS_BACKEND_WINOGRAD_BASE})
    if (std::optional<WinogradKernel> kernel =
            queryBackend(gfx, problem, backend))
      return kernel;
  // A declined query leaves its status as the last error; clear it so a later
  // unrelated AMDMLSS caller does not read it.
  (void)mlss().getLastError();
  return std::nullopt;
}

#endif // HIPDNN_EP_ENABLE_AMDMLSS

struct ConvertConvToWinogradPass
    : public impl::ConvertConvToWinogradPassBase<ConvertConvToWinogradPass> {
  using Base::Base;

  void runOnOperation() override {
#ifdef HIPDNN_EP_ENABLE_AMDMLSS
    {
      std::lock_guard<std::mutex> lock(amdmlssMutex());
      std::string error;
      if (!loadAmdmlss(error)) {
        getOperation().emitError(error);
        return signalPassFailure();
      }
    }
    SmallVector<ConvOp> convs;
    getOperation().walk([&](ConvOp conv) { convs.push_back(conv); });

    std::map<WinogradProblem, std::optional<WinogradKernel>> selected;
    for (ConvOp conv : convs) {
      std::optional<WinogradProblem> problem = matchProblem(conv);
      if (!problem)
        continue;
      auto [entry, inserted] = selected.try_emplace(*problem);
      if (inserted)
        entry->second = selectKernel(arch, *problem);
      if (!entry->second)
        continue;
      rewrite(conv, *entry->second);
    }
#else
    getOperation().emitError("hip-convert-conv-to-winograd needs a build with "
                             "HIPDNN_EP_ENABLE_AMDMLSS=ON");
    signalPassFailure();
#endif
  }

  static void rewrite(ConvOp conv, const WinogradKernel &kernel) {
    OpBuilder builder(conv);
    Location loc = conv.getLoc();
    // Scratch buffers are byte tensors the kernel writes, like the output:
    // tensor.empty bufferizes to an allocation that hip-pool-allocs pools.
    SmallVector<Type> resultTypes(conv->getResultTypes());
    SmallVector<Value, 2> scratch;
    SmallVector<bool, 2> zeroInit;
    for (const WinogradScratch &buffer : kernel.scratch) {
      auto type = RankedTensorType::get({buffer.bytes}, builder.getI8Type());
      scratch.push_back(tensor::EmptyOp::create(builder, loc, type.getShape(),
                                                type.getElementType()));
      resultTypes.push_back(type);
      zeroInit.push_back(buffer.zeroInit);
    }
    auto winograd = WinogradConvOp::create(
        builder, loc, resultTypes, conv.getCtx(), conv.getInput(),
        conv.getWeights(), conv.getBias(), conv.getOutput(), scratch,
        kernel.codeObject, kernel.kernelName, kernel.gridSize, kernel.blockSize,
        kernel.kernargs, kernel.pointerOffsets, zeroInit);
    conv->replaceAllUsesWith(
        winograd->getResults().take_front(conv->getNumResults()));
    conv->erase();
  }
};

} // namespace

std::string resolveWinogradDeviceTarget() {
#ifdef HIPDNN_EP_ENABLE_AMDMLSS
  std::lock_guard<std::mutex> lock(amdmlssMutex());
  std::string error;
  if (!loadAmdmlss(error))
    return "";
  std::optional<WinogradDevice> device = queryDevice();
  if (!device)
    return "";
  return device->gfx + "+cu=" + std::to_string(device->numCUs);
#else
  return "";
#endif
}

} // namespace hip
} // namespace mlir
