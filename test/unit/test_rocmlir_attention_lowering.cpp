/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// hip.multi_head_attention inside a rocMLIR kernel, compiled for gfx1151
// without a GPU. Every form rockAttentionUnsupportedReason accepts has to
// become one TOSA attention op in convert-hip-to-tosa and has to
// leave the rocMLIR high-level pipeline as exactly one rock.attention that
// carries the operation's features natively (causal, lastValidKVIndex, f32
// softmax), and has to compile to a kernel binary. Every form outside the
// supported set has to be refused with a reason.

#include "hip/Compiler/RocMlir/RocMlirKernelCompiler.h"
#include "hip/Conversion/HipToTosa/HipToTosaLegality.h"
#include "hip/Dialect/Hip/IR/AttentionDesc.h"
#include "hip/Dialect/Hip/IR/HipDialect.h"
#include "hip/Dialect/Hip/Transforms/Passes.h"
#include "hip/InitAllPasses.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Pass/PassManager.h"

#include "llvm/ADT/StringRef.h"
#include "llvm/ADT/Twine.h"
#include "llvm/Support/raw_ostream.h"

#include <optional>
#include <string>
#include <vector>

namespace {

int g_checks = 0;
int g_failures = 0;

void check(bool cond, const llvm::Twine &what) {
  ++g_checks;
  if (cond) {
    llvm::outs() << "[ OK ] " << what << "\n";
    return;
  }
  llvm::errs() << "[FAIL] " << what << "\n";
  ++g_failures;
}

/// One hip.multi_head_attention as the only operation of a rocMLIR kernel.
/// An empty operand type leaves the operand out.
struct Form {
  std::string name;
  std::string query, key, value, bias, keyPaddingMask, attentionBias;
  std::string pastKey, pastValue, pastSequenceLength, cacheIndirection;
  std::string rowIds, colIds;
  std::string output, presentKey, presentValue, qk;
  std::string attrs = "num_heads = 2 : i64";

  // What the high-level IR has to show.
  bool causal = false;
  bool lastValidKVIndex = false;
  /// Inputs of the pre-softmax body besides the scores.
  unsigned scoreInputs = 0;

  static constexpr unsigned kNumInputs = 12;

  std::vector<std::string> operandTypes() const {
    return {query,
            key,
            value,
            bias,
            keyPaddingMask,
            attentionBias,
            pastKey,
            pastValue,
            pastSequenceLength,
            cacheIndirection,
            rowIds,
            colIds,
            output,
            presentKey,
            presentValue,
            qk};
  }

  /// The kernel @rocMlir0 and a @main_graph that dispatches to it.
  std::string module() const {
    std::string arguments;
    std::string inputs;
    std::string inputTypes;
    std::string operands = "%ctx";
    std::string types = "!hip.context";
    std::string segments = "1";
    std::string destinations;
    std::string results;
    const std::vector<std::string> all = operandTypes();
    for (unsigned index = 0; index < all.size(); ++index) {
      const std::string &type = all[index];
      segments += type.empty() ? ", 0" : ", 1";
      if (type.empty())
        continue;
      const std::string name = "%a" + std::to_string(index);
      operands += ", " + name;
      types += ", " + type;
      if (index < kNumInputs) {
        arguments += (arguments.empty() ? "" : ", ") + name + ": " + type;
        inputs += (inputs.empty() ? "" : ", ") + name;
        inputTypes += (inputTypes.empty() ? "" : ", ") + type;
      } else {
        destinations += "  " + name + " = tensor.empty() : " + type + "\n";
        results += (results.empty() ? "" : ", ") + type;
      }
    }
    return "func.func @rocMlir0(" + arguments + ") -> " + output +
           " attributes {rock.arch = \"gfx1151\", rock.kernel} {\n"
           "  %ctx = ub.poison : !hip.context\n" +
           destinations + "  %r:" + std::to_string(numResults()) +
           " = \"hip.multi_head_attention\"(" + operands +
           ") {operandSegmentSizes = array<i32: " + segments + ">, " + attrs +
           "} : (" + types + ") -> (" + results +
           ")\n  return %r#0 : " + output +
           "\n}\n"
           "func.func @main_graph(%ctx: !hip.context, " +
           arguments + ") -> " + output +
           " {\n"
           "  %e = tensor.empty() : " +
           output + "\n  %r = hip.rocmlir(%ctx) @rocMlir0 ins(" + inputs +
           " : " + inputTypes + ") outs(%e : " + output + ") : " + output +
           "\n  return %r : " + output + "\n}\n";
  }

  unsigned numResults() const {
    return 1 + !presentKey.empty() + !presentValue.empty() + !qk.empty();
  }
};

/// Self-attention on separate [B, S, D] operands: B = 2, S = L = 8, N = 2,
/// D = Dv = 32.
Form selfAttention(const std::string &name,
                   const std::string &element = "f16") {
  Form form;
  form.name = name;
  const std::string type = "tensor<2x8x32x" + element + ">";
  form.query = form.key = form.value = form.output = type;
  return form;
}

std::vector<Form> supportedForms() {
  std::vector<Form> forms;
  forms.push_back(selfAttention("plain f16"));
  forms.push_back(selfAttention("f32", "f32"));
  forms.push_back(selfAttention("bf16", "bf16"));

  // B = 2, S = 4, L = 6, N = 2, D = 32, Dv = 48.
  Form cross;
  cross.name = "cross attention, S != L and Dv != D";
  cross.query = "tensor<2x4x32xf16>";
  cross.key = "tensor<2x6x32xf16>";
  cross.value = "tensor<2x6x48xf16>";
  cross.output = "tensor<2x4x48xf16>";
  forms.push_back(cross);

  Form oneHead = selfAttention("one head");
  oneHead.attrs = "num_heads = 1 : i64";
  forms.push_back(oneHead);

  Form scaled = selfAttention("explicit scale");
  scaled.attrs += ", scale = 5.000000e-01 : f32";
  forms.push_back(scaled);

  Form unitScale = selfAttention("f32, scale 1", "f32");
  unitScale.attrs += ", scale = 1.000000e+00 : f32";
  forms.push_back(unitScale);

  Form projected = selfAttention("projection bias");
  projected.bias = "tensor<96xf16>";
  forms.push_back(projected);

  Form projectedCross = cross;
  projectedCross.name = "projection bias, Dv != D";
  projectedCross.bias = "tensor<112xf16>";
  forms.push_back(projectedCross);

  for (const char *shape : {"2x2", "1x1", "2x1", "1x2"}) {
    Form biased = selfAttention(std::string("attention_bias ") + shape);
    biased.attentionBias = std::string("tensor<") + shape + "x8x8xf16>";
    biased.scoreInputs = 1;
    forms.push_back(biased);
  }

  Form biasedF32 = selfAttention("attention_bias f32", "f32");
  biasedF32.attentionBias = "tensor<1x2x8x8xf32>";
  biasedF32.scoreInputs = 1;
  forms.push_back(biasedF32);

  // A filter value that masks (at most -10000, the default too) drops the
  // keys behind the length, which is what lastValidKVIndex does. A smaller
  // filter value is added to the scores as a term.
  Form lengths = selfAttention("lengths, filter value -inf: lastValidKVIndex");
  lengths.keyPaddingMask = "tensor<2xi32>";
  lengths.attrs += ", mask_filter_value = 0xFF800000 : f32";
  lengths.lastValidKVIndex = true;
  forms.push_back(lengths);

  Form lengthsDefault =
      selfAttention("lengths, default filter value: lastValidKVIndex");
  lengthsDefault.keyPaddingMask = "tensor<2xi32>";
  lengthsDefault.lastValidKVIndex = true;
  forms.push_back(lengthsDefault);

  Form lengthsSoft = selfAttention("lengths, filter value -100: term");
  lengthsSoft.keyPaddingMask = "tensor<2xi32>";
  lengthsSoft.attrs += ", mask_filter_value = -1.000000e+02 : f32";
  lengthsSoft.scoreInputs = 1;
  forms.push_back(lengthsSoft);

  Form perKey = selfAttention("mask per key");
  perKey.keyPaddingMask = "tensor<2x8xi32>";
  perKey.scoreInputs = 1;
  forms.push_back(perKey);

  Form perQueryKey = cross;
  perQueryKey.name = "mask per query and key, S != L";
  perQueryKey.keyPaddingMask = "tensor<2x4x6xi32>";
  perQueryKey.scoreInputs = 1;
  forms.push_back(perQueryKey);

  Form causal = selfAttention("causal");
  causal.attrs += ", unidirectional = 1 : i64";
  causal.causal = true;
  forms.push_back(causal);

  // A single query sees every key: the unidirectional attribute asks for no
  // mask, also with more keys than queries.
  Form causalOneQuery;
  causalOneQuery.name = "unidirectional with one query";
  causalOneQuery.query = causalOneQuery.output = "tensor<2x1x32xf16>";
  causalOneQuery.key = causalOneQuery.value = "tensor<2x8x32xf16>";
  causalOneQuery.attrs += ", unidirectional = 1 : i64";
  forms.push_back(causalOneQuery);

  // The causal mask is the kernel's next to every mask: the lengths stay the
  // last valid key, and flags are a term of the padding alone.
  Form causalLengths = selfAttention("causal and lengths");
  causalLengths.keyPaddingMask = "tensor<2xi32>";
  causalLengths.attrs += ", unidirectional = 1 : i64";
  causalLengths.causal = true;
  causalLengths.lastValidKVIndex = true;
  forms.push_back(causalLengths);

  Form causalLengthsNegInf = selfAttention("causal and lengths, -inf filter");
  causalLengthsNegInf.keyPaddingMask = "tensor<2xi32>";
  causalLengthsNegInf.attrs +=
      ", unidirectional = 1 : i64, mask_filter_value = 0xFF800000 : f32";
  causalLengthsNegInf.causal = true;
  causalLengthsNegInf.lastValidKVIndex = true;
  forms.push_back(causalLengthsNegInf);

  Form causalFlagsLowest = selfAttention("causal and flags, lowest filter");
  causalFlagsLowest.keyPaddingMask = "tensor<2x8xi32>";
  causalFlagsLowest.attrs +=
      ", unidirectional = 1 : i64, mask_filter_value = 0xFF7FFFFF : f32";
  causalFlagsLowest.causal = true;
  causalFlagsLowest.scoreInputs = 1;
  forms.push_back(causalFlagsLowest);

  Form causalBias = selfAttention("causal and attention_bias");
  causalBias.attentionBias = "tensor<2x2x8x8xf16>";
  causalBias.attrs += ", unidirectional = 1 : i64";
  causalBias.causal = true;
  causalBias.scoreInputs = 1;
  forms.push_back(causalBias);

  Form packedQKV;
  packedQKV.name = "packed QKV";
  packedQKV.query = "tensor<2x8x2x3x16xf16>";
  packedQKV.output = "tensor<2x8x32xf16>";
  forms.push_back(packedQKV);

  Form packedQKVBias = packedQKV;
  packedQKVBias.name = "packed QKV with projection bias";
  packedQKVBias.bias = "tensor<96xf16>";
  forms.push_back(packedQKVBias);

  Form packedKV;
  packedKV.name = "packed KV";
  packedKV.query = "tensor<2x4x32xf16>";
  packedKV.key = "tensor<2x6x2x2x16xf16>";
  packedKV.output = "tensor<2x4x32xf16>";
  forms.push_back(packedKV);

  // K and V split into heads: [B, N, L, H] and [B, N, L, Hv].
  Form headSplit;
  headSplit.name = "K and V split into heads";
  headSplit.query = "tensor<2x4x32xf16>";
  headSplit.key = "tensor<2x2x6x16xf16>";
  headSplit.value = "tensor<2x2x6x24xf16>";
  headSplit.output = "tensor<2x4x48xf16>";
  forms.push_back(headSplit);

  Form headSplitBias = headSplit;
  headSplitBias.name = "K and V split into heads, projection bias on Q";
  headSplitBias.bias = "tensor<112xf16>";
  forms.push_back(headSplitBias);

  Form combined = selfAttention("bias, attention_bias, mask per key, causal");
  combined.bias = "tensor<96xf16>";
  combined.attentionBias = "tensor<1x2x8x8xf16>";
  combined.keyPaddingMask = "tensor<2x8xi32>";
  combined.attrs += ", unidirectional = 1 : i64";
  combined.causal = true;
  combined.scoreInputs = 2;
  forms.push_back(combined);

  Form combinedLengths =
      selfAttention("bias, attention_bias, lengths, causal, f32", "f32");
  combinedLengths.bias = "tensor<96xf32>";
  combinedLengths.attentionBias = "tensor<2x2x8x8xf32>";
  combinedLengths.keyPaddingMask = "tensor<2xi32>";
  combinedLengths.attrs +=
      ", unidirectional = 1 : i64, mask_filter_value = 0xFF800000 : f32";
  combinedLengths.causal = true;
  combinedLengths.lastValidKVIndex = true;
  combinedLengths.scoreInputs = 1;
  forms.push_back(combinedLengths);

  // B = 2, S = L = 128, N = 12, D = Dv = 768.
  Form encoder;
  encoder.name = "encoder layer size with lengths";
  encoder.query = encoder.key = encoder.value = encoder.output =
      "tensor<2x128x768xf16>";
  encoder.keyPaddingMask = "tensor<2xi32>";
  encoder.attrs = "num_heads = 12 : i64, mask_filter_value = 0xFF800000 : f32";
  encoder.lastValidKVIndex = true;
  forms.push_back(encoder);

  // B = 1, S = 1, L = 384, N = 8, D = Dv = 512: one query over many keys.
  Form oneQuery;
  oneQuery.name = "one query over 384 keys, mask per key";
  oneQuery.query = oneQuery.output = "tensor<1x1x512xf16>";
  oneQuery.key = oneQuery.value = "tensor<1x384x512xf16>";
  oneQuery.keyPaddingMask = "tensor<1x384xi32>";
  oneQuery.attrs = "num_heads = 8 : i64";
  oneQuery.scoreInputs = 1;
  forms.push_back(oneQuery);
  return forms;
}

struct Refused {
  Form form;
  /// A part of the reason that names the unsupported feature.
  std::string reasonPart;
};

std::vector<Refused> unsupportedForms() {
  std::vector<Refused> forms;

  Form dynamicBatch = selfAttention("dynamic batch");
  dynamicBatch.query = dynamicBatch.key = dynamicBatch.value =
      "tensor<?x8x32xf16>";
  forms.push_back({dynamicBatch, "dynamic shape"});

  Form dynamicMask = selfAttention("dynamic mask");
  dynamicMask.keyPaddingMask = "tensor<?xi32>";
  forms.push_back({dynamicMask, "dynamic shape"});

  Form present = selfAttention("present results");
  present.presentKey = present.presentValue = "tensor<2x2x8x16xf16>";
  forms.push_back({present, "present_key"});

  Form scores = selfAttention("qk result");
  scores.qk = "tensor<2x2x8x8xf16>";
  forms.push_back({scores, "qk"});

  Form past = selfAttention("past");
  past.pastKey = past.pastValue = "tensor<2x2x3x16xf16>";
  forms.push_back({past, "cache"});

  Form sharedBuffer = selfAttention("shared buffer");
  sharedBuffer.pastKey = sharedBuffer.pastValue = "tensor<2x2x32x16xf16>";
  sharedBuffer.presentKey = sharedBuffer.presentValue = "tensor<2x2x32x16xf16>";
  sharedBuffer.pastSequenceLength = "tensor<1xi32>";
  forms.push_back({sharedBuffer, "present_key"});

  Form beams = selfAttention("cache_indirection");
  beams.cacheIndirection = "tensor<1x2x8xi32>";
  forms.push_back({beams, "cache_indirection"});

  Form ids = selfAttention("id mask");
  ids.rowIds = ids.colIds = "tensor<8xi64>";
  forms.push_back({ids, "id mask"});

  Form offsets = selfAttention("lengths and offsets");
  offsets.keyPaddingMask = "tensor<8xi32>";
  forms.push_back({offsets, "lengths and offsets"});

  Form unsignedMask = selfAttention("unsigned mask");
  unsignedMask.keyPaddingMask = "tensor<2x8xui32>";
  forms.push_back({unsignedMask, "signless i32"});

  // The last query of the operation sees every key, which the kernel's
  // causal mask does not express for S != L.
  Form causalCross;
  causalCross.name = "causal with S != L";
  causalCross.query = causalCross.output = "tensor<2x4x32xf16>";
  causalCross.key = causalCross.value = "tensor<2x6x32xf16>";
  causalCross.attrs += ", unidirectional = 1 : i64";
  forms.push_back({causalCross, "as many queries as keys"});
  return forms;
}

mlir::OwningOpRef<mlir::ModuleOp> parse(mlir::MLIRContext &context,
                                        const Form &form) {
  mlir::OwningOpRef<mlir::ModuleOp> module =
      mlir::parseSourceString<mlir::ModuleOp>(form.module(), &context);
  check(static_cast<bool>(module), form.name + ": module parses");
  return module;
}

/// The reason the support rule gives for the operation in `module`, empty
/// when a kernel takes the operation; nullopt when the operation is not
/// described.
std::optional<std::string> unsupportedReason(mlir::ModuleOp module) {
  mlir::hip::MultiHeadAttentionOp op;
  module.walk([&](mlir::hip::MultiHeadAttentionOp found) { op = found; });
  if (!op)
    return std::nullopt;
  mlir::FailureOr<mlir::hip::AttentionDesc> desc =
      mlir::hip::describeAttention(op);
  if (mlir::failed(desc))
    return std::nullopt;
  return mlir::hip::rockAttentionUnsupportedReason(*desc).value_or("");
}

unsigned countOps(mlir::ModuleOp module, llvm::StringRef name) {
  unsigned count = 0;
  module.walk([&](mlir::Operation *op) {
    if (op->getName().getStringRef() == name)
      ++count;
  });
  return count;
}

/// The number of `otherIns` operands of the rock.attention printed in `ir`.
unsigned countScoreInputs(llvm::StringRef ir) {
  size_t begin = ir.find("otherIns(");
  if (begin == llvm::StringRef::npos)
    return 0;
  llvm::StringRef operands = ir.substr(begin).split(" : ").first;
  return operands.count('%');
}

void testSupported(mlir::MLIRContext &context, const Form &form) {
  mlir::OwningOpRef<mlir::ModuleOp> module = parse(context, form);
  if (!module)
    return;
  std::optional<std::string> reason = unsupportedReason(*module);
  check(reason && reason->empty(),
        form.name + ": accepted by the predicate" +
            (reason && !reason->empty() ? " (" + *reason + ")" : ""));
  if (!reason || !reason->empty())
    return;
  mlir::OwningOpRef<mlir::ModuleOp> embedded = module->clone();

  mlir::OwningOpRef<mlir::ModuleOp> kernels =
      mlir::hip::takeRocMlirKernelsAsTosaModule(*module, "gfx1151");
  check(static_cast<bool>(kernels), form.name + ": kernel lowered");
  if (!kernels)
    return;
  check(countOps(*kernels, "hip.multi_head_attention") == 0 &&
            countOps(*kernels, "tosa.custom") == 1 &&
            countOps(*kernels, "rock.attention") == 0 &&
            countOps(*kernels, "tosa.matmul") == 0,
        form.name + ": one TOSA attention op replaces the operation");
  mlir::OwningOpRef<mlir::ModuleOp> single =
      mlir::hip::takeRocMlirKernelModule(*kernels, "rocMlir0");
  if (!single) {
    check(false, form.name + ": kernel split out");
    return;
  }

  mlir::hip::CompiledKernel highLevel;
  bool ok =
      mlir::hip::runRocMlirOnKernel(*single, "gfx1151",
                                    /*stopAfterHighLevel=*/true, highLevel);
  check(ok, form.name + ": high-level pipeline");
  if (!ok)
    return;
  llvm::StringRef ir = highLevel.highLevelMlir;
  const int failuresBefore = g_failures;
  check(countOps(*single, "rock.attention") == 1 &&
            countOps(*single, "rock.gemm") == 0 &&
            countOps(*single, "tosa.matmul") == 0,
        form.name + ": high level holds one rock.attention and no gemm");
  check(ir.contains(" causal\n") == form.causal,
        form.name + (form.causal ? ": causal attribute" : ": not causal"));
  check(ir.contains("lastValidKVIndex = (") == form.lastValidKVIndex,
        form.name + (form.lastValidKVIndex ? ": lastValidKVIndex operand"
                                           : ": no lastValidKVIndex"));
  check(ir.contains("softmaxType = f32"), form.name + ": softmax in f32");
  check(countScoreInputs(ir) == form.scoreInputs,
        form.name + ": " + llvm::Twine(form.scoreInputs) +
            " pre-softmax input(s)");
  if (g_failures != failuresBefore)
    llvm::errs() << ir << "\n";

  mlir::hip::CompiledKernel compiled;
  ok = mlir::hip::compileRocMlirDefaultPerfConfig(*single, "gfx1151", compiled);
  check(ok && !compiled.binary.empty() && compiled.gridSize > 0 &&
            compiled.blockSize > 0,
        form.name + ": default compile yields a binary and launch geometry");

  // The same kernel through the entry point of the execution provider.
  mlir::hip::RocMlirEmbedOptions options;
  options.arch = "gfx1151";
  bool embeddedOk = mlir::succeeded(
      mlir::hip::compileAndEmbedRocMlirKernels(*embedded, options));
  bool hasBinary = false;
  embedded->walk([&](mlir::hip::RocMlirOp dispatch) {
    hasBinary = !dispatch.getKernelBinary().empty();
  });
  check(embeddedOk && hasBinary, form.name + ": dispatch carries the binary");
}

void testUnsupported(mlir::MLIRContext &context, const Refused &refused) {
  const Form &form = refused.form;
  mlir::OwningOpRef<mlir::ModuleOp> module = parse(context, form);
  if (!module)
    return;
  std::optional<std::string> reason = unsupportedReason(*module);
  check(reason && llvm::StringRef(*reason).contains(refused.reasonPart),
        form.name + ": refused, reason \"" + reason.value_or("<undescribed>") +
            "\" names \"" + refused.reasonPart + "\"");

  // A refused operation inside a kernel fails convert-hip-to-tosa and stays
  // as it is.
  mlir::ScopedDiagnosticHandler quiet(
      &context, [](mlir::Diagnostic &) { return mlir::success(); });
  mlir::PassManager pm(&context);
  pm.addNestedPass<mlir::func::FuncOp>(mlir::hip::createConvertHipToTosaPass());
  check(mlir::failed(pm.run(*module)) &&
            countOps(*module, "hip.multi_head_attention") == 1 &&
            countOps(*module, "tosa.custom") == 0,
        form.name + ": the kernel conversion fails and changes nothing");
}

} // namespace

int main() {
  mlir::MLIRContext context;
  mlir::DialectRegistry registry;
  hip::compiler::registerAllDialects(registry);
  context.appendDialectRegistry(registry);
  mlir::hip::registerRocMlirDialects(context);

  for (const Form &form : supportedForms())
    testSupported(context, form);
  for (const Refused &refused : unsupportedForms())
    testUnsupported(context, refused);

  if (g_failures) {
    llvm::errs() << g_failures << " of " << g_checks << " check(s) failed\n";
    return 1;
  }
  llvm::outs() << "rocmlir attention lowering passed (" << g_checks
               << " checks)\n";
  return 0;
}
