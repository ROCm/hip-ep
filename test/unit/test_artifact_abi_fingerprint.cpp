/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// GPU-free checks of the artifact ABI fingerprint: which module changes move
// the runtime interface digest and which do not, schema normalization, and how
// two fingerprints are compared before the custom op loads an artifact.

#include "hip/Compiler/AbiFingerprintCore.h"
#include "hip/Compiler/ArtifactAbiFingerprint.h"

#include "llvm/AsmParser/Parser.h"
#include "llvm/Bitcode/BitcodeWriter.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/Module.h"
#include "llvm/Support/MemoryBufferRef.h"
#include "llvm/Support/SourceMgr.h"
#include "llvm/Support/raw_ostream.h"

#include <memory>
#include <optional>
#include <string>

namespace {

using hip::compiler::composeAbiFingerprint;
using hip::compiler::describeAbiMismatch;
using hip::compiler::hashModuleInterface;
using hip::compiler::hashSchemaText;

int g_failures = 0;

void check(bool cond, llvm::StringRef what) {
  if (cond) {
    llvm::outs() << "[ OK ] " << what << "\n";
    return;
  }
  llvm::errs() << "[FAIL] " << what << "\n";
  ++g_failures;
}

// The runtime the other modules are compared against: two C entry points, a
// mangled C++ helper, an internal helper and an exported global.
constexpr const char *kBase = R"(
@hipdnn_ep_flag = global i32 0
define i32 @wrap_add(ptr %state, ptr %a, i64 %n) {
  ret i32 0
}
define void @hipdnn_ep_runtime_begin_compute(ptr %state) {
  ret void
}
define i32 @_ZN6helper3sumEi(i32 %x) {
  ret i32 %x
}
define internal i32 @local_helper(i32 %x) {
  ret i32 %x
}
declare ptr @malloc(i64)
)";

std::string digestOf(const char *ir) {
  llvm::LLVMContext context;
  llvm::SMDiagnostic diag;
  std::unique_ptr<llvm::Module> module =
      llvm::parseAssemblyString(ir, diag, context);
  if (!module) {
    std::string message;
    llvm::raw_string_ostream os(message);
    diag.print("test", os);
    llvm::errs() << message;
    ++g_failures;
    return "<unparsable>";
  }
  return hashModuleInterface(*module);
}

void testInterfaceDigest() {
  const std::string base = digestOf(kBase);
  check(base.size() == 16, "digest is 16 hex digits");
  check(digestOf(kBase) == base, "digest is deterministic");

  check(digestOf(R"(
define void @hipdnn_ep_runtime_begin_compute(ptr %s) {
  ret void
}
declare ptr @malloc(i64)
define internal i32 @local_helper(i32 %x) {
  ret i32 %x
}
define i32 @_ZN6helper3sumEi(i32 %x) {
  ret i32 %x
}
define i32 @wrap_add(ptr %state, ptr %a, i64 %n) {
  ret i32 0
}
@hipdnn_ep_flag = global i32 0
)") == base,
        "definition order and parameter names do not matter");

  check(digestOf(R"(
@hipdnn_ep_flag = global i32 7
define i32 @wrap_add(ptr %state, ptr %a, i64 %n) nounwind {
  %r = trunc i64 %n to i32
  ret i32 %r
}
define void @hipdnn_ep_runtime_begin_compute(ptr noundef %state) {
  ret void
}
define i32 @_ZN6helper3sumEi(i32 %x) {
  ret i32 %x
}
define internal i32 @local_helper(i32 %x) {
  ret i32 %x
}
declare ptr @malloc(i64)
)") == base,
        "bodies, attributes and initializers do not change the digest");

  check(digestOf((std::string(kBase) + R"(
define internal void @another_local() {
  ret void
}
define i32 @_ZN6helper4moreEv() {
  ret i32 0
}
declare void @free(ptr)
@llvm.used = appending global [1 x ptr] [ptr @wrap_add], section "llvm.metadata"
)")
                     .c_str()) == base,
        "internal, mangled, declared and llvm.* symbols do not change it");

  check(digestOf((std::string(kBase) + R"(
define linkonce_odr hidden void @__clang_call_terminate(ptr %e) {
  ret void
}
define weak_odr i32 @__local_stdio_printf_options() {
  ret i32 0
}
)")
                     .c_str()) == base,
        "linkonce_odr/weak_odr copies (target-specific) do not change it");

  check(digestOf(R"(
@hipdnn_ep_flag = global i32 0
define i32 @wrap_add(ptr %state, ptr %a, i32 %n) {
  ret i32 0
}
define void @hipdnn_ep_runtime_begin_compute(ptr %state) {
  ret void
}
)") != base,
        "a changed parameter type changes the digest");

  check(digestOf(R"(
@hipdnn_ep_flag = global i32 0
define i32 @wrap_add(ptr %state, ptr %a, i64 %n, i64 %m) {
  ret i32 0
}
define void @hipdnn_ep_runtime_begin_compute(ptr %state) {
  ret void
}
)") != base,
        "an added parameter changes the digest");

  check(digestOf(R"(
@hipdnn_ep_flag = global i32 0
define i32 @wrap_sum(ptr %state, ptr %a, i64 %n) {
  ret i32 0
}
define void @hipdnn_ep_runtime_begin_compute(ptr %state) {
  ret void
}
)") != base,
        "a renamed export changes the digest");

  check(digestOf((std::string(kBase) + R"(
define i32 @wrap_mul(ptr %state) {
  ret i32 0
}
)")
                     .c_str()) != base,
        "an added export changes the digest");

  check(digestOf(R"(
@hipdnn_ep_flag = global i64 0
define i32 @wrap_add(ptr %state, ptr %a, i64 %n) {
  ret i32 0
}
define void @hipdnn_ep_runtime_begin_compute(ptr %state) {
  ret void
}
)") != base,
        "a changed exported global type changes the digest");
}

void testBitcodeDigest() {
  llvm::LLVMContext context;
  llvm::SMDiagnostic diag;
  auto module = llvm::parseAssemblyString(kBase, diag, context);
  std::string bytes;
  llvm::raw_string_ostream os(bytes);
  llvm::WriteBitcodeToFile(*module, os);
  os.flush();

  std::string error;
  auto digest = hip::compiler::hashBitcodeInterface(
      llvm::MemoryBufferRef(bytes, "base.bc"), error);
  check(digest && *digest == digestOf(kBase),
        "lazily read bitcode has the same digest as the parsed module");

  auto bad = hip::compiler::hashBitcodeInterface(
      llvm::MemoryBufferRef("not bitcode", "bad.bc"), error);
  check(!bad && !error.empty(), "unparsable bitcode reports an error");
}

void testSchemaDigest() {
  const std::string base = hashSchemaText("table T {\n  a: int32;\n}\n");
  check(hashSchemaText("// header\ntable T {   a: int32; // field\n}") == base,
        "line comments and whitespace do not change the schema digest");
  check(hashSchemaText("/* block */ table T { a: int32; }") == base,
        "block comments do not change the schema digest");
  check(hashSchemaText("table T{a:int32;}") == base,
        "whitespace next to punctuation does not change the schema digest");
  check(hashSchemaText("table U { a: int32; }") != base &&
            hashSchemaText("tableT { a: int32; }") != base,
        "whitespace between words still separates them");
  check(hashSchemaText("table T { shape:[int64]; }") ==
            hashSchemaText("table T { shape: [ int64 ] ; }"),
        "spacing inside a vector type does not change the schema digest");
  check(hashSchemaText("table T { a: int64; }") != base,
        "a changed field type changes the schema digest");
  check(hashSchemaText("table T { a: int32; b: int32; }") != base,
        "an added field changes the schema digest");
  check(hip::compiler::normalizeSchemaText(
            "attribute \"x  // not a comment\";") ==
            "attribute\"x  // not a comment\";",
        "string literals are kept verbatim");
}

void testMismatch() {
  const std::string current = composeAbiFingerprint(1, "aa", "bb", "none");
  check(current == "abi1;rt=aa;host=bb;plugins=none", "fingerprint layout");
  check(!describeAbiMismatch(current, current), "equal fingerprints match");

  auto contains = [](const std::optional<std::string> &why,
                     llvm::StringRef needle) {
    return why && llvm::StringRef(*why).contains(needle);
  };
  check(contains(describeAbiMismatch("", current), "no ABI fingerprint"),
        "an empty fingerprint is refused as pre-fingerprinting");
  check(contains(describeAbiMismatch(
                     composeAbiFingerprint(2, "aa", "bb", "none"), current),
                 "epoch"),
        "a different epoch is named");
  check(contains(describeAbiMismatch(
                     composeAbiFingerprint(1, "zz", "bb", "none"), current),
                 "runtime interface"),
        "a different runtime digest is named");
  check(contains(describeAbiMismatch(
                     composeAbiFingerprint(1, "aa", "zz", "none"), current),
                 "boundary struct"),
        "a different host layout is named");
  check(contains(describeAbiMismatch(composeAbiFingerprint(1, "aa", "bb", "cc"),
                                     current),
                 "plugin"),
        "a different plugin digest is named");
  check(contains(describeAbiMismatch(composeAbiFingerprint(2, "zz", "zz", "cc"),
                                     current),
                 "epoch"),
        "the first differing part is the one named");
  check(contains(describeAbiMismatch("garbage", current), "format"),
        "an unrecognized fingerprint is refused");
  check(contains(describeAbiMismatch(current + ";extra=1", current), "parts"),
        "an extra part is refused");
}

} // namespace

int main() {
  testInterfaceDigest();
  testBitcodeDigest();
  testSchemaDigest();
  testMismatch();
  if (g_failures) {
    llvm::errs() << g_failures << " check(s) failed\n";
    return 1;
  }
  llvm::outs() << "all checks passed\n";
  return 0;
}
