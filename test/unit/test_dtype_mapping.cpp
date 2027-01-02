/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// Unit test for onnxElementTypeToMlirDenseElementType (morphizen/mlir-imp).
//
// Regression guard for the QDQ unsigned-integer sign-flip: inline ONNX
// unsigned dense constants (UINT8, UINT16, ...) must import as *unsigned*
// integers (ui8, ui16, ...), not signless. A downstream QDQ dtype classifier
// treats a signless integer as the signed type of the same width, which
// sign-flips any unsigned value >= 2^(width-1) and corrupts DequantizeLinear
// output.
//
// This cannot be a LIT test: hip-mlir-opt has no ONNX-protobuf front end and
// only consumes textual MLIR, so the ONNX-dtype -> MLIR-type mapping is only
// reachable at the C++ layer. Plain main() (no GTest): matches the other
// MLIR-side unit tests and avoids a GTest dependency absent from the compiler
// build.

#include "mlir-constants.hpp"

#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/MLIRContext.h"

#include "llvm/Support/raw_ostream.h"

#include <string>
#include <utility>

// ONNX TensorProto_DataType codes (subset under test).
enum : int {
  ONNX_FLOAT = 1,
  ONNX_UINT8 = 2,
  ONNX_INT8 = 3,
  ONNX_UINT16 = 4,
  ONNX_INT16 = 5,
  ONNX_INT32 = 6,
  ONNX_FLOAT16 = 10,
  ONNX_UINT32 = 12,
  ONNX_UINT64 = 13,
  ONNX_BFLOAT16 = 16,
};

namespace {

int g_failures = 0;

void check(bool cond, llvm::StringRef what) {
  if (cond) {
    llvm::outs() << "[ OK ] " << what << "\n";
  } else {
    llvm::errs() << "[FAIL] " << what << "\n";
    ++g_failures;
  }
}

// Returns the IntegerType for `elem` or nullptr if `elem` is not an integer.
mlir::IntegerType asInt(mlir::Type elem) {
  return mlir::dyn_cast<mlir::IntegerType>(elem);
}

} // namespace

int main() {
  mlir::MLIRContext ctx;
  mlir::OpBuilder builder(&ctx);
  using morphizen::mlir_impl::onnxElementTypeToMlirDenseElementType;
  using morphizen::mlir_impl::onnxElementTypeToMlirElementType;

  // --- The fix: inline UINT16 dense constant must stay UNSIGNED i16 ---------
  {
    auto t = asInt(onnxElementTypeToMlirDenseElementType(ONNX_UINT16, builder));
    check(t && t.getWidth() == 16 && t.isUnsigned(),
          "dense(UINT16) -> unsigned i16 (ui16), not signless i16");
  }

  // --- INT16 must remain SIGNLESS i16 so the QDQ classifier still reads it as
  // signed INT16 (signed integers are unaffected by the fix) -----------------
  {
    auto t = asInt(onnxElementTypeToMlirDenseElementType(ONNX_INT16, builder));
    check(t && t.getWidth() == 16 && t.isSignless(),
          "dense(INT16) -> signless i16 (signed path unchanged)");
  }

  // --- Unsigned 8-bit keeps its unsigned identity (ui8) too; signed INT8 still
  // flattens to signless i8 ---------------------------------------------------
  {
    auto u8 = asInt(onnxElementTypeToMlirDenseElementType(ONNX_UINT8, builder));
    check(u8 && u8.getWidth() == 8 && u8.isUnsigned(),
          "dense(UINT8) -> unsigned i8 (ui8)");
    auto i8 = asInt(onnxElementTypeToMlirDenseElementType(ONNX_INT8, builder));
    check(i8 && i8.getWidth() == 8 && i8.isSignless(),
          "dense(INT8) -> signless i8 (unchanged)");
  }

  // --- Wider signless integers pass through untouched ------------------------
  {
    auto i32 =
        asInt(onnxElementTypeToMlirDenseElementType(ONNX_INT32, builder));
    check(i32 && i32.getWidth() == 32 && i32.isSignless(),
          "dense(INT32) -> signless i32 (unchanged)");
  }

  // --- UINT32 and UINT64 keep their width and sign, in a dense constant too.
  // They were typed f32 before: wrong values, and a wrong size for UINT64 ----
  for (auto [onnxType, width] :
       {std::pair{ONNX_UINT32, 32u}, std::pair{ONNX_UINT64, 64u}}) {
    auto elem = asInt(onnxElementTypeToMlirElementType(onnxType, builder));
    auto dense =
        asInt(onnxElementTypeToMlirDenseElementType(onnxType, builder));
    check(elem && elem.isUnsigned() && elem.getWidth() == width &&
              dense == elem,
          "elem/dense(UINT" + std::to_string(width) + ") -> unsigned integer");
  }

  // --- Non-integer element types are returned untouched ----------------------
  {
    auto f16 = onnxElementTypeToMlirDenseElementType(ONNX_FLOAT16, builder);
    check(f16.isF16() && !asInt(f16), "dense(FLOAT16) -> f16 (unchanged)");
    auto f32 = onnxElementTypeToMlirDenseElementType(ONNX_FLOAT, builder);
    check(f32.isF32() && !asInt(f32), "dense(FLOAT) -> f32 (unchanged)");
  }

  // --- Dense mapping for UINT16 now matches the bare element-type mapping,
  // which already preserved ui16; confirm they agree (inline vs external
  // UINT16 consistency the fix establishes) ----------------------------------
  {
    auto dense = onnxElementTypeToMlirDenseElementType(ONNX_UINT16, builder);
    auto elem = onnxElementTypeToMlirElementType(ONNX_UINT16, builder);
    check(dense == elem, "dense(UINT16) == elem(UINT16) (both ui16)");
  }

  // --- bf16 is not imported yet ---------------------------------------------
  // The importer has no bf16 element type, so a bf16 tensor is typed f32 and no
  // bf16 convolution can reach the runtime from a model. Parts of the
  // convolution kernels are switched off for bf16 for that reason, since
  // nothing could test them. This check is the reminder: it fails when bf16
  // starts being imported, which is when that coverage has to be added.
  {
    const bool elemIsF32 =
        onnxElementTypeToMlirElementType(ONNX_BFLOAT16, builder).isF32();
    const bool denseIsF32 =
        onnxElementTypeToMlirDenseElementType(ONNX_BFLOAT16, builder).isF32();
    if (elemIsF32 && denseIsF32) {
      llvm::outs() << "[ OK ] elem/dense(BFLOAT16) -> f32 (bf16 is not "
                      "imported yet)\n";
    } else {
      llvm::errs()
          << "[FAIL] bf16 is now imported as its own type. Convolution has no "
             "bf16 coverage, and parts of its kernels are switched off for "
             "bf16 because of that. Before accepting this change: add bf16 "
             "rows to the numeric convolution tests (scalar tiles and "
             "split-K), confirm the bf16 kernels are the ones that run (a "
             "model that still imports as f32 passes vacuously), enable bf16 "
             "in the kernel's split-K element-type list, then update this "
             "check.\n";
      ++g_failures;
    }
  }

  if (g_failures == 0) {
    llvm::outs() << "All dtype-mapping checks passed.\n";
    return 0;
  }
  llvm::errs() << g_failures << " dtype-mapping check(s) FAILED.\n";
  return 1;
}
