/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// The problem-cache key must tell a rocMLIR kernel that stores its fused
// result in row-major order apart from one that stores it transposed:
// rocMLIR's tuning problem string is the same for both, and the best tile is
// not (gfx1151 32->2 3x3 conv head: 2x128 is best with an NHWC store, 32x64
// with an NCHW store). GPU-free: only the store path of the module is read.

#include "hip/Compiler/RocMlir/RocMlirAutotune.h"
#include "hip/InitAllPasses.h"

#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/InitRocMLIRDialects.h"
#include "mlir/Parser/Parser.h"

#include "llvm/Support/raw_ostream.h"

#include <string>

namespace {

int g_failures = 0;

void check(bool cond, llvm::StringRef what) {
  if (cond) {
    llvm::outs() << "[ OK ] " << what << "\n";
    return;
  }
  llvm::errs() << "[FAIL] " << what << "\n";
  ++g_failures;
}

// The store path of the thm-v2 576x672 output head as the autotuner sees it:
// the [1, 2, 576, 672] result is flattened in its own row-major order.
constexpr llvm::StringLiteral kRowMajor = R"mlir(
#flat = affine_map<(d0) -> (0, d0 floordiv 387072, (d0 floordiv 672) mod 576, d0 mod 672)>
#tflat = #rock.transform_map<#flat by [<Merge{1, 2, 576, 672} ["dim0"] at [0] -> ["col0", "col1", "col2", "col3"] at [0, 1, 2, 3]>] bounds = [774144] -> [1, 2, 576, 672]>
module {
  func.func @k(%r: tensor<1x2x576x672xf16>, %out: tensor<774144xf16>) -> tensor<774144xf16> attributes {rock.arch = "gfx1151", rock.kernel} {
    %0 = rock.transform %r by #tflat : tensor<1x2x576x672xf16> to tensor<774144xf16>
    %1 = rock.store %0 to %out by set : tensor<774144xf16> -> tensor<774144xf16> to tensor<774144xf16>
    return %1 : tensor<774144xf16>
  }
}
)mlir";

// The same result stored channels-last (a Transpose fused after the conv):
// an NHWC view of it is flattened instead.
constexpr llvm::StringLiteral kChannelsLast = R"mlir(
#perm = affine_map<(d0, d1, d2, d3) -> (d0, d3, d1, d2)>
#tperm = #rock.transform_map<#perm by [<PassThrough ["dim0", "dim1", "dim2", "dim3"] at [0, 1, 2, 3] -> ["dim0", "dim2", "dim3", "dim1"] at [0, 2, 3, 1]>] bounds = [1, 576, 672, 2] -> [1, 2, 576, 672]>
#flat = affine_map<(d0) -> (0, d0 floordiv 1344, (d0 mod 1344) floordiv 2, d0 mod 2)>
#tflat = #rock.transform_map<#flat by [<Merge{1, 576, 672, 2} ["dim0"] at [0] -> ["col0", "col1", "col2", "col3"] at [0, 1, 2, 3]>] bounds = [774144] -> [1, 576, 672, 2]>
module {
  func.func @k(%r: tensor<1x2x576x672xf16>, %out: tensor<774144xf16>) -> tensor<774144xf16> attributes {rock.arch = "gfx1151", rock.kernel} {
    %0 = rock.transform %r by #tperm : tensor<1x2x576x672xf16> to tensor<1x576x672x2xf16>
    %1 = rock.transform %0 by #tflat : tensor<1x576x672x2xf16> to tensor<774144xf16>
    %2 = rock.store %1 to %out by set : tensor<774144xf16> -> tensor<774144xf16> to tensor<774144xf16>
    return %2 : tensor<774144xf16>
  }
}
)mlir";

// The thf-v4 576x672 head exactly as the autotuner dumped it on gfx1151: the
// fused Transpose sits between tanh and the trailing mul, so the store path
// reaches the conv result only through the elementwise epilogue.
constexpr llvm::StringLiteral kThfHead = R"mlir(
#map = affine_map<(d0, d1, d2, d3) -> ((d1 * 576 + d2) * 672 + d3)>
#map1 = affine_map<(d0, d1, d2, d3) -> (((d0 * 32 + d1) * 3 + d2) * 3 + d3)>
#map2 = affine_map<(d0, d1, d2, d3, d4) -> (d0, d1 * 32 + d2, d3, d4)>
#map3 = affine_map<(d0, d1, d2, d3, d4) -> (d0 * 2 + d1, d2, d3, d4)>
#map4 = affine_map<(d0, d1, d2, d3, d4) -> (d3, d0, d1, d2, d4)>
#map5 = affine_map<(d0, d1, d2, d3, d4) -> (d2, d3, d0, d1, d4)>
#map6 = affine_map<(d0, d1, d2, d3) -> (d0, 0, d1, d2, d3)>
#map7 = affine_map<(d0, d1, d2, d3) -> (d1)>
#map8 = affine_map<(d0, d1, d2, d3) -> (d0, d1, 0, 0)>
#map9 = affine_map<(d0, d1, d2, d3) -> (d0, d3, d1, d2)>
#map10 = affine_map<(d0, d1, d2, d3) -> (d0, 0, 0, 0)>
#map11 = affine_map<(d0) -> (0, d0 floordiv 1344, (d0 mod 1344) floordiv 2, d0 mod 2)>
#transform_map = #rock.transform_map<#map by [<Unmerge{32, 576, 672} ["exp1", "exp2", "exp3"] at [1, 2, 3] -> ["dim0"] at [0]>, <AddDim{1} ["unit0"] at [0] -> [] at []>] bounds = [1, 32, 576, 672] -> [12386304]>
#transform_map1 = #rock.transform_map<#map1 by [<Unmerge{2, 32, 3, 3} ["exp0", "exp1", "exp2", "exp3"] at [0, 1, 2, 3] -> ["dim0"] at [0]>] bounds = [2, 32, 3, 3] -> [576]>
#transform_map2 = #rock.transform_map<#map2 by [<PassThrough ["n", "h", "w"] at [0, 3, 4] -> ["n", "h", "w"] at [0, 2, 3]>, <Unmerge{1, 32} ["g", "c"] at [1, 2] -> ["c"] at [1]>] bounds = [1, 1, 32, 576, 672] -> [1, 32, 576, 672]>
#transform_map3 = #rock.transform_map<#map3 by [<PassThrough ["c", "y", "x"] at [2, 3, 4] -> ["c", "y", "x"] at [1, 2, 3]>, <Unmerge{1, 2} ["g", "k"] at [0, 1] -> ["k"] at [0]>] bounds = [1, 2, 32, 3, 3] -> [2, 32, 3, 3]>
#transform_map4 = #rock.transform_map<#map4 by [<PassThrough ["dim1", "dim2", "dim3", "dim0", "dim4"] at [0, 1, 2, 3, 4] -> ["dim1", "dim2", "dim3", "dim0", "dim4"] at [1, 2, 3, 0, 4]>] bounds = [2, 32, 3, 1, 3] -> [1, 2, 32, 3, 3]>
#transform_map5 = #rock.transform_map<#map5 by [<PassThrough ["dim2", "dim3", "dim0", "dim1", "dim4"] at [0, 1, 2, 3, 4] -> ["dim2", "dim3", "dim0", "dim1", "dim4"] at [2, 3, 0, 1, 4]>] bounds = [32, 576, 1, 1, 672] -> [1, 1, 32, 576, 672]>
#transform_map6 = #rock.transform_map<#map6 by [<PassThrough ["dim0"] at [0] -> ["dim0"] at [0]>, <Merge{1, 2} ["dim1"] at [1] -> ["col1", "col2"] at [1, 2]>, <PassThrough ["dim2"] at [2] -> ["dim2"] at [3]>, <PassThrough ["dim3"] at [3] -> ["dim3"] at [4]>] bounds = [1, 2, 576, 672] -> [1, 1, 2, 576, 672]>
#transform_map7 = #rock.transform_map<#map7 by [<Unmerge{2} ["exp1"] at [1] -> ["dim0"] at [0]>, <AddDim{1} ["unit0"] at [0] -> [] at []>, <AddDim{1} ["unit2"] at [2] -> [] at []>, <AddDim{1} ["unit3"] at [3] -> [] at []>] bounds = [1, 2, 1, 1] -> [2]>
#transform_map8 = #rock.transform_map<#map8 by [<PassThrough ["dim0"] at [0] -> ["dim0"] at [0]>, <PassThrough ["dim1"] at [1] -> ["dim1"] at [1]>, <Broadcast{1} ["dim2"] at [2] -> ["dim2"] at [2]>, <Broadcast{1} ["dim3"] at [3] -> ["dim3"] at [3]>] bounds = [1, 2, 576, 672] -> [1, 2, 1, 1]>
#transform_map9 = #rock.transform_map<#map9 by [<PassThrough ["dim0", "dim2", "dim3", "dim1"] at [0, 1, 2, 3] -> ["dim0", "dim2", "dim3", "dim1"] at [0, 2, 3, 1]>] bounds = [1, 576, 672, 2] -> [1, 2, 576, 672]>
#transform_map10 = #rock.transform_map<#map10 by [<PassThrough ["dim0"] at [0] -> ["dim0"] at [0]>, <Broadcast{1} ["dim1"] at [1] -> ["dim1"] at [1]>, <Broadcast{1} ["dim2"] at [2] -> ["dim2"] at [2]>, <Broadcast{1} ["dim3"] at [3] -> ["dim3"] at [3]>] bounds = [1, 576, 672, 2] -> [1, 1, 1, 1]>
#transform_map11 = #rock.transform_map<#map11 by [<Merge{1, 576, 672, 2} ["dim0"] at [0] -> ["col0", "col1", "col2", "col3"] at [0, 1, 2, 3]>] bounds = [774144] -> [1, 576, 672, 2]>
module {
  func.func @mlir_conv_tanh_transpose_mul_0(%arg0: tensor<12386304xf16>, %arg1: tensor<576xf16>, %arg2: tensor<2xf16>, %arg3: tensor<774144xf16>) -> tensor<774144xf16> attributes {rock.arch = "gfx1151", rock.kernel, rock.num_cu = 20 : i64, rock.output_fusions = ["addf", "tanh", "mulf"]} {
    %cst = arith.constant dense<6.400000e+01> : tensor<1x1x1x1xf16>
    %0 = rock.transform %arg0 by #transform_map : tensor<12386304xf16> to tensor<1x32x576x672xf16>
    %1 = rock.transform %arg1 by #transform_map1 : tensor<576xf16> to tensor<2x32x3x3xf16>
    %2 = rock.transform %0 by #transform_map2 : tensor<1x32x576x672xf16> to tensor<1x1x32x576x672xf16>
    %3 = rock.transform %1 by #transform_map3 : tensor<2x32x3x3xf16> to tensor<1x2x32x3x3xf16>
    %4 = rock.transform %3 by #transform_map4 : tensor<1x2x32x3x3xf16> to tensor<2x32x3x1x3xf16>
    %5 = rock.transform %2 by #transform_map5 : tensor<1x1x32x576x672xf16> to tensor<32x576x1x1x672xf16>
    %6 = rock.conv(%3, %2) {dilations = [1 : index, 1 : index], filter_layout = ["g", "k", "c", "y", "x"], input_layout = ["ni", "gi", "ci", "hi", "wi"], output_layout = ["no", "go", "ko", "ho", "wo"], padding = [1 : index, 1 : index, 1 : index, 1 : index], strides = [1 : index, 1 : index]} : tensor<1x2x32x3x3xf16>, tensor<1x1x32x576x672xf16> -> tensor<1x1x2x576x672xf16>
    %7 = rock.transform %6 by #transform_map6 : tensor<1x1x2x576x672xf16> to tensor<1x2x576x672xf16>
    %8 = rock.transform %arg2 by #transform_map7 : tensor<2xf16> to tensor<1x2x1x1xf16>
    %9 = rock.transform %8 by #transform_map8 : tensor<1x2x1x1xf16> to tensor<1x2x576x672xf16>
    %10 = arith.addf %7, %9 : tensor<1x2x576x672xf16>
    %11 = math.tanh %10 : tensor<1x2x576x672xf16>
    %12 = rock.transform %11 by #transform_map9 : tensor<1x2x576x672xf16> to tensor<1x576x672x2xf16>
    %13 = rock.transform %cst by #transform_map10 : tensor<1x1x1x1xf16> to tensor<1x576x672x2xf16>
    %14 = arith.mulf %12, %13 : tensor<1x576x672x2xf16>
    %15 = rock.transform %14 by #transform_map11 : tensor<1x576x672x2xf16> to tensor<774144xf16>
    %16 = rock.store %15 to %arg3 by set : tensor<774144xf16> -> tensor<774144xf16> to tensor<774144xf16>
    return %16 : tensor<774144xf16>
  }
}
)mlir";

// The thm-v2 head: the same conv, bias, tanh and mul, stored NCHW.
constexpr llvm::StringLiteral kThmHead = R"mlir(
#map = affine_map<(d0, d1, d2, d3) -> ((d1 * 576 + d2) * 672 + d3)>
#map1 = affine_map<(d0, d1, d2, d3) -> (((d0 * 32 + d1) * 3 + d2) * 3 + d3)>
#map2 = affine_map<(d0, d1, d2, d3, d4) -> (d0, d1 * 32 + d2, d3, d4)>
#map3 = affine_map<(d0, d1, d2, d3, d4) -> (d0 * 2 + d1, d2, d3, d4)>
#map4 = affine_map<(d0, d1, d2, d3, d4) -> (d3, d0, d1, d2, d4)>
#map5 = affine_map<(d0, d1, d2, d3, d4) -> (d2, d3, d0, d1, d4)>
#map6 = affine_map<(d0, d1, d2, d3) -> (d0, 0, d1, d2, d3)>
#map7 = affine_map<(d0, d1, d2, d3) -> (d1)>
#map8 = affine_map<(d0, d1, d2, d3) -> (d0, d1, 0, 0)>
#map9 = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>
#map10 = affine_map<(d0, d1, d2, d3) -> (d0, 0, 0, 0)>
#map11 = affine_map<(d0) -> (0, d0 floordiv 387072, (d0 floordiv 672) mod 576, d0 mod 672)>
#transform_map = #rock.transform_map<#map by [<Unmerge{32, 576, 672} ["exp1", "exp2", "exp3"] at [1, 2, 3] -> ["dim0"] at [0]>, <AddDim{1} ["unit0"] at [0] -> [] at []>] bounds = [1, 32, 576, 672] -> [12386304]>
#transform_map1 = #rock.transform_map<#map1 by [<Unmerge{2, 32, 3, 3} ["exp0", "exp1", "exp2", "exp3"] at [0, 1, 2, 3] -> ["dim0"] at [0]>] bounds = [2, 32, 3, 3] -> [576]>
#transform_map2 = #rock.transform_map<#map2 by [<PassThrough ["n", "h", "w"] at [0, 3, 4] -> ["n", "h", "w"] at [0, 2, 3]>, <Unmerge{1, 32} ["g", "c"] at [1, 2] -> ["c"] at [1]>] bounds = [1, 1, 32, 576, 672] -> [1, 32, 576, 672]>
#transform_map3 = #rock.transform_map<#map3 by [<PassThrough ["c", "y", "x"] at [2, 3, 4] -> ["c", "y", "x"] at [1, 2, 3]>, <Unmerge{1, 2} ["g", "k"] at [0, 1] -> ["k"] at [0]>] bounds = [1, 2, 32, 3, 3] -> [2, 32, 3, 3]>
#transform_map4 = #rock.transform_map<#map4 by [<PassThrough ["dim1", "dim2", "dim3", "dim0", "dim4"] at [0, 1, 2, 3, 4] -> ["dim1", "dim2", "dim3", "dim0", "dim4"] at [1, 2, 3, 0, 4]>] bounds = [2, 32, 3, 1, 3] -> [1, 2, 32, 3, 3]>
#transform_map5 = #rock.transform_map<#map5 by [<PassThrough ["dim2", "dim3", "dim0", "dim1", "dim4"] at [0, 1, 2, 3, 4] -> ["dim2", "dim3", "dim0", "dim1", "dim4"] at [2, 3, 0, 1, 4]>] bounds = [32, 576, 1, 1, 672] -> [1, 1, 32, 576, 672]>
#transform_map6 = #rock.transform_map<#map6 by [<PassThrough ["dim0"] at [0] -> ["dim0"] at [0]>, <Merge{1, 2} ["dim1"] at [1] -> ["col1", "col2"] at [1, 2]>, <PassThrough ["dim2"] at [2] -> ["dim2"] at [3]>, <PassThrough ["dim3"] at [3] -> ["dim3"] at [4]>] bounds = [1, 2, 576, 672] -> [1, 1, 2, 576, 672]>
#transform_map7 = #rock.transform_map<#map7 by [<Unmerge{2} ["exp1"] at [1] -> ["dim0"] at [0]>, <AddDim{1} ["unit0"] at [0] -> [] at []>, <AddDim{1} ["unit2"] at [2] -> [] at []>, <AddDim{1} ["unit3"] at [3] -> [] at []>] bounds = [1, 2, 1, 1] -> [2]>
#transform_map8 = #rock.transform_map<#map8 by [<PassThrough ["dim0"] at [0] -> ["dim0"] at [0]>, <PassThrough ["dim1"] at [1] -> ["dim1"] at [1]>, <Broadcast{1} ["dim2"] at [2] -> ["dim2"] at [2]>, <Broadcast{1} ["dim3"] at [3] -> ["dim3"] at [3]>] bounds = [1, 2, 576, 672] -> [1, 2, 1, 1]>
#transform_map9 = #rock.transform_map<#map9 by [<PassThrough ["dim0", "dim1", "dim2", "dim3"] at [0, 1, 2, 3] -> ["dim0", "dim1", "dim2", "dim3"] at [0, 1, 2, 3]>] bounds = [1, 2, 576, 672] -> [1, 2, 576, 672]>
#transform_map10 = #rock.transform_map<#map10 by [<PassThrough ["dim0"] at [0] -> ["dim0"] at [0]>, <Broadcast{1} ["dim1"] at [1] -> ["dim1"] at [1]>, <Broadcast{1} ["dim2"] at [2] -> ["dim2"] at [2]>, <Broadcast{1} ["dim3"] at [3] -> ["dim3"] at [3]>] bounds = [1, 2, 576, 672] -> [1, 1, 1, 1]>
#transform_map11 = #rock.transform_map<#map11 by [<Merge{1, 2, 576, 672} ["dim0"] at [0] -> ["col0", "col1", "col2", "col3"] at [0, 1, 2, 3]>] bounds = [774144] -> [1, 2, 576, 672]>
module {
  func.func @mlir_conv_tanh_mul_0(%arg0: tensor<12386304xf16>, %arg1: tensor<576xf16>, %arg2: tensor<2xf16>, %arg3: tensor<774144xf16>) -> tensor<774144xf16> attributes {rock.arch = "gfx1151", rock.kernel, rock.num_cu = 20 : i64, rock.output_fusions = ["addf", "tanh", "mulf"]} {
    %cst = arith.constant dense<6.400000e+01> : tensor<1x1x1x1xf16>
    %0 = rock.transform %arg0 by #transform_map : tensor<12386304xf16> to tensor<1x32x576x672xf16>
    %1 = rock.transform %arg1 by #transform_map1 : tensor<576xf16> to tensor<2x32x3x3xf16>
    %2 = rock.transform %0 by #transform_map2 : tensor<1x32x576x672xf16> to tensor<1x1x32x576x672xf16>
    %3 = rock.transform %1 by #transform_map3 : tensor<2x32x3x3xf16> to tensor<1x2x32x3x3xf16>
    %4 = rock.transform %3 by #transform_map4 : tensor<1x2x32x3x3xf16> to tensor<2x32x3x1x3xf16>
    %5 = rock.transform %2 by #transform_map5 : tensor<1x1x32x576x672xf16> to tensor<32x576x1x1x672xf16>
    %6 = rock.conv(%3, %2) {dilations = [1 : index, 1 : index], filter_layout = ["g", "k", "c", "y", "x"], input_layout = ["ni", "gi", "ci", "hi", "wi"], output_layout = ["no", "go", "ko", "ho", "wo"], padding = [1 : index, 1 : index, 1 : index, 1 : index], strides = [1 : index, 1 : index]} : tensor<1x2x32x3x3xf16>, tensor<1x1x32x576x672xf16> -> tensor<1x1x2x576x672xf16>
    %7 = rock.transform %6 by #transform_map6 : tensor<1x1x2x576x672xf16> to tensor<1x2x576x672xf16>
    %8 = rock.transform %arg2 by #transform_map7 : tensor<2xf16> to tensor<1x2x1x1xf16>
    %9 = rock.transform %8 by #transform_map8 : tensor<1x2x1x1xf16> to tensor<1x2x576x672xf16>
    %10 = arith.addf %7, %9 : tensor<1x2x576x672xf16>
    %11 = math.tanh %10 : tensor<1x2x576x672xf16>
    %12 = rock.transform %11 by #transform_map9 : tensor<1x2x576x672xf16> to tensor<1x2x576x672xf16>
    %13 = rock.transform %cst by #transform_map10 : tensor<1x1x1x1xf16> to tensor<1x2x576x672xf16>
    %14 = arith.mulf %12, %13 : tensor<1x2x576x672xf16>
    %15 = rock.transform %14 by #transform_map11 : tensor<1x2x576x672xf16> to tensor<774144xf16>
    %16 = rock.store %15 to %arg3 by set : tensor<774144xf16> -> tensor<774144xf16> to tensor<774144xf16>
    return %16 : tensor<774144xf16>
  }
}
)mlir";

std::string orderOf(mlir::MLIRContext &context, llvm::StringRef text,
                    bool &parsed) {
  mlir::OwningOpRef<mlir::ModuleOp> module =
      mlir::parseSourceString<mlir::ModuleOp>(text, &context);
  parsed = static_cast<bool>(module);
  return parsed ? mlir::hip::rocMlirOutputOrder(*module) : std::string();
}

} // namespace

int main() {
  mlir::DialectRegistry registry;
  ::hip::compiler::registerAllDialects(registry);
  mlir::registerRocMLIRDialects(registry);
  mlir::MLIRContext context(registry);
  context.loadAllAvailableDialects();

  bool parsed = false;
  std::string rowMajor = orderOf(context, kRowMajor, parsed);
  check(parsed, "row-major store module parses");
  check(rowMajor.empty(), "a row-major store adds nothing to the key");

  std::string channelsLast = orderOf(context, kChannelsLast, parsed);
  check(parsed, "channels-last store module parses");
  check(channelsLast == "1,3,2",
        "a channels-last store keys as -outputOrder=1,3,2 (got '" +
            channelsLast + "')");

  std::string thfHead = orderOf(context, kThfHead, parsed);
  check(parsed, "thf-v4 head module parses");
  check(thfHead == "2,4,3",
        "a transpose before a fused mul keys as -outputOrder=2,4,3 (got '" +
            thfHead + "')");

  std::string thmHead = orderOf(context, kThmHead, parsed);
  check(parsed, "thm-v2 head module parses");
  check(thmHead.empty(), "the same epilogue stored NCHW adds nothing (got '" +
                             thmHead + "')");

  if (g_failures) {
    llvm::errs() << g_failures << " check(s) failed\n";
    return 1;
  }
  return 0;
}
