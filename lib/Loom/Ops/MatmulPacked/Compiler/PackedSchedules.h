/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// Packed matmul's schedule vocabulary for the generic table lookup
// (Core/ScheduleForwarding.h): its two output policies and the provider
// families Schedules/generator/schedule_library.py generates for each.

#pragma once

#include "ScheduleForwarding.h"

#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"

namespace mlir::hip::loom {

/// The table policy for output |storage| ("f16" or "f32").
llvm::StringRef packedSchedulePolicy(llvm::StringRef storage);

/// The families |group| provides for output |storage|: both F32 families, or
/// the F16 families its configs use (rows for columns_per_wave,
/// matrix_choice for matrix, matrix_tile for a matrix with a tile).
llvm::SmallVector<ScheduleFamily>
packedScheduleFamilies(llvm::StringRef storage, const ScheduleGroup &group);

/// Refuses a schedule in |table|'s policy for output |storage| whose kernel
/// cannot run an encoding with |blockElements|-element blocks, with the same
/// rules as Schedules/generator/schedule_table.py's validator: one column per
/// wave, the FP16 matrix tiles with a complete K stage, and the F32 layouts
/// with their packet, K-stage and N requirements.
llvm::Error checkScheduleTable(const llvm::json::Value &table,
                               llvm::StringRef storage, int64_t blockElements);

} // namespace mlir::hip::loom
