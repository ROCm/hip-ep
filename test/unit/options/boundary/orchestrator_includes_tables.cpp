/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
// Must NOT compile: the table of hardware targets and optimisation levels is
// private to the resolver. Built only by its boundary test, which expects the
// failure.
#include "Tables.h"

int probe() { return hip::options::detail::builtinTables().levelCount; }
