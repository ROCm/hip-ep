/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
// Must NOT compile: only the resolver can construct an OptionSet, so the
// orchestrator cannot make one up with entries the resolver never resolved.
// Built only by its boundary test, which expects the failure.
#include "hip/Options/OptionSet.h"

hip::options::OptionSet probe() { return hip::options::OptionSet(); }
