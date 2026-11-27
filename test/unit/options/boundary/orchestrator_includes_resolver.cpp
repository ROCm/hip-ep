/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
// Must NOT compile: the orchestrator cannot see the resolver API (hardware
// target, optimisation level, request). Built only by its boundary test,
// which expects the failure.
#include "Resolver.h"

int probe() { return hip::options::CompileRequest{}.optimisationLevel; }
