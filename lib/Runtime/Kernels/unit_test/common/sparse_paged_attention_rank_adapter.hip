/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
// The public configured entry selects candidates within one native rank process;
// compile the production TU unchanged, as the other native rank adapters do.
#include "../../hip/dynamic_sparse_attention_kernel.hip"
