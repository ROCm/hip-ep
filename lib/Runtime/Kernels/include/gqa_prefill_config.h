/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#pragma once
#define HIP_GQA_HAS_PREFILL_V2 1
typedef struct hip_gqa_prefill_config_v2 {
  int hb, qw, mt, bkv, nd;
  int sliced; // 0 unsliced, 1 shared bounded key-range slicing
} hip_gqa_prefill_config_v2;
