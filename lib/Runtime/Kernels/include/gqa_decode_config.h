/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#pragma once
#define HIP_GQA_HAS_STREAM_V2 1
enum { HIP_GQA_DECODE_LEGACY = 0, HIP_GQA_DECODE_STREAM = 1 };
typedef struct hip_gqa_decode_config_v2 {
  int route, use_wmma, splits, bkv, hb;
} hip_gqa_decode_config_v2;
