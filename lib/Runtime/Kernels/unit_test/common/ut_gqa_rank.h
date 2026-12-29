/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#pragma once
#include "../../include/gqa_decode_config.h"
#include <cstddef>
struct UtGqaShape { int b, h, g, d, sq, skv, window, kv_dtype, max_splits; int capacity = 0; };
struct UtGqaConfig { int wmma = 0, splits = 0, bkv = 0, hb = 0, qw = 0, mt = 0, nd = 0, route = 0, sliced = 0; };
#include "../../include/gqa_prefill_config.h"
extern "C" int hip_gqa_prefill_workspace_size_v2(int,int,int,int,int,int,size_t*);
extern "C" int hip_gqa_flash_prefill_configured_v2(void*,const void*,const void*,const void*,void*,void*,size_t,
    int,int,int,int,int,int,int,int,float,int,const hip_gqa_prefill_config_v2*,size_t);
extern "C" int hip_gqa_flash_prefill_online_v2(void*,const void*,const void*,const void*,void*,void*,size_t,
    int,int,int,int,int,int,int,int,float,int,hip_gqa_prefill_config_v2*,size_t);
extern "C" int hipdnn_ut_gqa_config_count(const UtGqaShape*);
extern "C" int hipdnn_ut_gqa_config(const UtGqaShape*, int id, UtGqaConfig*);
extern "C" int hip_gqa_flash_decode_configured(
    void*, const void*, const void*, const void*, void*, void*, int, int, int, int,
    int, int, int, float, const void*, int, const void*, int, int, const void*,
    const void*, int, int, int, const void*, int);
extern "C" int hip_gqa_flash_prefill_v3_configured(
    void*, const void*, const void*, const void*, void*, int, int, int, int, int,
    int, int, int, float, int, const void*, int, int, int, int, int, int, int,
    const void*, int);

extern "C" int hip_gqa_flash_decode_configured_v2(
    void*, const void*, const void*, const void*, void*, void*, int, int, int, int,
    int, int, int, float, const void*, int, const void*, int, int, const void*,
    const void*, const void*, int, const hip_gqa_decode_config_v2*, size_t);

extern "C" int hip_gqa_flash_decode_online_v2(void*,const void*,const void*,
    const void*,void*,void*,int,int,int,int,int,int,int,float,const void*,int,
    hip_gqa_decode_config_v2*,size_t);
