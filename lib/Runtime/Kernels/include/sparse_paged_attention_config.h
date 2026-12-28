/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#pragma once
#include <stdint.h>

/* Launch configuration only. Current device counts/indices always determine
 * the mathematical work. splits==0 retains the existing bounded heuristic. */
typedef struct hip_sparse_paged_attention_config {
  int32_t waves;
  int32_t splits;
} hip_sparse_paged_attention_config;
