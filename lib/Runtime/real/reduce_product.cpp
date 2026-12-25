/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// hip.reduce_product: the sum or the mean of an elementwise product along one
// run of axes, in one kernel (hip_reduce_product).
#include "../debug_log.h"
#include "../hipdnn_ep_runtime.h"
#include "../op_profile.h"
#include "hip_custom_kernels.h"

#include <cstdio>
#include <string>

int wrap_reduce_product(RuntimeState *state, void *lhs, void *rhs, void *output,
                        const int64_t *lhs_shape, int64_t lhs_rank,
                        const int64_t *rhs_shape, int64_t rhs_rank,
                        int64_t first_axis, int64_t num_axes, int64_t mean,
                        int64_t data_type) {
  OP_PROFILE(
      mean ? "reduce_mean_product" : "reduce_sum_product",
      [&] {
        char b[112];
        int n =
            snprintf(b, sizeof(b), "%s:", hipdnn_ep_datatype_name(data_type));
        for (int64_t i = 0; lhs_shape && i < lhs_rank; ++i) {
          if (n <= 0 || n >= static_cast<int>(sizeof(b)))
            break;
          n += snprintf(b + n, sizeof(b) - n, "%s%lld", i ? "x" : "",
                        (long long)lhs_shape[i]);
        }
        if (n > 0 && n < static_cast<int>(sizeof(b)))
          snprintf(b + n, sizeof(b) - n, " axes=%lld+%lld",
                   (long long)first_axis, (long long)num_axes);
        return std::string(b);
      },
      state);

  if (!state || !lhs || !rhs || !output || (lhs_rank > 0 && !lhs_shape) ||
      (rhs_rank > 0 && !rhs_shape)) {
    fprintf(stderr, "error: [REAL] wrap_reduce_product: null argument\n");
    return -1;
  }
  int hip_dtype;
  if (data_type == HIPDNN_EP_DATATYPE_FLOAT) {
    hip_dtype = HIP_DTYPE_FLOAT32;
  } else if (data_type == HIPDNN_EP_DATATYPE_HALF) {
    hip_dtype = HIP_DTYPE_FLOAT16;
  } else {
    fprintf(stderr,
            "error: [REAL] wrap_reduce_product: unsupported data_type %lld "
            "(%s)\n",
            (long long)data_type, hipdnn_ep_datatype_name(data_type));
    return -1;
  }
  return hip_reduce_product(hipdnn_ep_state_get_stream(state), lhs, rhs, output,
                            lhs_shape, static_cast<int>(lhs_rank), rhs_shape,
                            static_cast<int>(rhs_rank),
                            static_cast<int>(first_axis),
                            static_cast<int>(num_axes), mean != 0, hip_dtype);
}
