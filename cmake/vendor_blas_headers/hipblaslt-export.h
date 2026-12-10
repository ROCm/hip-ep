/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#pragma once

// The header-only fallback is exclusively for the error-returning definitions
// embedded in runtime.bc. It must never declare imports from a vendor DLL, or
// be used as a substitute for that DLL's SDK in a vendor-enabled build.
#if !defined(HIPDNN_EP_DISABLE_VENDOR_BLAS) || !defined(HIPBLASLT_STATIC_DEFINE)
#error "Header-only hipBLASLt needs vendor BLAS off and static declarations"
#endif

#define HIPBLASLT_EXPORT
#define HIPBLASLT_NO_EXPORT
