/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// GPU-free argument validation of the hipep_pytorch paged attention calls.
// Every rejected case must be decided on the host before the kernel library is
// loaded or a HIP device is touched, so none of these pointers is dereferenced
// and none needs memory behind it.

#include "hip-c/pytorch_backend.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <limits>

static int failures = 0;

#define EXPECT(cond)                                                           \
  do {                                                                         \
    if (!(cond)) {                                                             \
      std::fprintf(stderr, "%s:%d: expectation failed: %s (%s)\n", __FILE__,   \
                   __LINE__, #cond, hipep_pytorch_last_error());               \
      ++failures;                                                              \
    }                                                                          \
  } while (0)

static void *fake(uintptr_t address) {
  return reinterpret_cast<void *>(address);
}

// A descriptor that passes the host checks; the pointers are never read.
static hipep_pytorch_paged_attention_desc valid() {
  hipep_pytorch_paged_attention_desc desc;
  std::memset(&desc, 0, sizeof(desc));
  desc.struct_size = sizeof(desc);
  desc.dtype = HIPEP_PYTORCH_FLOAT16;
  desc.query = fake(0x10000);
  desc.key = fake(0x20000);
  desc.value = fake(0x30000);
  desc.key_cache = fake(0x40000);
  desc.value_cache = fake(0x50000);
  desc.query_start = static_cast<const int32_t *>(fake(0x60000));
  desc.past_lengths = static_cast<const int32_t *>(fake(0x61000));
  desc.block_table = static_cast<const int32_t *>(fake(0x62000));
  desc.output = fake(0x70000);
  desc.num_tokens = 4;
  desc.batch = 2;
  desc.num_heads = 16;
  desc.num_kv_heads = 8;
  desc.head_size = 128;
  desc.num_blocks = 8;
  desc.block_size = 16;
  desc.max_blocks = 4;
  desc.scale = 0.f;
  return desc;
}

// Both entry points must refuse the descriptor with the same status. The
// attention call gets a device status word so that only the descriptor can be
// the reason; its workspace is never reached.
static void expectRejected(const hipep_pytorch_paged_attention_desc &desc,
                           int32_t status) {
  size_t bytes = 123;
  EXPECT(hipep_pytorch_paged_attention_workspace_size(&desc, &bytes) == status);
  EXPECT(std::strlen(hipep_pytorch_last_error()) != 0);
  EXPECT(bytes == 0);
  EXPECT(hipep_pytorch_paged_attention(&desc, fake(0x80000), 1 << 20,
                                       static_cast<int32_t *>(fake(0x90000)),
                                       nullptr) == status);
  EXPECT(std::strlen(hipep_pytorch_last_error()) != 0);
}

static void testStructure() {
  size_t bytes = 123;
  hipep_pytorch_paged_attention_desc desc = valid();
  EXPECT(hipep_pytorch_paged_attention_workspace_size(nullptr, &bytes) ==
         HIPEP_PYTORCH_INVALID_ARGUMENT);
  EXPECT(hipep_pytorch_paged_attention_workspace_size(&desc, nullptr) ==
         HIPEP_PYTORCH_INVALID_ARGUMENT);
  EXPECT(hipep_pytorch_paged_attention(nullptr, nullptr, 0, nullptr, nullptr) ==
         HIPEP_PYTORCH_INVALID_ARGUMENT);
  for (const uint32_t size : {0u, 4u, 8u, uint32_t(sizeof(desc)) - 8u}) {
    desc = valid();
    desc.struct_size = size;
    expectRejected(desc, HIPEP_PYTORCH_INVALID_ARGUMENT);
  }
  // The status word is required before anything is submitted.
  desc = valid();
  EXPECT(hipep_pytorch_paged_attention(&desc, fake(0x80000), 1 << 20, nullptr,
                                       nullptr) ==
         HIPEP_PYTORCH_INVALID_ARGUMENT);
  EXPECT(hipep_pytorch_paged_attention(&desc, fake(0x80000), 1 << 20,
                                       static_cast<int32_t *>(fake(0x90002)),
                                       nullptr) ==
         HIPEP_PYTORCH_INVALID_ARGUMENT);
}

static void testDtype() {
  for (const uint32_t dtype :
       {uint32_t(HIPEP_PYTORCH_FLOAT32), uint32_t(HIPEP_PYTORCH_BFLOAT16),
        uint32_t(HIPEP_PYTORCH_INT32), 0u, 99u}) {
    hipep_pytorch_paged_attention_desc desc = valid();
    desc.dtype = dtype;
    expectRejected(desc, HIPEP_PYTORCH_UNSUPPORTED);
  }
}

static void testShapes() {
  const int64_t tooBig = int64_t(std::numeric_limits<int32_t>::max()) + 1;
  struct Case {
    int64_t hipep_pytorch_paged_attention_desc::*field;
    int64_t value;
  };
  using D = hipep_pytorch_paged_attention_desc;
  const Case cases[] = {
      {&D::num_tokens, -1},  {&D::num_tokens, tooBig}, {&D::batch, 0},
      {&D::batch, tooBig},   {&D::num_heads, 0},       {&D::num_kv_heads, 0},
      {&D::num_kv_heads, 3}, // 16 heads are not a multiple of 3
      {&D::head_size, 0},    {&D::num_blocks, 0},      {&D::block_size, 0},
      {&D::max_blocks, 0},   {&D::max_blocks, tooBig}, {&D::num_blocks, -4},
  };
  for (const Case &item : cases) {
    D desc = valid();
    desc.*item.field = item.value;
    expectRejected(desc, HIPEP_PYTORCH_INVALID_ARGUMENT);
  }
  for (const float scale : {std::numeric_limits<float>::quiet_NaN(),
                            std::numeric_limits<float>::infinity(), -1.f}) {
    D desc = valid();
    desc.scale = scale;
    expectRejected(desc, HIPEP_PYTORCH_INVALID_ARGUMENT);
  }
}

static void testPointers() {
  using D = hipep_pytorch_paged_attention_desc;
  const void *D::*const floats[] = {&D::query, &D::key, &D::value};
  for (const auto field : floats) {
    D desc = valid();
    desc.*field = nullptr;
    expectRejected(desc, HIPEP_PYTORCH_INVALID_ARGUMENT);
    desc = valid();
    desc.*field = fake(0x10008); // 8-byte aligned only
    expectRejected(desc, HIPEP_PYTORCH_INVALID_ARGUMENT);
  }
  void *D::*const buffers[] = {&D::key_cache, &D::value_cache, &D::output};
  for (const auto field : buffers) {
    D desc = valid();
    desc.*field = nullptr;
    expectRejected(desc, HIPEP_PYTORCH_INVALID_ARGUMENT);
    desc = valid();
    desc.*field = fake(0x40008);
    expectRejected(desc, HIPEP_PYTORCH_INVALID_ARGUMENT);
  }
  const int32_t *D::*const metadata[] = {&D::query_start, &D::past_lengths,
                                         &D::block_table};
  for (const auto field : metadata) {
    D desc = valid();
    desc.*field = nullptr;
    expectRejected(desc, HIPEP_PYTORCH_INVALID_ARGUMENT);
    desc = valid();
    desc.*field = static_cast<const int32_t *>(fake(0x60002));
    expectRejected(desc, HIPEP_PYTORCH_INVALID_ARGUMENT);
  }
}

// Without tokens there is nothing to read or write: the call succeeds with no
// storage at all and never reaches the kernel library, so it also works on a
// machine without a GPU. A newer, larger descriptor is accepted.
static void testNoTokens() {
  hipep_pytorch_paged_attention_desc desc;
  std::memset(&desc, 0, sizeof(desc));
  desc.struct_size = sizeof(desc) + 64;
  desc.dtype = HIPEP_PYTORCH_FLOAT16;
  desc.batch = 1;
  desc.num_heads = 16;
  desc.num_kv_heads = 8;
  desc.head_size = 128;
  desc.num_blocks = 1;
  desc.block_size = 16;
  desc.max_blocks = 1;
  size_t bytes = 123;
  EXPECT(hipep_pytorch_paged_attention_workspace_size(&desc, &bytes) ==
         HIPEP_PYTORCH_OK);
  EXPECT(bytes == 0);
  EXPECT(hipep_pytorch_paged_attention(&desc, nullptr, 0, nullptr, nullptr) ==
         HIPEP_PYTORCH_OK);
}

int main() {
  EXPECT(hipep_pytorch_abi_version() == HIPEP_PYTORCH_ABI_VERSION);
  testStructure();
  testDtype();
  testShapes();
  testPointers();
  testNoTokens();
  if (failures)
    std::fprintf(stderr, "%d expectation(s) failed\n", failures);
  return failures ? 1 : 0;
}
