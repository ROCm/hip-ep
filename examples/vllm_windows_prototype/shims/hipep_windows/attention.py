#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""hip-ep's vLLM attention backend with its state moved from host to GPU."""

import dataclasses

import torch
from pytorch_hip.vllm.attention import (
    HipepAttentionBackend,
    HipepAttentionImpl,
    HipepAttentionMetadataBuilder,
)

from . import kernel_library

kernel_library.install()
GPU = torch.device("cuda:0")


class _Builder(HipepAttentionMetadataBuilder):
    def build(self, common_prefix_len, common, fast_build=False):
        on_gpu = {
            name: getattr(common, name).to(GPU)
            for name in ("query_start_loc", "seq_lens", "block_table_tensor")
        }
        return super().build(
            common_prefix_len, dataclasses.replace(common, **on_gpu), fast_build
        )


class _Impl(HipepAttentionImpl):
    def _caches(self, kv_cache):
        # The runner allocates the KV cache on the host; only its shape is used.
        if self._views is None:
            blocks, groups, block_size, _ = kv_cache.shape
            assert groups == 2
            shape = (blocks, block_size, self.num_kv_heads, self.head_size)
            self._views = tuple(
                torch.zeros(shape, dtype=torch.float16, device=GPU) for _ in range(2)
            )
        return self._views


class WindowsAttentionBackend(HipepAttentionBackend):
    @staticmethod
    def get_impl_cls():
        return _Impl

    @staticmethod
    def get_builder_cls():
        return _Builder
