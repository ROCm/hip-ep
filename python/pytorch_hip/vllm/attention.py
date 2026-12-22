#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""vLLM attention backend over hip-ep's paged attention kernel."""

from dataclasses import replace
from typing import ClassVar

import torch
from vllm.utils.torch_utils import get_dtype_size
from vllm.v1.attention.backend import (
    AttentionBackend,
    AttentionImpl,
    AttentionMetadata,
    AttentionMetadataBuilder,
    AttentionType,
    MultipleOf,
)
from vllm.v1.kv_cache_interface import KVCacheLayout

from . import _paged
from ._paged import StepMetadata

_BLOCK_SIZE_MULTIPLE = 16


class HipepAttentionMetadata(StepMetadata, AttentionMetadata):
    pass


class HipepAttentionMetadataBuilder(AttentionMetadataBuilder[HipepAttentionMetadata]):
    def __init__(self, kv_cache_spec, layer_names, vllm_config, device):
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        self._previous = None

    def build(self, common_prefix_len, common_attn_metadata, fast_build=False):
        # A step whose last layer never ran (an exception, a partial forward)
        # has not read its status back yet; this is the next chance.
        # vLLM has already overwritten that step's slot mapping, so a write
        # conflict cannot be excused as a dummy batch here.
        if self._previous is not None and self._previous.layers_run:
            self._previous.check()
        common = common_attn_metadata
        self._previous = _paged.step_metadata(
            common.num_actual_tokens,
            common.query_start_loc,
            common.seq_lens,
            common.block_table_tensor,
            common.slot_mapping,
            common.num_reqs,
            len(self.layer_names),
            metadata_cls=HipepAttentionMetadata,
        )
        return self._previous


class HipepAttentionBackend(AttentionBackend):
    supported_dtypes: ClassVar[list[torch.dtype]] = [torch.float16]
    supported_kv_cache_dtypes: ClassVar[list[str]] = ["auto", "float16"]
    # The kernel writes the new keys and values into the cache itself.
    forward_includes_kv_cache_update: bool = True

    @staticmethod
    def get_name() -> str:
        # vLLM looks the name up in AttentionBackendEnum, where a third-party
        # backend can only be CUSTOM.
        return "CUSTOM"

    @staticmethod
    def get_impl_cls() -> type["HipepAttentionImpl"]:
        return HipepAttentionImpl

    @staticmethod
    def get_builder_cls() -> type[HipepAttentionMetadataBuilder]:
        return HipepAttentionMetadataBuilder

    @staticmethod
    def get_supported_kernel_block_sizes(kv_cache_spec=None):
        return [MultipleOf(_BLOCK_SIZE_MULTIPLE)]

    @classmethod
    def get_preferred_block_size(cls, default_block_size):
        return _BLOCK_SIZE_MULTIPLE

    @classmethod
    def supports_attn_type(cls, attn_type):
        return attn_type == AttentionType.DECODER

    @classmethod
    def supports_kv_connector(cls):
        # Connectors address a blocks-first layout; this one is heads-first.
        return False

    @classmethod
    def customize_spec(cls, spec):
        """Publish K and V as two head groups of ``[block, heads * dim]`` rows.

        Without this vLLM interleaves the keys and values of a head in one row,
        which is not the ``[blocks, block, heads, dim]`` cache the kernel takes.
        """
        if spec.state_content_bytes is not None:
            return spec
        assert spec.head_size == spec.head_size_v, (
            "Separate K/V head groups require symmetric K/V head sizes."
        )
        return replace(
            spec,
            num_head_slots=2,
            state_content_bytes=spec.num_kv_heads
            * spec.head_size
            * get_dtype_size(spec.dtype),
        )

    @classmethod
    def supported_kv_cache_layouts(cls):
        # K and V each span all blocks, so each is one contiguous cache.
        return (KVCacheLayout.LHBNC,)


class HipepAttentionImpl(AttentionImpl):
    def __init__(
        self,
        num_heads,
        head_size,
        scale,
        num_kv_heads=None,
        alibi_slopes=None,
        sliding_window=None,
        kv_cache_dtype="auto",
        logits_soft_cap=None,
        attn_type=AttentionType.DECODER,
        kv_sharing_target_layer_name=None,
        sinks=None,
        **extra,
    ):
        # Imported here: vllm.config imports the current platform, which
        # imports this backend lazily, never at platform import.
        from vllm.config import get_current_vllm_config_or_none

        config = get_current_vllm_config_or_none()
        model_config = getattr(config, "model_config", None)
        unsupported = {
            "non-FP16 KV cache": kv_cache_dtype not in ("auto", "float16"),
            "ALiBi": alibi_slopes is not None,
            "sliding-window attention": sliding_window is not None,
            "logits soft capping": bool(logits_soft_cap),
            "attention sinks": sinks is not None,
            "non-decoder attention": attn_type != AttentionType.DECODER,
            "sharing a KV cache between layers": kv_sharing_target_layer_name
            is not None,
            "unrecognized options " + ", ".join(sorted(extra)): bool(extra),
            "non-FP16 models": model_config is not None
            and model_config.dtype != torch.float16,
            "multiple GPUs": config is not None
            and config.parallel_config.world_size > 1,
            "LoRA": getattr(config, "lora_config", None) is not None,
        }
        rejected = [what for what, present in unsupported.items() if present]
        if rejected:
            raise NotImplementedError(
                "hip-ep attention does not support " + ", ".join(rejected)
            )
        self.num_heads = num_heads
        self.head_size = head_size
        self.scale = float(scale)
        self.num_kv_heads = num_kv_heads or num_heads
        self.kv_cache_dtype = kv_cache_dtype
        # The cache views of one layer, which vLLM never reallocates.
        self._views = None

    def _caches(self, kv_cache):
        key = (kv_cache.data_ptr(), tuple(kv_cache.shape))
        if self._views is None or self._views[0] != key:
            self._views = (
                key,
                _paged.split_kv_cache(kv_cache, self.num_kv_heads, self.head_size),
            )
        return self._views[1]

    def forward(
        self,
        layer,
        query,
        key,
        value,
        kv_cache,
        attn_metadata,
        output,
        output_scale=None,
        output_block_scale=None,
    ):
        if output_scale is not None or output_block_scale is not None:
            raise NotImplementedError(
                "hip-ep attention has no fused output quantization"
            )
        if attn_metadata is None:
            # vLLM's memory-profiling run, which has no KV cache or metadata.
            return output.fill_(0)
        if key is None or value is None:
            raise NotImplementedError(
                "hip-ep attention needs the keys and values of every call"
            )
        tokens = attn_metadata.num_actual_tokens
        key_cache, value_cache = self._caches(kv_cache)
        _paged.paged_attention(
            _paged.kernel_input(query[:tokens]),
            _paged.kernel_input(key[:tokens]),
            _paged.kernel_input(value[:tokens]),
            key_cache,
            value_cache,
            attn_metadata.query_start,
            attn_metadata.past_lengths,
            attn_metadata.block_table,
            output[:tokens],
            scale=self.scale,
            status=attn_metadata.status,
        )
        attn_metadata.layer_done()
        return output
