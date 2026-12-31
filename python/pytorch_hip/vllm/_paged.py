#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""Map vLLM's attention metadata to hip-ep's paged attention, without vLLM."""

import importlib
from dataclasses import dataclass, field

import torch


# vLLM's PAD_SLOT_ID: the token is not stored in the KV cache.
_PAD_SLOT = -1


def _attention_module():
    # Resolved at call time: the kernel module needs the native library, and
    # the plugin must load and report configuration errors without it.
    return importlib.import_module("pytorch_hip._attention")


def paged_attention(*args, **kwargs):
    return _attention_module().paged_attention(*args, **kwargs)


def check_status(status, ignore_write_conflict=None):
    return _attention_module().check_status(status, ignore_write_conflict)


@dataclass
class StepMetadata:
    """One scheduler step's arguments for every layer of one KV cache group.

    ``query_start``, ``past_lengths`` and ``block_table`` are computed once per
    step on the device, not once per layer. ``status`` is shared by the
    layers, which must only ever set it on failure (never clear it): a
    failure in an early layer then survives the layers after it, and one
    readback after the last layer reports it.

    ``slot_mapping`` is vLLM's own tensor, which it refills for every step, so
    it describes this step only until the next one is prepared.
    """

    num_actual_tokens: int
    query_start: torch.Tensor
    past_lengths: torch.Tensor
    block_table: torch.Tensor
    status: torch.Tensor
    slot_mapping: torch.Tensor
    layer_count: int
    layers_run: int = field(default=0, init=False)
    checked: bool = field(default=False, init=False)

    def layer_done(self):
        """Count a finished layer; the last one reads the status back."""
        self.layers_run += 1
        if self.layers_run == self.layer_count:
            self.check(ignore_write_conflict=self._stores_nothing)

    def check(self, ignore_write_conflict=None):
        """Raise if any layer reported a failure. Reads the status at most once."""
        if not self.checked:
            self.checked = True
            check_status(self.status, ignore_write_conflict)

    def _stores_nothing(self):
        """Whether this is one of vLLM's dummy batches, as in warm-up.

        They own no blocks: every block table entry is the null block 0, so
        their writes collide, and every slot is -1, "do not store". The kernel
        does not take the slots and reports a write conflict.
        """
        return bool((self.slot_mapping == _PAD_SLOT).all())


def step_metadata(
    num_actual_tokens,
    query_start_loc,
    seq_lens,
    block_table,
    slot_mapping,
    num_reqs,
    layer_count,
    *,
    metadata_cls=StepMetadata,
):
    """Build a group's ``StepMetadata`` from vLLM's per-step device tensors.

    vLLM sizes ``query_start_loc`` and ``block_table`` for the scheduler's
    maximum batch and gives ``seq_lens`` the tokens of each request *including*
    this step's query; hip-ep takes the tokens before it.
    """
    query_start = query_start_loc[: num_reqs + 1].to(torch.int32)
    seq_lens = seq_lens[:num_reqs].to(torch.int32)
    query_lengths = query_start[1:] - query_start[:-1]
    return metadata_cls(
        num_actual_tokens=num_actual_tokens,
        query_start=query_start,
        past_lengths=seq_lens - query_lengths,
        block_table=block_table[:num_reqs].to(torch.int32),
        status=torch.zeros(1, dtype=torch.int32, device=query_start.device),
        slot_mapping=slot_mapping,
        layer_count=layer_count,
    )


def kernel_input(tensor):
    """``tensor`` as the kernel reads its inputs: contiguous, 16-byte aligned.

    A query, key or value that is a slice of a larger tensor (for example the
    value of a fused QKV projection) can be neither; copy only then.
    """
    if tensor.is_contiguous() and tensor.data_ptr() % 16 == 0:
        return tensor
    return tensor.clone(memory_format=torch.contiguous_format)


def split_kv_cache(kv_cache, num_kv_heads, head_size):
    """The key and value caches of one layer, ``[blocks, block, heads, dim]``.

    vLLM's ``LHBNC`` layout stores one layer as ``[blocks, 2, block, heads *
    dim]`` where the two head groups sit outside the block dimension in memory:
    each of K and V is one contiguous run over all blocks, which is what the
    kernel addresses. Any other layout has strides the kernel would misread.
    """
    if kv_cache.dim() != 4 or kv_cache.shape[1] != 2:
        raise ValueError(
            f"Expected a KV cache of shape [blocks, 2, block, heads * dim], got "
            f"{tuple(kv_cache.shape)}"
        )
    key_cache = kv_cache[:, 0].unflatten(-1, (num_kv_heads, head_size))
    value_cache = kv_cache[:, 1].unflatten(-1, (num_kv_heads, head_size))
    if not (key_cache.is_contiguous() and value_cache.is_contiguous()):
        raise ValueError(
            "hip-ep attention needs the KV cache in the LHBNC layout, where the "
            "keys and the values are each contiguous over all blocks; got "
            f"strides {tuple(kv_cache.stride())} for shape {tuple(kv_cache.shape)}. "
            "Unset VLLM_KV_CACHE_LAYOUT."
        )
    return key_cache, value_cache
