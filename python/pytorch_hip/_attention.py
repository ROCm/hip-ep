#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""FP16 paged attention on the GPU, called directly rather than from a graph.

``paged_attention`` appends the new keys and values to paged KV caches in place
and computes causal attention for the new query tokens. It only submits work on
the current stream; ``check_status`` reads the device status word after the
stream has finished.
"""

import ctypes
import math

import torch

from . import HipepError, HipepUnsupportedError
from ._native import configured_library

_ABI_FLOAT16 = 2
_UNSUPPORTED = 1
_ERROR = 3
_I32 = ctypes.c_int32
_I64 = ctypes.c_int64
_U32 = ctypes.c_uint32
_POINTER = ctypes.c_void_p

# hip_paged_attention_device_status_t in hip_custom_kernels.h.
_WRITE_CONFLICT = 8
_DEVICE_STATUS = {
    1: "BAD_CUM (query_start is not cumulative from 0 to the token count)",
    2: "BAD_PAST (a past length is negative)",
    3: "BAD_DECODE_LENGTH",
    4: "POST_OVERFLOW (a request's total length overflows)",
    5: "TABLE_TOO_SMALL (block_table has too few columns for a request)",
    6: "BAD_PAGE (a block id is outside the caches)",
    7: "BAD_POSITION",
    _WRITE_CONFLICT: "WRITE_CONFLICT (two tokens write the same cache slot)",
}


class _Desc(ctypes.Structure):
    # Mirrors hipep_pytorch_paged_attention_desc in pytorch_backend.h.
    _fields_ = [
        ("struct_size", _U32),
        ("dtype", _U32),
        ("query", _POINTER),
        ("key", _POINTER),
        ("value", _POINTER),
        ("key_cache", _POINTER),
        ("value_cache", _POINTER),
        ("query_start", _POINTER),
        ("past_lengths", _POINTER),
        ("block_table", _POINTER),
        ("output", _POINTER),
        ("num_tokens", _I64),
        ("num_batch", _I64),
        ("num_heads", _I64),
        ("num_kv_heads", _I64),
        ("head_size", _I64),
        ("num_blocks", _I64),
        ("block_size", _I64),
        ("max_blocks", _I64),
        ("scale", ctypes.c_float),
    ]


def _bind(library):
    # Additive within ABI 3: a library without the calls still loads.
    if getattr(library, "_paged_attention_bound", False):
        return
    try:
        library.hipep_pytorch_paged_attention_workspace_size.argtypes = [
            ctypes.POINTER(_Desc),
            ctypes.POINTER(ctypes.c_size_t),
        ]
        library.hipep_pytorch_paged_attention_workspace_size.restype = _I32
        library.hipep_pytorch_paged_attention.argtypes = [
            ctypes.POINTER(_Desc),
            _POINTER,
            ctypes.c_size_t,
            _POINTER,
            _POINTER,
        ]
        library.hipep_pytorch_paged_attention.restype = _I32
    except AttributeError as error:
        raise HipepUnsupportedError(
            "This hip-ep library has no paged attention call"
        ) from error
    library._paged_attention_bound = True


def _native_failure(library, status, operation):
    message = library.hipep_pytorch_last_error()
    detail = message.decode(errors="replace") if message else "no native diagnostic"
    if status == _UNSUPPORTED:
        raise HipepUnsupportedError(f"{operation}: {detail}")
    raise HipepError(f"{operation}: {detail}")


def _attention_failure(library, result, status):
    """Raise for a failed call, unless ``status`` already holds the error.

    The first call of a geometry waits for the device and returns a metadata
    error at once; later calls only latch it. Leaving a latched error to
    ``check_status`` gives callers one place to handle it.
    """
    if result == _ERROR and int(status.item()):
        return
    _native_failure(library, result, "hip-ep paged attention failed")


def _require(tensor, name, dtype, device):
    if not isinstance(tensor, torch.Tensor):
        raise ValueError(f"{name} must be a tensor, got {type(tensor).__name__}")
    if tensor.dtype != dtype:
        raise HipepUnsupportedError(
            f"paged_attention needs {name} to be {dtype}, got {tensor.dtype}"
        )
    if tensor.device.type != "cuda":
        raise ValueError(f"{name} must be on a HIP device, got {tensor.device}")
    if device is not None and tensor.device != device:
        raise ValueError(
            f"{name} is on {tensor.device} but the other tensors are on {device}"
        )
    if not tensor.is_contiguous():
        raise ValueError(f"{name} must be contiguous")


def _shape(tensor, name, *expected):
    if tensor.dim() != len(expected) or any(
        want is not None and size != want for size, want in zip(tensor.shape, expected)
    ):
        want = ", ".join("_" if size is None else str(size) for size in expected)
        raise ValueError(f"{name} must have shape [{want}], got {list(tensor.shape)}")


def paged_attention(
    query,
    key,
    value,
    key_cache,
    value_cache,
    query_start,
    past_lengths,
    block_table,
    output,
    *,
    scale=None,
    status,
):
    """Append ``key``/``value`` to the paged caches and attend, in place.

    Shapes, with ``T`` tokens over ``B`` requests: ``query`` is
    ``[T, heads, head_size]``, ``key`` and ``value`` are
    ``[T, kv_heads, head_size]``, and ``output`` is ``[T, heads * head_size]``
    or ``[T, heads, head_size]``. The caches are
    ``[num_blocks, block_size, kv_heads, head_size]`` and are updated in place.
    ``query_start`` is int32 ``[B + 1]`` and cumulative with
    ``query_start[B] == T``, ``past_lengths`` is int32 ``[B]`` (the cached
    length before this call) and ``block_table`` is int32 ``[B, max_blocks]``.
    ``status`` is an int32 ``[1]`` tensor on the device, zero at first. All
    float tensors are float16 and every tensor is contiguous, on one HIP device.
    ``scale`` defaults to ``1 / sqrt(head_size)``.

    Nothing is returned, and only the first call of a geometry and a failed call
    wait for the GPU. The device validates the
    metadata before it writes, and a failure is latched into ``status``, which
    is sticky: pass a fresh zeroed tensor to start over, and read it with
    ``check_status`` after the stream has finished.

    Raises ``HipepUnsupportedError`` for a dtype or geometry the kernel does not
    support, and ``ValueError`` for a bad shape, layout or device.
    """
    _require(query, "query", torch.float16, None)
    device = query.device
    for name, tensor in (
        ("key", key),
        ("value", value),
        ("key_cache", key_cache),
        ("value_cache", value_cache),
        ("output", output),
    ):
        _require(tensor, name, torch.float16, device)
    for name, tensor in (
        ("query_start", query_start),
        ("past_lengths", past_lengths),
        ("block_table", block_table),
        ("status", status),
    ):
        _require(tensor, name, torch.int32, device)

    if query.dim() != 3:
        raise ValueError(
            f"query must have shape [T, heads, head_size], got {list(query.shape)}"
        )
    tokens, heads, head_size = query.shape
    if key.dim() != 3:
        raise ValueError(
            f"key must have shape [T, kv_heads, head_size], got {list(key.shape)}"
        )
    kv_heads = key.shape[1]
    _shape(key, "key", tokens, kv_heads, head_size)
    _shape(value, "value", tokens, kv_heads, head_size)
    if min(heads, kv_heads, head_size) < 1 or heads % kv_heads:
        raise ValueError(
            f"heads ({heads}) must be a positive multiple of kv_heads ({kv_heads})"
        )
    if output.dim() == 2:
        _shape(output, "output", tokens, heads * head_size)
    else:
        _shape(output, "output", tokens, heads, head_size)
    if key_cache.dim() != 4:
        raise ValueError(
            "key_cache must have shape [num_blocks, block_size, kv_heads, "
            f"head_size], got {list(key_cache.shape)}"
        )
    blocks, block_size = key_cache.shape[:2]
    _shape(key_cache, "key_cache", blocks, block_size, kv_heads, head_size)
    _shape(value_cache, "value_cache", blocks, block_size, kv_heads, head_size)
    if blocks < 1 or block_size < 1:
        raise ValueError("the caches must hold at least one block of one slot")
    if past_lengths.dim() != 1 or past_lengths.numel() < 1:
        raise ValueError(
            f"past_lengths must have shape [B] with B >= 1, got {list(past_lengths.shape)}"
        )
    batch = past_lengths.numel()
    _shape(query_start, "query_start", batch + 1)
    if block_table.dim() != 2 or block_table.shape[0] != batch:
        raise ValueError(
            f"block_table must have shape [{batch}, max_blocks], "
            f"got {list(block_table.shape)}"
        )
    max_blocks = block_table.shape[1]
    if max_blocks < 1:
        raise ValueError("block_table must have at least one column")
    _shape(status, "status", 1)

    if scale is None:
        scale = 1.0 / math.sqrt(head_size)
    scale = float(scale)
    # Zero would select the kernel's default, which None already names.
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError(f"scale must be finite and positive, got {scale}")

    library = configured_library()
    _bind(library)
    desc = _Desc(
        struct_size=ctypes.sizeof(_Desc),
        dtype=_ABI_FLOAT16,
        query=query.data_ptr(),
        key=key.data_ptr(),
        value=value.data_ptr(),
        key_cache=key_cache.data_ptr(),
        value_cache=value_cache.data_ptr(),
        query_start=query_start.data_ptr(),
        past_lengths=past_lengths.data_ptr(),
        block_table=block_table.data_ptr(),
        output=output.data_ptr(),
        num_tokens=tokens,
        num_batch=batch,
        num_heads=heads,
        num_kv_heads=kv_heads,
        head_size=head_size,
        num_blocks=blocks,
        block_size=block_size,
        max_blocks=max_blocks,
        scale=scale,
    )
    with torch.cuda.device(device):
        size = ctypes.c_size_t()
        result = library.hipep_pytorch_paged_attention_workspace_size(
            ctypes.byref(desc), ctypes.byref(size)
        )
        if result:
            _native_failure(library, result, "hip-ep paged attention workspace")
        # The caching allocator reuses a block only for work queued later on
        # this stream, so releasing the workspace when this function returns is
        # safe even though the kernel has not run yet.
        workspace = torch.empty(size.value, dtype=torch.uint8, device=device)
        stream = torch.cuda.current_stream(device)
        result = library.hipep_pytorch_paged_attention(
            ctypes.byref(desc),
            workspace.data_ptr(),
            size.value,
            status.data_ptr(),
            stream.cuda_stream,
        )
    if result:
        _attention_failure(library, result, status)


def check_status(status, ignore_write_conflict=None):
    """Raise ``HipepError`` if the device status word of a call is nonzero.

    Reads the word back, so it waits for the work queued on the current
    stream; call it after the attention has been submitted and, in a hot loop,
    only when a failure should be surfaced.

    ``ignore_write_conflict`` is called only after a write conflict, which is
    not raised if it returns true. The call then wrote neither the caches nor
    the output.
    """
    if not isinstance(status, torch.Tensor) or status.dtype != torch.int32:
        raise ValueError("status must be an int32 tensor")
    if status.numel() != 1:
        raise ValueError(f"status must hold one element, got {status.numel()}")
    code = int(status.reshape(1).item())
    if code == _WRITE_CONFLICT and ignore_write_conflict and ignore_write_conflict():
        return
    if code:
        name = _DEVICE_STATUS.get(code, "unknown")
        raise HipepError(
            f"paged attention failed on the device with status {code}: {name}"
        )
