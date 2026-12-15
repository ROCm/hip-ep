<!--
Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
Licensed under the MIT License.
-->
# Windowed recurrent state

## Purpose

`CausalConvWithState` and `LinearAttention` support a `state_window = W`
attribute for speculative decoding. When `W > 0`, recurrent state tensors gain
a leading window dimension. A wide verification call retains the trailing
per-token states, allowing a decoder to promote the state associated with the
accepted prefix instead of replaying that prefix.

Models without `state_window`, or with `state_window = 0`, keep the existing
unwindowed execution paths and optimizations.

## State semantics

For both operators:

- input and output state shapes gain a leading `W` axis;
- only input slot `W - 1` is the committed state read by the next call;
- states produced by the current sequence are stored right-aligned;
- output slot `W - 1` is always the final state;
- leading slots are zero when the sequence contains fewer than `W` tokens.

For example, after a wide pass produces states `S1` through `S7`, accepting
through `S3` requires copying the `S3` slot to the committed `S7` slot. KV-cache
cropping and recurrent-state promotion are separate consumer operations.

## Compiler and runtime

ONNX-to-HIP conversion preserves `state_window`. The HIP dialect, canonical
forms, bufferization/reification, and HIP-to-LLVM lowering carry the leading
dimension and pass the window size to the runtime wrappers.

`CausalConvWithState` materializes the retained convolution states directly
from the final committed input slot and the current input sequence. Its
unwindowed path and the packed varlen sibling are unchanged.

`LinearAttention` keeps the burst and chunk-parallel paths for
`state_window == 0`. Windowed calls of up to `HIPDNN_EP_LA_BURST_MAX_TOKENS`
tokens (default 16) run the same register-resident burst kernel, which stores
the state after every retained token in its slot, so every retained
intermediate state is valid before partial acceptance promotes a slot. The
kernel rounds its carried state to the element type after every token, so the
window matches the per-token path bit for bit. Longer windowed calls, and
shapes the burst kernel does not serve, use the per-token path.

## Provider device API

Consumers discover the versioned API from the loaded provider:

- `hipdnn_ep_device_api_version()`
- `hipdnn_ep_copy_state_slots(...)`

Version 1 accepts matching host and device arrays of
`hipdnn_ep_state_slot_desc`. The host descriptors are validated, then one
per-architecture `hip_state_slot_copy` kernel copies the selected source slot
to the destination slot for every state tensor on the provider's active
stream. The call is asynchronous.

The API returns `HIPDNN_EP_DEVICE_API_UNAVAILABLE` when the provider stream or
matching architecture kernel cannot be resolved. Consumers must retain their
individual-copy fallback for older or unavailable providers.

## Export requirements

The model exporter must:

1. set the same positive `state_window` on supported recurrent operators;
2. add the leading window dimension to their past/present states;
3. preserve the normal past/present state input and output names expected by
   the decoder.

The HIP EP does not rewrite an unwindowed model into a windowed one.

## Focused validation

Compiler coverage is under `test/lit/Conversion/` and `test/lit/Dialect/`.
GPU-free numeric coverage is in:

- `test/numeric/tests/test_causal_conv_with_state.py`
- `test/numeric/tests/test_linear_attention.py`

The live-GPU promotion test is `test/runtime/test_state_slot_copy.cpp`, and
`test/runtime/test_hipgpu_elf_contract.cpp` checks provider symbol visibility
and API versioning.
