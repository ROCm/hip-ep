<!--
Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
Licensed under the MIT License.
-->

# Channels-last layout between convolution kernels

With `HIPDNN_EP_ROCMLIR=1`, convolutions run as rocMLIR kernels. On an arch whose matrix instructions take the element type, a
convolution is faster when its input and output are stored channels-last
(NHWC) and its filter KYXC. The layout feature stores the tensors *between*
convolution kernels channels-last. Nothing outside those tensors changes: the
graph inputs and outputs, and every tensor another kind of op reads, keep the
model's layout, and no transpose kernel is added (a kernel reads and stores
through a transposed view).

## The switch

`HIPDNN_EP_ROCMLIR_CHANNELS_LAST` is the one switch of the feature, and the
only variable it has.

| Value | Meaning |
|---|---|
| unset | off |
| `0`, `false`, `off`, `no` (any case) | off: the module is the one built without the feature |
| anything else (`1`, `on`, `true`, ...) | on, as for every switch of the EP: every tensor the rules below qualify is stored channels-last; a kernel without a tuned row is searched at session creation like any other kernel |
| `<n>`, `force:<n>` (n >= 2) | on, with the smallest height x width `<n>` |

A kernel that stores its result transposed has its store order in its
problem key. A lookup takes a row of that order from any table (the shipped
table, then the user's problem-cache file) first; only when no table names
the order does it take a row of the plain problem, whose tile was tuned for
the row-major store. A key without either row is searched.

With the switch on, every part below is on. No part has a variable of its
own; a test reaches a single part through the pass options
(`hip-rocmlir-channels-last`).

| Part | What it does |
|---|---|
| KYXC filters | a reader of a channels-last tensor takes its constant filter OHWI |

Every other op between two convolution kernels (a pad, a resize, a pool, a
Winograd conv) reads and stores channels-first, so it ends a chain.

The artifact target records the setting (`+cl=force:<n>`, with the layout
on).

## Which tensors are stored channels-last

`hip-rocmlir-channels-last` (after the anchor fusion, before duplicate kernels
merge) chooses the largest set of tensors of `main_graph` in which

- each tensor is rank 4 and static, of an element type the arch runs on matrix
  cores, with channels that fill whole vector loads (C a multiple of 8 for
  fp16) and at least the smallest height x width;
- each tensor is produced by a **producer**: a convolution kernel that
  computes it;
- each tensor is read only by **readers that take it channels-last**: inputs
  of convolution kernels.

The set is found by removing tensors that break a rule until none does.

## Where a chain ends

With `HIPDNN_EP_ROCMLIR_VERBOSE=1` the pass prints, for the tensors a
convolution reads, how many are channels-last and why the others are not:

```
[channels-last] conv inputs: 41 channels-last, 6 channels-first
[channels-last]   4 x producer hip.concat
[channels-last]   2 x reader is not a convolution kernel: @mlir_add_max
```

The reasons name the producer that cannot store channels-last, or the first
reader that does not take the tensor.

## Tests

- LIT (`test/lit/Dialect/hip-rocmlir-channels-last*.mlir`): each rule.
- Unit (`test/unit/test_rocmlir_channels_last*.cpp`): the setting parser, the
  rewrite and its KYXC filters.
- Numeric (`test/numeric/tests/test_channels_last_cube.py`): the layout on against the layout off
  (`HIPDNN_EP_ROCMLIR_CHANNELS_LAST=0`) and against the CPU EP, on graphs
  whose shapes make the rules choose each form.
