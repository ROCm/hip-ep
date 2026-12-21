<!--
Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
Licensed under the MIT License.
-->

# Channels-last layout between convolution kernels

With `HIPDNN_EP_ROCMLIR=1`, convolutions run as rocMLIR kernels or as Winograd
kernels. On an arch whose matrix instructions take the element type, a
convolution is faster when its input and output are stored channels-last
(NHWC) and its filter KYXC. The layout feature stores the tensors *between*
convolution kernels channels-last. Nothing outside those tensors changes: the
graph inputs and outputs, and every tensor another kind of op reads, keep the
model's layout, and no transpose kernel is added (a kernel reads and stores
through a transposed view, a Winograd instance has a channels-last load or
store).

## The switch

`HIPDNN_EP_ROCMLIR_CHANNELS_LAST` is the one switch of the feature, and the
only variable it has.

| Value | Meaning |
|---|---|
| unset | off |
| `0`, `off` | off: the module is the one built without the feature |
| `1`, `on` | on: every tensor the rules below qualify is stored channels-last; a kernel without a tuned row is searched at session creation like any other kernel |
| `auto`, `auto:<n>` | on with the row gate, per edge: a tensor is stored channels-last only when its producer and readers then have tuned problem-cache rows |
| `auto-model`, `auto-model:<n>` | the row gate for the whole model |
| `force`, `force:<n>`, `<n>` | as `1`, with the smallest height x width `<n>` |

With the switch on, every part below is on. No part has a variable of its
own; a test reaches a single part through the pass options
(`hip-rocmlir-channels-last`, `hip-winograd-conv`).

| Part | Needs | What it does |
|---|---|---|
| KYXC filters | - | a reader of a channels-last tensor takes its constant filter OHWI |
| carriers | - | pad, resize, tiling pool and the absorbed nearest view keep a chain going |
| Winograd gate | Winograd | Winograd or rocMLIR conv is decided by the parameter set's gate lists for this layout |
| Winograd store | Winograd, form `store` | a Winograd conv that only convolutions read stores channels-last |
| Winograd load | Winograd, form `load` | a Winograd conv loads a channels-last input when the parameter set's load list admits its shape |
| view reads | Winograd, forms `d2s`, `up2` | a Winograd conv reads the source of a view in place |
| odd class | Winograd, form `odd` | a channels-first Winograd conv with an odd H or W runs the odd shape class |

The structural parts (no "needs") are on with the layout on every arch. A
Winograd form is used only when the parameter set of the arch lists it
(`winogradForms`), which it does after the numeric suites passed on that
arch. An arch without a set (`none`) lists no form: when the layout and
Winograd are both turned on there by hand, the Winograd convs keep the
general channels-first instance and the channels-first gate.

The artifact target records the setting and the parameter set
(`+cl=<mode>:<n>+lp=<key>.<fit>`). `+lp=` names the set and its fit, so a
changed value is a new artifact.

## Which tensors are stored channels-last

`hip-rocmlir-channels-last` (after the anchor fusion, before duplicate kernels
merge) chooses the largest set of tensors of `main_graph` in which

- each tensor is rank 4 and static, of an element type the arch runs on matrix
  cores, with channels that fill whole vector loads (C a multiple of 8 for
  fp16) and at least the smallest height x width;
- each tensor is produced by a **producer**: a convolution kernel that
  computes it, a Winograd conv in the class of the channels-last store
  (a bias, K a multiple of 8, no view read; an odd H or W runs the odd-class
  instances), or a carrier;
- a Winograd conv with a fused residual reads the residual in the layout it
  stores: its result is in the set only when the residual is, and the
  residual only when the result is;
- each tensor is read only by **readers that take it channels-last**: inputs
  of convolution kernels, Winograd convs under the load rule, and carriers
  whose result is in the set;
- a carrier in the set reads a tensor of the set.

The set is found by removing tensors that break a rule until none does.

### Carriers

A carrier reads and writes the tensor in the order it is stored, so it moves
the same bytes as before and adds no copy.

| Carrier | Rule | How |
|---|---|---|
| `hip.pad` | compile-time pads for all four axes | the pads are reordered |
| `hip.resize` | static, keeps N and C, changes H and W | retyped; the kernel resamples the window (H, W, C) |
| `hip.pool` | K x K stride-K average or max, K 2 or 4, no padding | `channels_last = 1`: a kernel with one 16-byte load per window position and 8 channels (`wrap_pool_tile_nhwc`) |
| absorbed nearest view | the reader absorbed a nearest integer upsample | the repeat view is rebuilt on the channels-last argument, so the reader also gets a KYXC filter |

### Winograd convs

- **Store**: a Winograd conv in the class above stores `[N, H, W, K]` with one
  vector store per pixel (`output_nhwc`).
- **Gate**: with the layout on, `hip-winograd-conv` decides between the
  Winograd kernel and the rocMLIR conv in the layout the rocMLIR conv would
  have. A conv that can read channels-last (both channel counts fill the
  vector loads) takes the gate list of the arch's parameter set for this
  layout (`gateCL`), because both sides change: the rocMLIR conv reads
  channels-last with a KYXC filter, and the Winograd kernel has channels-last
  forms. A conv whose input is known to stay channels-first takes the set's
  channels-first list for the layout (`gateCFFit`, else `gateCF`). The pass
  runs before the layout is chosen, so "known" is structural: a tensor below
  the smallest height x width, a graph input, a concat result, a tensor a
  concat copies or the function returns, at the conv or behind the
  activation, pad, resize and pool ops on the way to its producer. Any other
  conv counts as channels-last. A set without `gateCL` keeps its
  channels-first gate. An odd H or W has no rule of its own: its tiles are
  rounded up and the list's tile bound decides.
- **Load**: a Winograd conv in the class loads `[N, H, W, C]` with one vector
  load per tile position (`input_nhwc`) when C is a multiple of 8 and the
  load list of the parameter set (`wLoad`) admits its shape. The vector load
  does fewer loads, but on a large image with many channels the loads of
  neighbouring tiles fall on different cache lines and it is slower than the
  channels-first row loads. `loadBehindWinograd` says whether the list holds
  behind a Winograd conv too.
- **Parameter sets**: the numbers of both rules are data, one set per arch
  in `lib/Dialect/Hip/Transforms/ConvLayoutParams.cpp`, each list with its
  measurements. A rule is a clause list (`WinogradGate.h`): ordered clauses,
  each a set of closed ranges on features of the shape (channel counts,
  C x K, the smaller side, pixels, output tiles, odd side) with a verdict;
  the first match wins. An arch is matched by its full name, then by its
  families from the longest prefix (`gfx1151`, `gfx115x`, `gfx11`), and takes
  the set `none` when no key matches (layout and Winograd opt-in, no
  Winograd form, the channels-first gate); a family key is added only after a
  second arch of the family is validated with the first one's values. Two
  fitted sets exist today, both with the layout and Winograd on by default:
  `gfx1151` (every Winograd form; Winograd refused from 511 channels and
  for large filters, and channels-last up to half a work group of tiles; the
  channels-last load up to 48 channels or up to 52x52 with a small filter,
  behind any producer) and `gfx120x` (gfx1200 and gfx1201: fitted on
  gfx1201, validated with the same values on gfx1200; the store, the load
  and the odd class, no view read; Winograd refused up to one work group of tiles with a filter
  up to 2^18 elements in both layouts, and channels-last on images from
  576x672 with 64 channels and more; the channels-last load up to 48
  channels or up to 28x28, behind a rocMLIR conv only). gfx1150, gfx1152,
  gfx1153 and gfx117x (gfx1170-gfx1172) take `layout-only` by alias: `none`
  with the layout on by default and Winograd off by default (validated
  layout only, 22 models against the layout off: geomean 0.81 on gfx1152,
  none slower by more than 2%, and 0.815 on gfx1170). gfx1150, gfx1152 and
  gfx1153 have the smaller register file, on which the Winograd instances
  spill, so they have no Winograd kernels and `HIPDNN_EP_WINOGRAD=1` does not
  turn it on. gfx117x has the kernels, but with the `gfx120x` rules Winograd
  measured slower than the layout alone; `HIPDNN_EP_WINOGRAD=1` turns it on
  there with the values of `none` (a gfx117x fit is pending). The
  other gfx12 parts (gfx125x) are not in the family and take `none`. The
  passes take the set by name (`layout-params=<key>`). `WinogradGateUnit`
  checks the lists, the lookup and the evaluator.
- **View reads** (`hip-winograd-conv`, see [winograd-conv.md](winograd-conv.md)):
  a conv behind a nearest 2x upsample reads the upsample's source in place; a
  conv behind a DepthToSpace (blocksize 2, DCR) reads the DepthToSpace source
  in place when that source will be stored channels-last, where the channels
  of one position are contiguous.

## Where a chain ends

With `HIPDNN_EP_ROCMLIR_VERBOSE=1` the pass prints, for the tensors a
convolution reads, how many are channels-last and why the others are not:

```
[channels-last] conv inputs: 41 channels-last, 9 channels-first
[channels-last]   4 x producer hip.concat
[channels-last]   3 x Winograd producer: hip.winograd_conv
[channels-last]   2 x reader is not a convolution kernel: @mlir_add_max
```

The reasons name the producer that cannot store channels-last, or the first
reader that does not take the tensor.

## Tests

- LIT (`test/lit/Dialect/hip-rocmlir-channels-last*.mlir`,
  `test/lit/Transforms/test_winograd_view_read.mlir`,
  `test/lit/Conversion/hip-to-llvm/test_pool_channels_last.mlir`): each rule
  and each carrier, with the part's pass option; `test_winograd_conv_gate.mlir`:
  the gate lists and the convs that stay channels-first.
- Unit (`test/unit/test_rocmlir_channels_last*.cpp`): the setting parser, the
  row gate.
- Numeric (`test/numeric/tests/test_conv_winograd.py`): the layout on
  against the layout off
  (`HIPDNN_EP_ROCMLIR_CHANNELS_LAST=0`) and against the CPU EP, on graphs
  whose shapes make the rules choose each form.
