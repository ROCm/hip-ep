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

`HIPDNN_EP_ROCMLIR_CHANNELS_LAST` is the one switch of the feature.

| Value | Meaning |
|---|---|
| unset, `0`, `off` | off: the module is the one built without the feature |
| `1`, `on` | on: every tensor the rules below qualify is stored channels-last; a kernel without a tuned row is searched at session creation like any other kernel |
| `auto`, `auto:<n>` | on with the row gate, per edge: a tensor is stored channels-last only when its producer and readers then have tuned problem-cache rows |
| `auto-model`, `auto-model:<n>` | the row gate for the whole model |
| `force`, `force:<n>`, `<n>` | as `1`, with the smallest height x width `<n>` |

With the switch on, every part below is on. Each part also has a variable of
its own. Those are **debug and test overrides**: unset, the part follows the
switch; set, it takes that value (`0` turns the part off).

| Part | Override | What it does |
|---|---|---|
| KYXC filters | `HIPDNN_EP_ROCMLIR_KYXC` | a reader of a channels-last tensor takes its constant filter OHWI |
| Winograd store | `HIPDNN_EP_WINOGRAD_NHWC` | a Winograd conv that only convolutions read stores channels-last |
| Winograd gate | `HIPDNN_EP_WINOGRAD_LAYOUT_GATE` | Winograd or rocMLIR conv is decided by the parameter set's gate list for this layout |
| Winograd load | `HIPDNN_EP_WINOGRAD_NHWC_LOAD` (`default`: the parameter set's load list, `0`, or `<channels>[:all]`: a channel limit alone, with `:all` behind Winograd producers too) | a Winograd conv loads a channels-last input |
| carriers | `HIPDNN_EP_ROCMLIR_CL_CARRIERS=pad,resize,pool,view` | ops that keep a chain going |
| view reads | `HIPDNN_EP_WINOGRAD_VIEW=d2s,up2[,linear]` | a Winograd conv reads the source of a view in place |
| concat split | `HIPDNN_EP_ROCMLIR_CONCAT_SPLIT=direct|all` | a conv of a two-input concat runs as one conv per input |
| conv fusion | `HIPDNN_EP_ROCMLIR_CONV_FUSION=add,sibling` (`all`, `0`; with `force`, for measurements, every site whatever its cost) | `add`: the sum of two convs runs as one conv over the concat of their inputs. `sibling`: a conv that a concat or several kernels read joins the merged group of the convs on its input. Both follow the cost rule below and need a parameter set with fusion terms |

The artifact target records the setting and every part that is on
(`+cl=...+kyxc+wnhwc+lp=<key>.<fit>+clc=pad.resize.pool.view+wview=d2s.up2+csplit=all+cfuse=as`).
`+lp=` names the parameter set and its fit, so a changed value is a new
artifact; an override of the gate or the load adds `+wgate=0` or
`+wload=<value>`.

## Convs around a concat and an add

A convolution is linear in its input channels and has one filter row per
output channel. Three rewrites use that (`ConvFusion.h`):

| Rewrite | Pass | Form |
|---|---|---|
| sibling merge | `hip-merge-sibling-matmuls` | `conv(x, Wa)`, `conv(x, Wb)` -> `conv(x, [Wa ; Wb])`, sliced along the output channels |
| add merge | `hip-merge-conv-add` | `conv(a, Wa) + conv(b, Wb)` -> `conv(concat(a, b), [Wa | Wb])` |
| concat split | `hip-split-conv-over-concat` | `conv(concat(a, b), [Wa | Wb])` -> `conv(a, Wa) + conv(b, Wb)` |

The add merge and the concat split are inverses. They run in a fixed order,
each once: add merge, sibling merge, concat split. The add merge is first so
that it takes convs of the model and not slices of a merged group; the split
is after the sibling merge so that its halves are not merged with other
readers of their inputs. A conv that the add merge or the split wrote
carries the derived mark (`hip.fusion_derived`), and neither pass takes a
marked conv, so a site never goes back and forth, in either order. The split
pass is the last of the set and removes the marks.

One cost rule (`ConvFusionParams` of the parameter set, microseconds) prices
the two forms of a site. The work of the convs is the same in both, so only
what differs counts:

- two convs and an add: one more kernel (`kernelUs`);
- one conv over the concat: a copy for every concat input that no producer
  writes in place, and a channels-first read for every other kernel that
  reads an input (`channelsFirstReadUs`), because the inputs of a concat are
  stored channels-first. The channel range of a batch-1 concat is one
  contiguous span that the producer of the input writes directly
  (`hip-forward-concat-slots`); a sampled input (the stride-2 shortcut), a
  view, a function argument and a tensor that already goes into a concat are
  copied.

A rewrite needs a gain above `marginUs`, so the two directions never both
qualify. The sibling merge uses the same terms for a conv whose slice is not
read in place by one kernel: the member saves a kernel; its slice is copied
once per concat and per kernel that reads it; and the merged result then
stays channels-first for every kernel that reads a slice. The concat split
keeps its own gate (it also counts what the rule has no term for: each piece
stays in its producer's layout, and a Winograd conv reads an upsampled piece
as a view) and prints the rule's cost of both forms with
`HIPDNN_EP_ROCMLIR_VERBOSE`.

The rewrites are parts of the layout switch and run in the rocMLIR fusion
stage only: what they cost depends on that stage (a residual add is taken
into the conv's kernel, a slice is read in place by one kernel, a producer
writes its concat slot), and the layout term needs the layout. The passes
read HIP IR only, so another pipeline can run them with its own cost terms.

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
  Winograd kernel and the rocMLIR conv with the gate list of the arch's
  parameter set for this layout (`gateCL`), because both sides change: the
  rocMLIR conv reads channels-last with a KYXC filter, and the Winograd
  kernel has channels-last forms only for an even H and W. A set without
  that list keeps its channels-first gate.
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
  the set `none` when no key matches; a family key is added only after a
  second arch of the family is validated with the first one's values. The
  passes take the set by name (`layout-params=<key>`). `WinogradGateUnit`
  checks the lists, the lookup and the evaluator.
- **View reads** (`hip-winograd-conv`, see [winograd-conv.md](winograd-conv.md)):
  a conv behind a nearest 2x upsample reads the upsample's source in place; a
  conv behind a DepthToSpace (blocksize 2, DCR) reads the DepthToSpace source
  in place when that source will be stored channels-last, where the channels
  of one position are contiguous.

### The concat split

A concat ends every chain: its inputs are stored into slots of one buffer,
which only exists channels-first. `hip-split-conv-over-concat` (before the
Winograd pass) removes the concat in front of a conv:
`conv(concat(a, b)) = conv(a) + conv(b)`, each conv with its slice of the
filter; the fusion takes the add and the activation into the second conv as a
residual. Then `a` and `b` (a U-Net skip and the upsampled decoder tensor) are
ordinary chain members: the skip can be stored channels-last, the pool that
also reads it becomes a carrier, and the upsampled half is read through a
view instead of being copied into the concat. The partial sum is rounded to
the element type once more than in the single conv.
The split takes a two-input concat whose pieces fill whole vector loads, when
`kernel area x min(Ca, Cb) >= 72`. With `direct`, a 3x3 conv that the Winograd
gate admits (as a whole or for one piece) is left alone.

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
  `test/lit/Transforms/test_split_conv_over_concat.mlir`,
  `test/lit/Transforms/test_winograd_view_read.mlir`,
  `test/lit/Conversion/hip-to-llvm/test_pool_channels_last.mlir`): each rule
  and each carrier, with the part's pass option.
- Unit (`test/unit/test_rocmlir_channels_last*.cpp`): the setting parser, the
  row gate.
- Numeric (`test/numeric/tests/test_channels_last_cube.py`,
  `test_concat_split_rocmlir.py`, `test_conv_winograd.py`): each part against
  the layout without it and against the CPU EP, and
  `TestChannelsLastSwitch`: the switch alone on a U-Net step.
