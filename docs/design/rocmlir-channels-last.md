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
| unset | on (as `1`) on an arch whose parameter set has `layoutDefaultOn` (gfx1150-gfx1153, gfx1170-gfx1172, gfx1200, gfx1201; on gfx1150, gfx1152, gfx1153 and gfx1170-gfx1172 without fp16 Winograd by default); off on every other arch |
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
(`hip-rocmlir-channels-last`, `hip-winograd-conv`,
`hip-split-conv-over-concat`, `hip-merge-conv-add`,
`hip-rocmlir-merge-sibling-anchors`).

| Part | Needs | What it does |
|---|---|---|
| KYXC filters | - | a reader of a channels-last tensor (stored by this feature or by the model) takes its constant filter OHWI |
| carriers | - | pad, resize, tiling pool and the absorbed nearest view keep a chain going |
| concat split | - | a conv of a two-input concat runs as one conv per input, each reading its producer directly |
| conv merges | - | the sum of two convs runs as one conv over the concat of their inputs; a conv that a concat or several kernels read joins the merged group of the convs on its input |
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

The artifact target records the setting (`+cl=force:<n>`, with the layout
on) and the parameter set (`+lp=<key>.<fit>`, whenever Winograd is on: its
gate and its instance choice read the set with and without the layout).
`+lp=` names the set and its fit, so a changed value is a new artifact.

## Convs around a concat and an add

A convolution is linear in its input channels and has one filter row per
output channel. Three rewrites use that (`ConvFusion.h`):

| Rewrite | Pass | Form |
|---|---|---|
| sibling merge | `hip-rocmlir-merge-sibling-anchors` | `conv(x, Wa)`, `conv(x, Wb)` -> `conv(x, [Wa ; Wb])`, sliced along the output channels |
| add merge | `hip-merge-conv-add` | `conv(a, Wa) + conv(b, Wb)` -> `conv(concat(a, b), [Wa | Wb])` |
| concat split | `hip-split-conv-over-concat` | `conv(concat(a, b), [Wa | Wb])` -> `conv(a, Wa) + conv(b, Wb)` |

The add merge and the concat split are inverses. They run in a fixed order,
each once: add merge, sibling merge, concat split. The add merge is first so
that it takes convs of the model and not slices of a merged group; the split
is after the sibling merge so that its halves are not merged with other
readers of their inputs. A conv that one of the three wrote carries the
derived mark (`hip.fusion_derived`), and none of them takes a marked conv, so
a site never goes back and forth, in either order. The split pass is the last
of the set and removes the marks.

None of the three is priced, and no per-arch table decides one of them: a
rewrite applies wherever its form matches and its structural guards hold.
(The parameter set of the arch chooses kernels: Winograd or direct conv, and
the load layout. It does not choose the form of the graph.)

**Add merge.** The form: a `hip.add` of two ungrouped convs, each read by the
add alone, with constant filters and biases, a batch of 1, and equal kernel
shape, pads and dilations. Equal strides are kept; two 1x1 convs without
padding whose strides differ (a projection shortcut) read their inputs
through a step view and run with stride 1. Guards:

- the concat copies no whole tensor. An input read at stride 1 must be
  written into the concat by its producer: the channel range of a batch-1
  concat is one contiguous span (`hip-forward-concat-slots`). A view, a
  function argument, a constant, or a tensor that another concat owns would
  be copied, and such a site is left alone. An input behind a step view is
  stored as sampled: only the elements the conv reads;
- the channels of each input fill whole vector loads: the type condition of
  a channels-last tensor, and of a piece of the concat split. A concat of
  another width could never be stored channels-last and would take an input
  that can out of that layout for good;
- the concat and the merged filter stay below 2^31 bytes (the kernels'
  32-bit offsets);
- neither conv is derived.

**Sibling merge.** The form: convs on one input with equal kernel shape,
strides, pads and dilations, ungrouped, with constant filters. A conv joins
when its slice is read in place by one kernel, as before, and now also when
the value its slice replaces is read by several kernels or by channel
concats of a batch of 1 (the slice is then one contiguous span per reader).
Guards: every pointwise op between the conv and those readers moves onto the
merged result (an op left on a slice would run as a kernel of its own); any
other reader (a graph output, a view) keeps the conv out; the merged result
and filter stay below 2^31 bytes; a derived conv is no sibling, and a merged
conv is derived (the split does not take it).

**Concat split.** See "The concat split" below: it applies to a concat of the
model when each half can read its producer directly, in that producer's
layout.

A merge puts a concat, or a slice with a reader that is no kernel, on tensors
that were chain members, and those tensors are then stored channels-first
(the report of `HIPDNN_EP_ROCMLIR_VERBOSE` lists them under
`producer tensor.insert_slice` and `reader ... tensor.extract_slice`). The
merges are applied all the same: measured on whole models, every merged site
together was faster than the unmerged graph and faster than a selection of
sites by estimated cost.

The rewrites run in the rocMLIR fusion stage, as parts of the layout switch,
and not in the backend-neutral pipeline, because each is beneficial only
through a property of that stage: a slice of a merged conv is read in place
by an outlined kernel (elsewhere every slice is a copy, so `n` convs would
become one conv and `n` copies); a producer writes its concat slot and the
add of a split is taken into the second conv's kernel; and the split's
condition is the Winograd gate. The passes read HIP IR only.

## Which tensors are stored channels-last

`hip-rocmlir-channels-last` (after the anchor fusion, before duplicate kernels
merge) chooses the largest set of tensors of `main_graph` in which

- each tensor is rank 4 and static, of an element type the arch runs on matrix
  cores, with channels that fill whole vector loads (C a multiple of 8 for
  fp16, of 16 for i8) and at least the smallest height x width;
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

8-bit convolutions (`hip.quant_conv`) take part by the same rules on the archs
that run i8 on matrix cores. The layout only moves their integer data, so an
int8 result is bitwise equal with the layout on and off. An i8 `hip.pool` is
not a carrier: the channels-last pool kernel takes float types only.

### Channels-last tensors of the model

A model can store a tensor channels-last itself, with a Transpose in front of
the convolution (for example a normalization that runs channels-last). The
anchor fusion takes that Transpose into the convolution kernel, so the kernel
already reads the tensor channels-last. An input in that order with an OIHW
filter is slow: the convolution walks its input channels first, and the filter
loads are then single elements. So such a kernel takes its constant filter
OHWI too, when

- the convolution's input is the Transpose (perm [0, 3, 1, 2]) of a kernel
  argument;
- the tensor passes the type rule above (element type, whole vector loads,
  smallest height x width);
- the convolution is not grouped, one dispatch calls the kernel, and the
  filter is a constant that the convolution alone uses in the kernel;
- the filter is larger than 1x1 (a 1x1 filter is the same bytes in both
  orders).

Only the filter changes. The tensor, the other operands and the fused ops stay,
and a Winograd conv is not touched. A filter that a channels-first convolution
reads too is stored in both orders.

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
  in `lib/RocMlir/Transforms/ConvLayoutParams.cpp`, each list with its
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
  gfx1153 and gfx117x (gfx1170-gfx1172) take `layout-only` (gfx1152 and gfx1170 as
  sets that differ in the fp32 Winograd gate alone, the others by alias): `none`
  with the layout on by default and fp16 Winograd off by default (validated
  layout only, 22 models against the layout off: geomean 0.81 on gfx1152,
  none slower by more than 2%, and 0.815 on gfx1170). gfx1150, gfx1152 and
  gfx1153 have the smaller register file, on which the Winograd instances
  spill, so they have no fp16 Winograd kernels and `HIPDNN_EP_WINOGRAD=1` turns on
  fp32 Winograd alone there (the default on gfx1152). gfx117x has the kernels, but
  with the `gfx120x` rules fp16 Winograd measured slower than the layout alone;
  `HIPDNN_EP_WINOGRAD=1` turns it on there with the values of `none` (a gfx117x
  fit is pending). fp32 Winograd is on by default on gfx1170. The other gfx12 parts (gfx125x) are not in the family and take `none`. The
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
The split is structural; nothing is priced. It takes a two-input concat of
the model (not one the add merge built) that the conv alone reads, when each
half can read its producer directly, in the layout that producer stores: the
channels of each piece fill whole vector loads, the type condition of a
channels-last tensor. The concat itself is one buffer that exists
channels-first only, so without the split the conv and every other reader of
the pieces read channels-first. The channel count is the whole test: the
producer of a piece is not examined, so a piece that can never be stored
channels-last (a graph input, a slice of another tensor) is split as well,
for one more kernel and no layout gain. The partial result is stored as
fp16, so a partial sum beyond the fp16 range overflows where the single conv,
which rounds the whole sum once, does not. Two more forms follow from the
same split:

- a half whose piece is a nearest-neighbour upsample reads the small source
  through a view, and the upsampled tensor is never written;
- a 3x3 half can run as a Winograd conv; the Winograd gate (the kernel
  choice of the arch) decides that after the split.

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
  and each carrier, with the part's pass option; `test_winograd_conv_gate.mlir`:
  the gate lists and the convs that stay channels-first.
- Unit (`test/unit/test_rocmlir_channels_last*.cpp`): the setting parser, the
  rewrite and its KYXC filters.
- Numeric (`test/numeric/tests/test_channels_last_cube.py`,
  `test_concat_split_rocmlir.py`, `test_conv_fusion_rocmlir.py`,
  `test_conv_winograd.py`): the layout on against the layout off
  (`HIPDNN_EP_ROCMLIR_CHANNELS_LAST=0`) and against the CPU EP, on graphs
  whose shapes make the rules choose each form.
