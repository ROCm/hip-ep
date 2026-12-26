<!--
Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
Licensed under the MIT License.
-->

# Experimental Qwen4-35B-A3B GS128 model recipe

This tool builds `q35b_g128_opt2` from the local
[Qwen BF16 checkpoint](https://huggingface.co/Qwen/Qwen4-35B-A3B) and
[AMD GS32 ONNX snapshot](https://huggingface.co/amd/Qwen4-35B-A3B-fp16-ve-fp16-int4-rtn-gs32).
It does not publish weights or replace the GS32 model. The expected ONNX
graph fingerprints are in `build_variant.py`; a different export revision
may use different node names, layouts or slicing semantics.

- Requantizes the non-HC INT4 text weights (including routed experts) from BF16
  into groups of 128. Hyper-connection weights retain their original GS32
  layout and bytes. The vision model and its weights are unchanged.
- Replaces each GDN `a_b_proj` FP16 `MatMul` + `Split` with two INT4 GS128
  `MatMulNBits` nodes so the EP can group them with `qkv_z_proj`.
- Replaces the multimodal embedding scatter with `CumSum`/`Gather`/`Where`
  and uses a `Gather` over the same valid positions as the Engram padding
  `Slice`. These two rewrites remove value-dependent output shapes in the
  model's input contract.

## Reproduce

Use Python 3.10+ and install `numpy`, `onnx`, and `onnxruntime` in an isolated
environment. The quantizer uses ONNX Runtime's `quantize_matmul_4bits` binding.
Use local snapshots with the original filenames. Run from the repository root:

```shell
python tools/qwen4-35b-g128/requantize.py /models/qwen-bf16 /models/qwen-g128-weights
python tools/qwen4-35b-g128/build_variant.py /models/amd-gs32 /models/qwen-g128-weights /models/q35b_g128_opt2
```

Both output directories must be new. The first step writes the external
weight file and its manifest. The second keeps the source ONNX Runtime GenAI
configuration and other model files, verifies graph structure and external
data ranges, and points the decoder at both the original and new weight
files. Put the inputs and output on the same filesystem to avoid copying
the large immutable files. The source models and their derived artifacts
are subject to their own license terms.

For the small CPU checks (no model files required), run
`python tools/qwen4-35b-g128/test_recipe.py -v`.

## Experimental quality results

The following comparisons used the same local `ima2_ab` package on gfx1151
(Strix Halo), with the visual fusion experiment disabled in both arms. This
package includes local runtime changes beyond this recipe and is not a
test of the latest `main` runtime or of PR #1999 alone.

WikiText-2 raw test: eight windows, the same 1,024 next-token labels reused
at all context lengths and in both arms. PPL (perplexity) is lower-is-better.

| Context tokens | Stock GS32 PPL | Experimental PPL | Relative change | Top-1 hits (stock → experimental) |
|---:|---:|---:|---:|---:|
| 128 | 9.521 | 9.357 | −1.72% | 537 → 528 |
| 2,048 | 7.205 | 7.295 | +1.25% | 565 → 569 |
| 4,096 | 7.103 | 7.146 | +0.61% | 585 → 582 |
| 8,192 | 7.110 | 6.989 | −1.70% | 588 → 580 |
| 16,384 | 7.031 | 6.959 | −1.03% | 582 → 576 |
| 32,768 | 6.917 | 6.976 | +0.86% | 581 → 580 |

All six approximate paired 95% intervals (using windows as units) include
zero change. On 48 unique MathVista testmini multiple-choice items, forced
choice based on option-letter logits was **36/48 → 33/48**. Neither sample
establishes equivalence; the MathVista result is not a full benchmark.
