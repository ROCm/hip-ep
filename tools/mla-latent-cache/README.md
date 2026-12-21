<!--
Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
Licensed under the MIT License.
-->
# Latent-cache (MLA) conversion

Offline rewrite of an OGA export with multi-head latent attention into a model
whose KV cache holds the MLA latent row instead of per-head expanded K/V.
hip-ep fuses the resulting attention into `hip.mla_attention`, which decodes
over the latent cache directly.

Supported and measured:

| Model | Heads | Latent row | KV cache per token and layer |
|---|---:|---:|---|
| Mistral-Small-4-119B-2603 (the CI model) | 32 | 256 + 64 = 320 | 1.25 KB instead of 16 KB |
| GLM-4.7-Flash (int4 GPTQ asym, gs32) | 20 | 512 + 64 = 576 | 2.25 KB instead of 20 KB |

Half of each converted cache is the unused value cache, see
[Limitations](#limitations).

On gfx1151 (Strix Halo), decode at a 16k text context gets 2.5x faster on
Mistral-Small-4 (28.0 instead of 70.2 ms per token) and 2.7x on GLM-4.7-Flash
(33.0 instead of 90.3 ms). Prefill is at most about 1.5% slower (at 16k). At
a 128-token context, decode is 2.5% slower on Mistral-Small-4 and 19% slower
on GLM-4.7-Flash; see [Measuring](#measuring).

## What it does

`convert_mla.py` rewrites the decoder graph only (`decoder/model.onnx` if the
source has one, else `model.onnx`). Each `GroupQueryAttention` layer becomes:

```
nonpad      = ReduceSum(attention_mask)
present.key = TensorScatter(past.key, [c_norm (L) | k_pe (R)], nonpad - S)
K, V        = up-project present.key with kv_b_proj's k_nope / v rows
out         = Attention(q, K, V, nonpad_kv_seqlen = nonpad, is_causal = 1)
```

The cache is a fixed `[1, 1, max_length, L + R]` buffer shared between past
and present. The converter sets `num_key_value_heads = 1`,
`head_size = L + R` and `past_present_share_buffer = true` in
`genai_config.json`. The model is still plain ONNX (opset 24) and runs
unfused on any EP that implements `TensorScatter` and `Attention` with
`nonpad_kv_seqlen`. hip-ep's `hip-fusion-transform` replaces the expansion
and the `Attention` with one `hip.mla_attention` per layer.

The converter reads the geometry (heads, nope, rope, v and latent widths)
from the graph and refuses any layer that doesn't have the MLA expansion it
expects. `kv_b_proj` is split into its `k_nope` and `v` rows:

- Symmetric int4 (Mistral-Small-4) stays int4 `MatMulNBits`.
- int4 with zero points (GLM-4.7-Flash) becomes fp16 `MatMul` weights,
  because the `hip.mla_attention` fusion takes no zero points. The fused op
  dequantizes int4 weights to fp16 itself, so this changes nothing at
  runtime, but it makes the new data file larger (411 MiB for GLM).

The Mistral-Small-4 export carries the residual stream scaled by 1/16
(without it, the BOS token overflows fp16 and every chat prompt returns NaN
logits) and has an int4 `MatMulNBits` lm_head. The converter leaves both as
they are and refuses an older Mistral-Small-4 export without the residual
scaling.

## Requirements

- Python 3.10 or newer with `pip install -r requirements.txt` (`onnx`,
  `numpy`).
- The destination must be on the same filesystem as the source. The model's
  external data (62 GB for Mistral-Small-4, 18 GB for GLM-4.7-Flash) is
  hard-linked, because ORT rejects external data that resolves outside the
  model directory. `--copy-data` copies it instead.
- Running the result on hip-ep needs ONNX `TensorScatter` and
  `nonpad_kv_seqlen` `Attention` support to compile it, and the
  `hip.mla_attention` op with its fusion for the speedup above. GLM-4.7-Flash
  gets a fused decode kernel for its geometry with #2269; without it, decode
  takes the decomposed path, which the GLM figures below use unless noted.

## Usage

```bash
pip install -r requirements.txt
python convert_mla.py <export dir> <mla model dir>
```

A conversion takes a second or two. Expected output:

```
geometry: heads=32 nope=64 rope=64 v=128 latent=256
latent cache: rewrote 36 attention layers, mla_latent.data 28 MiB
wrote <mla model dir> (1603 nodes)
```

for Mistral-Small-4, and for GLM-4.7-Flash:

```
geometry: heads=20 nope=192 rope=64 v=256 latent=512
latent cache: rewrote 47 attention layers, mla_latent.data 411 MiB
wrote <mla model dir> (2762 nodes)
```

The destination contains:
- symlinks to every entry of the source except the model, its external data
  and the `genai_config*.json` files;
- rewritten `genai_config*.json` files;
- the rewritten `model.onnx`, in `decoder/` if the source has it there;
- hard links to the model's original external data;
- the new data file `mla_latent.data` next to `model.onnx`.

The tool never writes into the source. It checks its input and rewrites the
graph before creating anything, and refuses an already converted model, a
source below opset 24, a destination that exists and is not empty, and a
destination inside the source.

## Checking that hip-ep fuses all layers

Dump the IR after each pass and count the fused ops in the decoder's
`hip-fusion-transform` output. Every layer should be `hip.mla_attention`
(36 for Mistral-Small-4, 47 for GLM-4.7-Flash), with no `hip.gqa_cached`
left:

```bash
HIPDNN_EP_IR_DUMP_PATH=/tmp/irdump HIPDNN_EP_IR_DUMP_TREE=1 HIPDNN_EP_IR_DUMP_AFTER_ONLY=1 \
  python bench_decode.py -m <mla model dir> -p 128 -g 8 -w 0
f=$(grep -l 'hip.mla_attention(' $(find /tmp/irdump* -name '*hip-fusion-transform*') | head -1)
grep -c 'hip.mla_attention(' "$f"   # 36 or 47
grep -c 'hip.gqa_cached(' "$f"    # 0
```

## Measuring

`bench_decode.py` is a text-only prefill and decode benchmark at fixed past
lengths. Rep 0 of each length includes one-time compilation; use rep 1 or
later:

```bash
python bench_decode.py -m <model dir> -p 128 2048 16384 --max-length 16512 -g 64 -r 2
```

Rep 1, decode in ms per token (median of 64 steps), prefill in seconds:

| Model | 128: prefill | 128: decode | 2048: prefill | 2048: decode | 16384: prefill | 16384: decode |
|---|---:|---:|---:|---:|---:|---:|
| Mistral-Small-4 export | 0.30 | 24.74 | 1.47 | 30.20 | 11.47 | 70.18 |
| Mistral-Small-4 MLA | 0.23 | 25.37 | 1.43 | 25.95 | 11.62 | 27.96 |
| GLM-4.7-Flash export | 0.115 | 19.68 | 1.004 | 29.05 | 15.13 | 90.27 |
| GLM-4.7-Flash MLA | 0.112 | 23.34 | 0.954 | 24.41 | 15.34 | 32.97 |
| GLM-4.7-Flash MLA, #2269 | | 21.7 | | 22.5 | | 26.5 |

The GLM-4.7-Flash rows are the mean of two interleaved rounds on one build.
The remaining gap at 128 tokens comes from the fp16 up-projections, which
the fused decode reads in full: about 9.2 MB per layer, against about 2.7 MB
for the original int4 `kv_b_proj`.

`eval_logits.py` records teacher-forced logits, so two models (or two builds)
can be compared by NLL, top-1 agreement and KL:

```bash
python eval_logits.py <export dir> base.npz --text <long text file> --bos
python eval_logits.py <mla model dir> mla.npz --text <long text file> --bos
python eval_logits.py --compare base.npz mla.npz
```

Both tools set `HIPDNN_EP_STRICT=1` unless it is already set, so a graph
hip-ep fails to compile stops the run instead of falling back to the CPU and
reporting CPU numbers. Set `HIPDNN_EP_STRICT=` (empty) to allow the fallback.

## Limitations

- **Prefill re-expansion.** For every prefill chunk (`search.chunk_size`,
  8192 in both exports), `hip.mla_attention` expands all valid cache rows
  into per-head K/V again, so its extra work grows with the square of the
  number of chunks. With 8192-token chunks a 16k prompt costs about 1-1.5%
  more prefill time; smaller chunks cost more (about 2.2 s at 16k with
  512-token chunks on Mistral-Small-4).
- **Duplicate value cache.** genai allocates a value cache next to every key
  cache. The graph never reads it, but `TensorScatter` keeps it in sync,
  which costs one more latent row per token and layer.
- **Numerics.** The fused decode reorders the math (absorbed `W_k` / `W_v`),
  so logits are not bit-identical to the export. Over 1024 teacher-forced
  tokens of the CI's `prompt_16k.txt`:
  - Mistral-Small-4, with BOS: mean KL against the export 0.017, top-1
    agreement 96.1%, perplexity 7.11 vs 7.12. The top-4 MoE routing turns
    small rounding differences into a few high-KL tokens (max KL 3.9).
  - GLM-4.7-Flash, after a 256-token context: mean KL 0.00095, top-1
    agreement 98.7%, perplexity 6.629 vs 6.614.

  Repeated runs of one model are bit-identical.
