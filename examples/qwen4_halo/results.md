<!--
Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
Licensed under the MIT License.
-->
# Qwen4-35B-A3B measurements

Measurements used AMD's INT4 group-32 ONNX export at revision `ddd740721c058a6cb261f39b37251c7f224fc874`, an AI Max+ PRO 395 with Radeon 8060S (96 GiB exposed GPU memory), an RX 9070 XT 16 GiB in an eGPU enclosure, and Windows Pro driver 32.0.31036.15. The private runtime was built from HIP EP 0.5.4 plus the changes in this PR and the companion AMDGPU allocator change, with custom kernels for gfx1151/gfx1201 and matching gfx1201 hipBLASLt data. [Per-run measurements](results.json)

Both requests arrive together. Each worker serializes operations on its selected GPU. The host transfers the full last-position logits for greedy selection. Long prompts repeat fixed text. Each request generates exactly 256 tokens, including after EOS. These results cover this harness and interconnect. An R9700 configuration requires measurement on that hardware.

The complete run covered 18 placement/context/concurrency cases, 42 timing runs and 63 requests. Each GPU also generated 23 tokens through the packaged GenAI multimodal processor with a text-only prompt. The generic GenAI benchmark CLI crashed during initial token append, so the matrix uses `model_mm.exe`.

Cross-device execution produced different logits and greedy sequences. The hybrid short check diverged at generated token five. Given identical preceding tokens, it agreed with the APU at 31 of 32 positions. Saving and restoring on the same physical GPU reproduced all logits exactly. Candidate timings with divergent output remain diagnostic.

Values are medians across completed repetitions. Both requests arrive together. The coordinator dispatches B after A's prefill, including any handoff. B's first-token latency includes that queue time.

| Prompt tokens | Output tokens per request | Placement | First token (s) | Generation (tok/s) | Handoff (ms) | Pair elapsed (s) | B first token (s) | A p95 gap (ms) | Pair speedup vs eGPU | Sequences matching APU | Short greedy check |
|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| 128 | 8 | apu | 0.178 | 45.362 | — | 0.689 | 0.387 | 151.959 | 5.86× | 3/3 | reference |
| 128 | 8 | egpu | 2.296 | 38.497 | — | 4.042 | 3.738 | 670.774 | 1.00× | 3/3 | pass |
| 128 | 8 | hybrid | 3.643 | 26.462 | 110.089 | 5.174 | 4.923 | 111.207 | 0.78× | 3/3 | differs |
| 8192 | 256 | apu | 3.687 | 44.796 | — | 18.370 | 7.448 | 45.227 | 6.32× | 9/9 | reference |
| 8192 | 256 | egpu | 52.055 | 40.591 | — | 116.184 | 103.210 | 51.532 | 1.00× | 3/9 | differs |
| 8192 | 256 | hybrid | 51.090 | 46.862 | 403.468 | 109.493 | 102.776 | 25.802 | 1.06× | 3/9 | differs |
| 32768 | 256 | apu | 15.695 | 42.412 | — | 43.032 | 31.522 | 50.526 | 13.37× | 9/9 | reference |
| 32768 | 256 | egpu | 209.837 | 35.001 | — | 575.424 | 378.611 | 787.649 | 1.00× | 3/9 | differs |
| 32768 | 256 | hybrid | 205.429 | 34.603 | 1178.727 | 417.500 | 410.829 | 36.506 | 1.38× | 3/9 | differs |

Rows marked **differs** give diagnostic timings. The short greedy continuation or tool turn differed from the APU reference. The check file also records next-token agreement when the candidate is fed the same token history.

Generation includes the first-to-second-token handoff gap. Pair speedup divides the eGPU-only makespan by the placement's makespan. These results apply to this 16 GB card and enclosure.

## Streaming while the second prompt runs

The longest gap is the maximum time between consecutive tokens in A, summarized by the median across repetitions. It captures a single long stall that the 95th percentile can miss. Overlap is measured from synchronous worker intervals.

| Prompt tokens | Placement | A first-to-last token (s) | A longest token gap (s) | A arrival-to-completion (s) | A decode overlapping B prefill (s) |
|---:|---|---:|---:|---:|---:|
| 128 | apu | 0.453 | 0.196 | 0.644 | 0.000 |
| 128 | egpu | 1.197 | 0.935 | 3.992 | 0.000 |
| 128 | hybrid | 0.303 | 0.145 | 3.999 | 0.082 |
| 8192 | apu | 14.616 | 3.733 | 18.326 | 0.000 |
| 8192 | egpu | 62.771 | 51.505 | 116.142 | 0.000 |
| 8192 | hybrid | 6.295 | 0.443 | 57.508 | 5.501 |
| 32768 | apu | 27.301 | 4.014 | 42.920 | 0.000 |
| 32768 | egpu | 387.000 | 49.554 | 573.537 | 0.000 |
| 32768 | hybrid | 7.400 | 1.230 | 212.377 | 5.032 |

## Expert placement

In the diagnostic trace, the APU loaded 18,182,307,840 bytes of expert weights into a resident cache. The 9070 XT used a slot cache. Its 8K prefill copied 4,701,831,168 expert bytes in the eGPU-only run and 5,758,322,688 bytes in the hybrid run. The observed APU decode step needed zero additional expert uploads. These are software payload sizes.

The AI Max alone finished both long-prompt requests fastest. The hybrid reduced the pair completion time versus the 9070 XT alone by 5.8% at 8K and 27.4% at 32K. Its strongest effect was the reduction in A's longest streaming pause. At 32K, B received its first token 32 seconds later with the hybrid while A finished 361 seconds earlier.
