<!--
Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
Licensed under the MIT License.
-->
# MIGraphX Backend and Whole-Graph Backend Selection — Design

**Date:** 2026-11-26
**Document Type:** Design
**Status:** Draft (validated on Windows Strix Halo; see section 7)

---

## 1. Overview

hip-ep can run a session's graph through one of two backends:

- **HIP** — the hip-ep compiler (MorphiZen → MLIR → LLVM bitcode). Unchanged.
- **MIGraphX** — the MIGraphX library parses the ONNX model file and compiles
  it for the GPU.

The choice is made once per session, in `GetCapability`, for the **whole
graph**. A session never mixes backends, and the MIGraphX path never splits a
graph: it claims every node or none.

```
ORT GetCapability(graph)
   │
   ├─ gpu_backend=migraphx ──────────────► MIGraphX: eligible? compiled? ─► claim all / claim none
   │
   ├─ gpu_backend=hip ───► HIP compile ──► claimed by HIP / claim none
   │
   └─ gpu_backend=auto ──► plan_backends(graph summary) ──► ordered list, e.g. [MIGraphX, HIP]
          (default)             │
                                └─ try each backend in order; the first that compiles claims all
                                   nodes; if none compiles ─► claim none
```

"Claim none" leaves the nodes to the next EP (normally ORT's CPU EP). With
`session.disable_cpu_ep_fallback=1`, session creation fails instead.

## 2. Provider option

| Key | Values | Default |
|---|---|---|
| `gpu_backend` | `hip`, `migraphx`, `auto` | `auto` |

Values are exact and case-sensitive. Any other value makes EP creation fail
with `invalid provider option gpu_backend='<value>'; expected hip, migraphx or
auto`.

When the provider option is absent, the environment variable
`HIPDNN_EP_GPU_BACKEND` (same values) is used, read when each session creates
the EP. It is for harnesses that cannot pass provider options, such as
`onnxruntime_perf_test` through the umbrella EP or CI jobs. An invalid value
fails the same way and names `HIPDNN_EP_GPU_BACKEND`.

`migraphx` never falls back to HIP and `hip` never uses MIGraphX: they are the
switches used to measure one path on its own. `auto` follows the routing policy
in section 3. Without the plugin, `auto` gives the same result as `hip`.

## 3. Routing policy v3

Source: `morphizen/ort-bridge/src/backend-routing.{hpp,cpp}`
(`kRoutingPolicyVersion = 3`).

`GetCapability` builds a `GraphSummary` (op counts, input names, model path,
static input/output dims) and calls `plan_backends(requested, summary,
ep_context)`. It returns a `BackendPlan`: an ordered backend list, the rule
that produced it and a reason. `GetCapability` tries each backend in order and
the first one that compiles the whole graph claims it. A backend that fails
(HIP compile failure, MIGraphX ineligible or compile error, output-count
mismatch) only moves the session to the next backend in the list.

Fixed outcomes, checked before the rule table:

| Condition | Order | Rule name |
|---|---|---|
| `gpu_backend=hip` | HIP | `requested` |
| `gpu_backend=migraphx` | MIGraphX | `requested` |
| `auto`, graph not MIGraphX-eligible (table below) | HIP | `migraphx-ineligible` |
| `auto`, `ep.context_enable=1` | HIP | `ep-context` |

`auto` rule table (`kAutoRules`, first match wins):

| Rule | Applies when | Order | Why |
|---|---|---|---|
| `large-weights` | Constant initializers (weights) above `kLargeWeightBytes` = 1 GiB, sized from shapes and element types without reading external data | HIP only | When a MIGraphX compile pass fails, MIGraphX saves the whole program, weights included, to `/tmp/migraphx/<pass>.mxr` before throwing (`pass_manager.cpp`, no option to turn it off). On swinv2-base-8x2048x3072 (2254 MiB of weights) that save exhausted 30 GB and 62 GB Linux hosts and the process was killed before any fallback; HIP alone runs it in 2.1 GB. No MIGraphX fallback either: a failed HIP compile would hand the graph to that same failure. Checked before `quantized`. The largest model measured faster on MIGraphX had 488 MiB of weights |
| `quantized` | Any `QuantizeLinear`, `DequantizeLinear`, `DynamicQuantizeLinear`, `QLinearConv`, `QLinearMatMul`, `MatMulInteger`, `ConvInteger`, `MatMulNBits` | HIP, MIGraphX | hip-ep has tuned INT8/INT4 paths; MIGraphX quantized accuracy is not validated here |
| `default` | Everything else | MIGraphX, HIP | MIGraphX measured faster at equal accuracy (below) |

Evidence (Strix Halo gfx1151, Windows and Linux, cosine against ORT CPU equal
on both backends): MIGraphX was faster on every CNN (2x-5.5x: ResNet-50,
MobileNetV2, EfficientNet, HRNet, YOLO, DeepLabV3, SSD, BEVFormer, the ten
Topaz image models, ESRGAN), every
transformer-style graph (CLIP 1.15x, SAM2 encoder 1.3x and decoder 2.5x,
DETR 2.5x, Swin/SwinV2 1.4x-2.7x) and CenterPoint (3.3x, which has
`GridSample`); HIP was faster only on simplebev (MIGraphX 0.6x). Policy v2
sent only convolution-dominated graphs to MIGraphX and kept `GridSample`
graphs on HIP.

Costs of trying MIGraphX first:
- Session creation is longer: MIGraphX compiles in 10-95 s on these models
  against 2-22 s for HIP.
- A graph MIGraphX cannot compile spends that time failing before HIP takes
  it, up to 30-40 min for the 8x-batch SwinV2 models and DeepSORT. Bounding
  the compile time needs a MIGraphX option or a fast pre-check; neither
  exists in the C API used here.

A new rule is one row in `kAutoRules` (name, predicate on `GraphSummary`,
first backend, whether to fall back to the other, reason); a new backend is
one `GpuBackend` value and one `GraphBackend` implementation.

MIGraphX eligibility (`migraphx_eligibility`):

| Rule | Why |
|---|---|
| The session has a model file path | The plugin parses the file; a session created from bytes has no path |
| Every graph input has static dims | MIGraphX compiles for one shape |
| Every graph output has static dims | Outputs are allocated before the run; there is no in-graph output allocation |
| No `GroupQueryAttention`, `PagedAttention`, `SparseAttention`, `LSTM`, `GRU`, `RNN` | State that persists across runs stays with HIP, which owns KV caches today |
| No graph input whose name starts with `past_` | Same: a KV-cache input |

Every decision is logged at ORT INFO level and through `MY_LOG(1)`. `tried`
lists the backends that failed before the chosen one:

```
hip-ep backend=migraphx policy_version=3 requested=auto rule=default reason=MIGraphX measured faster on non-quantized graphs
hip-ep backend=hip policy_version=3 requested=auto rule=default reason=MIGraphX measured faster on non-quantized graphs tried=[migraphx: unavailable: <error>]
hip-ep backend=none policy_version=3 requested=migraphx rule=requested reason=gpu_backend=migraphx tried=[migraphx: ineligible: <reason>]
```

The first run of each compiled graph also logs, at ORT INFO level, the
backend that executed it and where each input tensor lives, so GPU execution
is proven rather than inferred from accuracy (a graph hip-ep does not claim
runs on ORT's CPU EP and logs no run line):

```
hip-ep run backend=migraphx node=<fused node> inputs=1 memory=[GPU:0(MorphiZen)]
```

Any change to these rules bumps `kRoutingPolicyVersion` and updates
`test/runtime/test_backend_routing.cpp`.

## 4. Components and contracts

```
libhipgpu.so (EP)                                      hipep_migraphx.so (plugin)
  morphizen-ep.cpp                                       lib/Backend/MIGraphX/
    GetCapability: summarize_graph ─► plan_backends        hipep_migraphx_plugin.cpp
      ─► for each backend in order: analyze, claim           links migraphx::c
    Compile ─► selected backend's compile()                implements migraphx-plugin-abi.hpp
  graph-backend.{hpp,cpp}  (GraphBackend interface)
    HipGraphBackend      ─► MorphiZen/MLIR compile (unchanged)
    MigraphxGraphBackend ─► migraphx-backend.cpp ── dlopen (C ABI v1) ──►
                              MigraphxProgram
```

- **Backend interface** (`GraphBackend` in
  `morphizen/ort-bridge/src/graph-backend.hpp`). Every whole-graph backend
  implements:

  | Method | Contract |
  |---|---|
  | `id()` | The `GpuBackend` value routing uses |
  | `analyze(RoutingGraph)` | Why the backend cannot run the graph, or empty. No compilation |
  | `claim(graph, facts, support, claimed, why_not)` | Compile the whole graph and add its nodes to fuse. Hard ORT errors return a status; a graph the backend cannot compile sets `why_not` so the next backend can try |
  | `compile(...)` | ORT `Compile` for the claimed nodes |
  | `reset()` | Drop compiled state; called after each claim round on every backend that did not claim the graph, so a repeated `GetCapability` for the same graph reuses the compiled program |

  `GetCapability` runs `plan_backends`, then asks each backend in plan order.
  The first that claims becomes the selected backend, and `Compile` goes to it
  only. The HIP backend is an adapter over the existing MorphiZen compile
  (`TryClaimHip`, `CompileHip`); its code and the generated
  `inference_compute(state, inputs)` ABI are unchanged. `MigraphxGraphBackend`
  owns the compiled MIGraphX program and output mapping.

  A new backend is a `GpuBackend` value, a `GraphBackend` implementation and one
  `backends_.push_back` in the `MorphiZenEP` constructor; a routing rule that
  prefers it is a row in `kAutoRules`. Not in the interface yet:
  `serialize`/`compatibility` (needed for a backend-aware EPContext manifest)
  and per-run `prepare(shapes)` (needed for dynamic shapes). They are added
  with those features.

- **Only the plugin links MIGraphX.** `libhipgpu` loads
  `hipep_migraphx.so` / `hipep_migraphx.dll` from its own directory on first
  use. When the plugin is missing or cannot load (for example MIGraphX's own
  libraries are not on the loader path), the MIGraphX path reports
  "unavailable" and `auto` keeps today's behaviour.
  `HIPDNN_EP_MIGRAPHX_PLUGIN_DIR` overrides the directory (tests use it to
  load a mock plugin). Loading is `dlopen` on Linux and `LoadLibraryW` on
  Windows (`morphizen-utils` `Plugin::get`); the plugin's own dependency on
  `libmigraphx_c.so` resolves through its `$ORIGIN` rpath.
- **Windows DLL search.** In a pip install the package directory is not on
  the DLL search path, and Windows does not search a DLL's own directory for
  that DLL's imports. The EP therefore loads, from its own directory and with
  `LOAD_WITH_ALTERED_SEARCH_PATH`: the plugin (so `migraphx_c.dll` resolves),
  `migraphx_gpu.dll` (MIGraphX loads its GPU target by bare name at compile
  time; without the preload: `Error loading DLL: migraphx_gpu.dll (126)`), and,
  in the HIP path's JIT (`LlvmIrJit.cpp`), `hipblaslt.dll` (it imports
  `tensilelite-host.dll`; without this: `Symbols not found: [ hipblasLtCreate,
  ... ]` for every hipBLASLt model in a wheel install). Each library is tried
  next to the EP first, then by bare name, so PATH-based setups keep working.
- **C ABI** (`morphizen/ort-bridge/src/migraphx-plugin-abi.hpp`,
  `HIPEP_MGX_PLUGIN_ABI_VERSION 1`): compile, output count, output shape, run,
  release. No MIGraphX or ORT type crosses it. Errors are returned as an int
  plus a message buffer; no exception crosses it.
- **Compile** (during `GetCapability`, so a failure can still fall back):
  `parse_onnx(model_path)` with the static input shapes from the ORT graph,
  `offload_copy=false` (bind ORT's device buffers directly), `fast_math=false`
  (match ORT's MIGraphX EP numerics), target `gpu`. The plugin records the
  program's output parameters `<module>:#output_<i>`; their count must equal
  the graph's output count.
- **Claim**: every node in one fused node, with
  `drop_constant_initializers=true` (MIGraphX reads weights from the file).
- **Compute**: check each input shape equals the compiled shape; allocate
  outputs with `KernelContext_GetOutput`; bind inputs by name and outputs by
  index; `run_async` on a HIP stream the plugin owns per compiled program,
  then `hipStreamSynchronize`, because hip-ep is not stream-aware and ORT reads
  outputs as soon as `Compute` returns. A mutex serializes runs of one compiled
  program. Errors return an `OrtStatus`. Do not use
  `program::experimental_get_context()`: the C API returns a heap copy of the
  context on every call and has no destroy, so calling it per run leaks a GPU
  context each time (about 15 MiB per run on Strix Halo).
- **Strided outputs**: MIGraphX may give an output parameter a non-standard
  layout (simplebev's `raw_feat`, `feat` and `instance_offset` come out in
  H,C,W memory order). ORT tensors are row-major, so for each such output the
  plugin compiles a one-op `contiguous` program, binds a device scratch buffer
  (`hipMalloc`, hence the plugin's `hip::host` link) as the main program's
  output, and copies into the ORT buffer after `eval`.

## 5. Build

```
python build.py ... --cmake_extra_defines HIPDNN_EP_ENABLE_MIGRAPHX=ON \
                    --cmake_prefix_path "<ORT>;<MIGRAPHX_SDK>"
```

`HIPDNN_EP_ENABLE_MIGRAPHX` (default `OFF`) adds `lib/Backend/MIGraphX`, which
needs `find_package(migraphx)`. With the option off nothing about the build
changes; `libhipgpu` never links MIGraphX either way.

Windows CI (`windows-build-real.yml`) builds the plugin against the
`migraphx_windows` SDK from `cmake/deps.txt` (`-Dmigraphx_DIR=<sdk>/lib/cmake/migraphx`),
the same SDK the amdgpu-ep build uses, so the MIGraphX runtime DLLs already in
`gpu-test-package` match it.

Linux has no pinned SDK yet. The plugin was built and verified against the
`migraphx_libs 2.18.0+rocm10.1.0` wheel (headers, CMake package and
`libmigraphx*.so`), whose HIP runtime is TheRock 10.1.0's `libamdhip64.so.7`,
the same one hip-ep uses. The MIGraphX and HIP runtimes must come from the same
ROCm release; a mismatch fails inside `migraphx::make_target("gpu")`. At run
time `libmigraphx*.so` must be on the loader path or next to the plugin.

## 6. Decisions and deviations from the execution plan

| Topic | Decision | Reason |
|---|---|---|
| ONNX source | Model file path (plan option B) | No protobuf export; follows the "no raw ONNX protobuf" rule. Sessions from bytes are ineligible |
| Default | `auto` | MIGraphX first except for quantized graphs (measured faster on all but one of the models above); any compile failure falls back to the other backend |
| Linking | Separate plugin, loaded at run time | `libhipgpu` builds and runs where MIGraphX is absent; keeps MIGraphX's LLVM/COMGR out of the EP's link |
| Policy storage | Rule table in code (`kAutoRules`, `kRoutingPolicyVersion`) | Rules are op-count predicates; a data file adds parsing and versioning for a handful of rows |
| Execution | `run_async` on a plugin-owned stream + stream sync | hip-ep is not stream-aware; running on ORT's stream comes with stream support |
| Backend interface | `GraphBackend` (`analyze`/`claim`/`compile`/`reset`); HIP as an adapter over the existing compile | Matches the proposal's `BackendCompiler`/`BackendExecutable` roles; routing and `Compile` have no backend-specific branches. `serialize`/`compatibility`/`prepare` are deferred to EPContext and dynamic-shape work |
| EPContext | Not supported on the MIGraphX path (`ORT_NOT_IMPLEMENTED`) | Needs an `.mxr` save/load design |

## 7. Not in this change (open items)

- **GPU validation.** Strix Halo (gfx1151) only: Windows through CI (section
  8) and Jenkins `daily_hip_ep_onnx`; Linux through Jenkins and direct runs on
  the team's Strix Halo hosts. Strix Point (gfx1150) and Krackan (gfx1152) are
  not run. The routing rules do not look at the GPU model yet.
- **LLMs** do not reach MIGraphX: KV-cache ops or `past_*` inputs and symbolic
  sequence lengths make them ineligible, and INT4 weights or more than 1 GiB of
  weights put HIP first. No LLM was measured on MIGraphX.
- **MIGraphX compile failures.** Three of the Jenkins vision models do not
  compile in MIGraphX itself (`bevformer-tiny-temporal-sim`: `simplify_reshapes:
  vector too long`; the two 8x Swin-v2 models: `BROADCAST: (target rank 6 -
  axis 1) is less than input rank 6`), nor does DeepSORT (TopK inside a Loop:
  `adaptive_topk_benchmark: all candidates failed to run`). Under `auto` the
  first three fall back to HIP after the failed compile. DeepSORT falls back to
  HIP too since Elu is decomposed for the HIP path (`EluConversion.cpp`), after
  the failed MIGraphX compile (about 40 min on Strix Halo).
- **MIGraphX error text.** The C API reports only "Failed to call function";
  MIGraphX prints the cause to stderr, which the plugin does not capture.
- **Session memory.** 15 SqueezeNet create/run/destroy cycles: Windows HIP
  -0.1 MiB per cycle, MIGraphX +2.4 MiB per cycle with no trend (the umbrella
  EP's standalone MIGraphX: +4.7); Linux HIP flat, MIGraphX one warm-up step
  (4860 -> 5898 MiB) then shrinking increments settling near 6134 MiB, the same
  pattern as the plugin alone, i.e. MIGraphX's own caching. A longer soak has
  not been run.
- **Host memory during MIGraphX compile.** Even a successful compile can need
  much host memory on large activations (swinv2-base-2048x3072, 469 MiB of
  weights: 12.4 GB peak against HIP's ~2 GB). The 1 GiB `large-weights` rule
  only covers the failed-pass program save.
- **Comparing with standalone MIGraphX needs matched timing scope.**
  `migraphx-driver perf` times only the GPU program; an ORT `session.run`
  also copies outputs to the host, so against the driver hip-ep looks slower
  on models with large outputs (SAM2 decoder, 17.8 MB of outputs: 2.62 vs 1.92
  ms). Through the same ORT harness hip-ep's MIGraphX path matches the
  standalone MIGraphX EP (umbrella amdgpu-ep, `profile=migraphx`, built for
  Linux): SAM2 decoder 2.57 vs 3.23 ms, DeepLabV3 4.52 vs 4.63, YOLO12n 2.46
  vs 2.78, CenterPoint 19.73 vs 19.77, ResNet-50 2.85 vs 2.82 (P50, Linux
  Strix Halo). Windows CI compares through `onnxruntime_perf_test` for both.
- **Device selection.** Both backends still use HIP device 0, so nonzero-device
  and multi-GPU behaviour (MI300-class hosts) is not covered.
- **Dynamic shapes**, quantization options, `.mxr` caching.
- **Accuracy and performance gates.** CI gates MIGraphX cosine >= 0.999
  against ORT CPU on its CNNs; the planned `allclose(atol=1e-3, rtol=1e-3)` and
  the 5% P50 target against standalone MIGraphX are reported, not enforced.
- **Packaging**: the Windows `onnxruntime_ep_hip` wheel ships
  `hipep_migraphx.dll` next to `hipgpu.dll`, but not the MIGraphX runtime. The
  runtime (`migraphx*.dll`) comes from the `onnxruntime_ep_amdgpu` umbrella
  wheel, which installs into the same directory and is built from the same
  MIGraphX SDK (`cmake/deps.txt`). With only the hip-ep wheel the plugin fails
  to load: `auto` stays on HIP and `migraphx` claims nothing. CI checks the
  two-wheel install. The Linux wheel and a Linux CI build of the plugin are
  not done.
- **Coexistence** of the HIP and MIGraphX runtimes in one process is checked
  on Windows by the CI step in section 8 and was checked by hand on Linux:
  with `LD_DEBUG=libs`, `libamdhip64`, `libamd_comgr`, `libhiprtc`,
  `libhsa-runtime64`, `libhipblaslt`, the shared `libLLVM.so` and
  `libmigraphx*.so` are each initialised once from one path, and `libhipgpu.so`
  exports only `CreateEpFactories` / `ReleaseEpFactory` (its LLVM/MLIR is
  linked privately). There is no Linux CI job for this yet.
- **Unbound outputs.** When MIGraphX creates no `#output_N` parameter for an
  output, the compile is rejected (output count mismatch) instead of copying
  the returned argument as the umbrella EP does.

## 8. Tests

| Test | Needs GPU | Checks |
|---|---|---|
| `BackendRoutingUnitTest` (`test/runtime/test_backend_routing.cpp`) | No | Option parsing; every eligibility rule; every policy v3 rule (including the 1 GiB weight boundary) and fixed outcome on op mixes of real models (ResNet, Swin, QDQ, MatMulNBits, GridSample) |
| `MlirE2ETest.InvalidGpuBackendFailsSession` | No (mock) | A misspelt value fails session creation and names `gpu_backend` |
| `MlirE2ETest.MigraphxWithoutPluginClaimsNothing` | No (mock) | `gpu_backend=migraphx` never falls back to HIP |
| `MlirE2ETest.TwoLayerConvSession` | No (mock) | Default `auto` without the plugin still runs a convolution graph on HIP |
| CI step "Run MIGraphX backend smoke test (GPU)" (`windows-gpu-test.yml`) | Yes (Strix Halo runner) | `two_layer_conv` (`gpu_backend=migraphx`) and `selu_two_io` (`auto`) must log `backend=migraphx`; every case must also log the first-run line naming the expected backend with all inputs in GPU memory (`migraphx_ci_helpers.ps1`); ONNX Model Zoo ResNet-50, MobileNetV2, SqueezeNet 1.1 and EfficientNet-Lite4 (batch fixed to 1 by `fetch_migraphx_cnn_models.py`) run on MIGraphX and on HIP. Each is compared with ORT CPU (cosine, max abs, top-1) and timed (P50). Fails when a MIGraphX cosine is below 0.999 |
| CI step "Run Physical AI stand-in models (GPU)" (`fetch_physical_ai_standins.py`, cached in the runner workspace) | Yes (Strix Halo runner) | Public stand-ins for the AIESW-51526 list (EfficientNetV2-S, HRNet-W64, YOLOv10n, CLIP ViT-B/16 vision, DeepLabV3-MobileViT, SAM2.1 hiera-tiny encoder with external `.onnx_data` weights) with `auto`, `migraphx` and `hip` against ORT CPU; reports the rule, backend, cosine and P50. YOLOv10n gets a real image (`bus.jpg`) and is compared by detections (`compare_detections.py`: same class, IoU >= 0.9, score within 0.01), because its top-300 output rows are score-ordered and near-tied rows reorder under any rounding difference (CPU against CPU with 1e-6 input noise: raw cosine 0.954). Gate: `auto` runs and matches ORT CPU; the step does not fail the job |
| CI step "Run MIGraphX + HIP coexistence check (Python)" (`migraphx_coexistence_check.py`) | Yes (Strix Halo runner) | A `hip` and a `migraphx` session of ResNet-50 in one process, run alternately, both cosine >= 0.999 against ORT CPU; repeated MIGraphX session create/run/destroy with process memory reported |
| CI step "Run MIGraphX from the Python wheel" | Yes (Strix Halo runner) | Fresh venv with only the `onnxruntime_ep_hip` and `onnxruntime_ep_amdgpu` wheels (gpu-test-package not on PATH): checks `hipgpu.dll`, `hipep_migraphx.dll` and `migraphx_c.dll` in the package directory, then HIP and MIGraphX ResNet-50 sessions in one process and fp16 ResNet-50 accuracy |
| `MigraphxMockE2ETest` (`backend-mlir-compiler/test/test_e2e_migraphx_mock.cpp`) | No (mock runtime + mock plugin) | `HIPDNN_EP_GPU_BACKEND` selection, override by the provider option, invalid value; whole-graph claim and input/output binding; `auto` sends non-quantized graphs to MIGraphX first and falls back to HIP when MIGraphX fails, keeps a quantized graph on HIP and uses MIGraphX when HIP cannot compile it, stays on HIP with EPContext; the first-run log names the backend; `hip` never uses MIGraphX; each eligibility rule on a real ORT graph; in-memory sessions; CPU fallback unchanged; compile failure, output-count mismatch, run failure, EPContext rejection |

`MigraphxMockE2ETest` loads `mock_migraphx_plugin.cpp`, which implements the
plugin ABI without MIGraphX and writes
`output[j] = sum_i (i + 1) * input[i] + 100 * (j + 1)`, so each test can tell
which backend produced a result and how buffers were bound. Its models come
from `backend-mlir-compiler/test/gen_migraphx_routing_models.py`. Like
`MlirE2ETest`, it is run directly (`test-e2e-migraphx-mock`); CTest does not
register tests under `backend-mlir-compiler/` because `enable_testing()` runs
after that directory is added. CI builds it with
`morphizen_ENABLE_UNIT_TEST=ON` and runs it in the Windows mock build
(`windows-build-mock.yml`, step "MIGraphX routing mock E2E test").
