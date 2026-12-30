<!--
Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
Licensed under the MIT License.
-->
# The Loom compiler backend

This is the architecture reference for hip-ep's Loom backend. It explains how
the parts fit, lists the rules every change keeps, records the decisions
behind them and describes how the backend grows beyond its first operator.
Packed matmul is that first operator; its operation contract, image and GGML
integration are in [packed-matmul-loom-backend.md](packed-matmul-loom-backend.md).
Read this note before a non-trivial change, and update it when a decision
changes.

## Contents

- [What the backend does](#what-the-backend-does)
- [Status](#status)
- [Rules every change keeps](#rules-every-change-keeps)
- [Compile time and launch time](#compile-time-and-launch-time)
- [Layers and ownership](#layers-and-ownership)
- [Compilation](#compilation)
- [Execution](#execution)
- [Schedules](#schedules)
- [Formats, targets and frontends](#formats-targets-and-frontends)
- [Toolchain, package and identity](#toolchain-package-and-identity)
- [Validation and performance](#validation-and-performance)
- [Scaling the backend](#scaling-the-backend)
- [Roadmap](#roadmap)
- [Decisions](#decisions)
- [Where to read more](#where-to-read-more)

## What the backend does

[Loom](https://github.com/ROCm/hrx-system) compiles kernel *recipes*, written
in the Loom language, to AMDGPU code objects. hip-ep uses it as an optional,
in-tree compiler backend (`HIP_EP_ENABLE_LOOM`, off by default). A frontend
emits a HIP IR operation; after bufferization the backend compiles that
operation ahead of time into an *image* (code objects, a dispatch list and
their argument sources) and a *grid function* (host code that picks the
dispatch and its grid at launch). The HIP-to-LLVM conversion replaces the
operation with a call to the operator's launcher, which runs on the session's
HIP stream like every other hip-ep kernel. The runtime never runs Loom.

```mermaid
flowchart LR
  GGML[GGML frontend] -->|admission| OP[HIP IR operation<br/>hip.matmul_packed]
  ONNX[ONNX frontend, later] -.-> OP
  OP -->|bufferization| BUF[buffered operation]
  BUF -->|Loom compile pass| LOOM[Loom backend<br/>lib/Loom]
  LOOM -->|image + grid function| LOWER[HIP-to-LLVM:<br/>launcher call, grid function in model code]
  LOWER --> RT[model runtime:<br/>check image, evaluate grid, launch on the session stream]
```

One recipe set serves every weight format and GPU target: a format is a
decoder plugged into format-blind kernels, a target is a set of hardware facts
and measured schedules, and the kernel for one operation instance is
specialized at compile time. Because kernels are compiled from recipes, work
around an operation (an epilogue, the next elementwise operation) can later be
compiled into the same kernel for every format and target at once.

## Status

| Area | Today | Next |
|---|---|---|
| Operators | Packed matmul (`hip.matmul_packed`): 27 GGUF block formats, F16 or F32 storage | [Operator providers](#operator-providers), then fused epilogues and further operators |
| Targets | gfx1151 (RDNA 3.5) and gfx1201 (RDNA4), from the RDNA3 and RDNA4 recipe families | More RDNA processors: a target recipe, a toolchain target and optional schedules |
| Frontends | GGML (`hipep_backend`, the GGML-to-HIP conversion) | ONNX `MatMulNBits` emitting the same operation |
| Platforms | Linux and [Windows](#windows) | gfx1201 on Windows; the Loom GPU tests on the Windows CI runners |
| Schedules | Built-in rules, per-target rules and generated tables in each operator's `Schedules` folder | Per-operator schedule variables when a second operator brings schedules |

## Rules every change keeps

1. **Loom off changes nothing.** Without `HIP_EP_ENABLE_LOOM`, hip-ep builds,
   links and registers tests exactly as before, and no frontend emits an
   operation only Loom can run.
2. **Compute is format-blind.** Outside `lib/Loom/Formats`, no recipe tests or
   switches on a format or calls a function named after one, and no schedule
   entry names a format. Kernels reach decoders through capabilities, and every
   capability has a generic path. `Loom.FormatBlindRecipes` enforces it.
3. **Schedule is separate from compute.** Kernels and cores compute; what runs
   for a given shape and row count is decided by schedule rules and tables
   ([Schedules](#schedules)). A schedule depends on the target, output storage
   and shape, never on the format, except through a measured, qualified
   capability that names the decoders it was measured on.
4. **Targets stay independent.** A path tuned on one GPU sits behind a template
   that is off by default and is enabled in that target's rules. A change shows
   that other targets' compiled images are byte-identical.
5. **Admission matches lowering.** The frontend and the backend decide with one
   shared check, so an operation the frontend admits always compiles.
6. **Numerics follow the operation's contract.** An operation states the
   arithmetic it permits; the backend compiles only what it implements and
   refuses the rest. A claim of identical results needs byte-identical outputs,
   not equal error statistics. Cheaper arithmetic (8-bit activations, F16
   accumulation) needs the maintainers' decision first.
7. **Schedule data is generated and qualified.** Tables come from measured
   sources through a generator, never by hand. A schedule change passes a
   census, diff-timing and a held-out set before it ships
   ([Validation](#validation-and-performance)).
8. **Each piece has one owner.** Operator-specific code lives under
   `lib/Loom/Ops/<Name>`; shared code lives in `Core`, `Formats`, `Targets` and
   `Runtime`. Nothing shared switches on an operator name.
9. **The image is the contract between compile and run.** The compiler writes
   it, the launcher consumes it, and neither reaches into the other.
10. **Identity covers everything that changes output.** The package identity
    (toolchain, recipes, schedules, compiler sources), the board (processor and
    compute-unit count) and the accepted formats key every cached compiled
    model.

## Compile time and launch time

Everything that shapes a kernel except the row count is known at compile
time, so each kernel is specialized once per operation instance. The row count
M arrives at launch, and the grid function, which is ordinary host code in the
compiled model, turns it into a dispatch choice and a grid.

```text
compile time, once per operation instance       launch time, every call
  format, N, K, storage, arithmetic,              M (rows)
  processor, compute-unit count                      |
        |                                            v
        v                                     grid function (host code)
  recipes + schedule rules + schedule table  -> selects one dispatch,
        |                                        its grid and scalars
        v                                            |
  image: a code object for every dispatch            v
  the schedule can choose for this shape       launcher: one HIP launch
```

Loom's command compiler keeps M open as an *issue scalar*: preparation
produces host issue functions that compute launch counts and scalar kernel
arguments from M, and hip-ep translates them into the grid function
(ROCm/hrx-system#3770 added the host evaluation this relies on). One compiled
image therefore serves every M, and the schedule stays in the recipes instead
of in hand-written host code. For a packed matmul at fixed N and K, for
example, small M selects a row kernel with a grid over output columns, and
prefill-sized M selects a matrix-core tile with a grid over row and column
tiles; both dispatches are in the same image, and the decoder they inline is
the same.

## Layers and ownership

| Layer | Owns |
|---|---|
| `lib/Loom/Core` | device target query, host-launch lowering (the grid function), nearest-shape schedule forwarding |
| `lib/Loom/Runtime` | image schema and checks, device profile, the launcher |
| `lib/Loom/Formats` | the format registry (`Formats.def`), decoder recipes, capability declarations, codebooks |
| `lib/Loom/Targets` | processor recipes: wave size, hardware facts, grid limits, target flags |
| `lib/Loom/Ops/<Name>` | one operator: its compile pass entry, compiler, lowering, recipes (`Recipes/`) and schedules (`Schedules/`) |
| `lib/Loom/Toolchain`, `lib/Loom/Tools/prepare` | the pinned toolchain build and `hip-loom-prepare`, the command preparation tool |
| `include/hip/Loom/Loom.h` | the only declarations the rest of hip-ep sees |
| `test/unit/loom`, `test/lit/Loom` | the `Loom.*` tests |

What a change touches:

| Change | Touches |
|---|---|
| A new format | a decoder recipe, a `Formats.def` row and its capability declarations; no kernel |
| A new target | its target recipe and flags, the toolchain target list, optionally per-operator rules and tables |
| A tuned fast path | a generic kernel or core keyed on a capability, a template that defaults to today's behavior, the target's rules |
| A schedule table | the operator's `Schedules/sources` and generator options, then `regenerate.py` |
| A new operator | its own `lib/Loom/Ops/<Name>` with recipes and schedules, its provider ([Operator providers](#operator-providers)) and its tests |

## Compilation

With Loom enabled, `lib/Dialect/Hip/Transforms/Pipelines.cpp` fills four hooks:
the compile pass runs after bufferization and before op-state slot assignment,
`convert-hip-to-llvm` applies the backend's lowering, one query reports what the
backend accepts (packed matmul: its formats), and the package identity joins
the compiler identity. For each operation instance the backend:

1. **Checks the target.** `Core/DeviceTarget` reads the processor and its
   physical compute-unit count. An operation the backend cannot compile for
   this target is refused before any work, with the same rule the frontend's
   admission used.
2. **Links the recipe root** (`loom-link`): the operator's entry recipe with
   the shared decoders, cores and target facts, the processor's generated
   schedule libraries and rules from the operator's package directory, and a
   forwarding library when the shape is not in the table.
3. **Prepares the command** (`hip-loom-prepare`): Loom's command compiler
   builds the command product with M as an issue scalar and writes the
   bindings, one kernel request per device unit, the dispatch list and the
   host issue functions.
4. **Compiles each device unit** (`loom-compile`) to a code object.
5. **Assembles the image and grid function** and adds them to the module: the
   image as a global and the grid function as host code
   (`Core/HostLaunchLowering`), both referenced by the operation for its
   lowering.

Core runs tools as subprocesses from the verified package. One pool per
compilation runs the providers' product preparations and device units.
Each provider assigns product indices and adds images and grid functions
in first-use order so the modules are byte-identical at every job count.
By default the pool uses one job per physical core, falling back to hardware
threads if the physical count is unavailable. The positive `jobs` pass
option takes precedence over `HIP_EP_LOOM_COMPILE_JOBS`. Set either to `1`
for serial compiles. An invalid environment value emits a warning and uses
the default. The compiled model is cached separately from the recipe
outputs described below.

Providers describe tool inputs as a recipe invocation with ordered arguments
and named generated files. The session hashes the invocation, package identity,
target and child environment to share identical tool work across providers.
Core stages the inputs, runs the tools and returns named outputs. Providers
validate those outputs and assemble the runtime image.

Recipe tools receive a fixed C locale, package-local library or DLL search
paths and a temporary directory inside compiler scratch. On Windows the
session captures SystemRoot, SystemDrive and WINDIR. The digest includes the
captured settings and fixed locale. Resolved scratch and package paths are
excluded because they only locate files whose identity is already captured
by the invocation and package digest. The recipe tools do not inherit
ambient tool overrides.

## Execution

The launcher (packed matmul: `wrap_packed_matmul` in
`lib/Loom/Runtime/packed_matmul.cpp`) works per call:

- On the first call with rows: check the image against the device (processor
  and compute-unit count, `Runtime/PackedDeviceProfile.h`) and copy read-only
  tables to the device.
- Every call: evaluate the grid function for M, which selects exactly one
  dispatch and its grid; load that dispatch's code object the first time it is
  selected; check buffer extents and HIP's launch limits; launch it on the
  session stream. M = 0 launches nothing.
- A refusal (for example a launch over HIP's work-item limits) is reported once
  per model with its reason.

## Schedules

A schedule answers one question: for this operation instance (target, output
storage, shape) and this row count, which kernel and tile run? Four layers
answer it, each overriding the one before:

| Layer | Where | Decides |
|---|---|---|
| Built-in rules | the operator's recipes, for example `Recipes/matmul/schedules/packed_rdna.loom` and the commands | kernel choice from M, N, K and decoder capabilities, with templates whose defaults keep every target neutral |
| Target rules | `Ops/<Name>/Schedules/<processor>.rules.loom` | measured overrides of those templates for one target (`template.def ... priority(2)`) |
| Table | `Ops/<Name>/Schedules/<processor>.lut.json`, generated | per measured (N, K) group and M range, the layout that won on every training format |
| Forwarding | `Core/ScheduleForwarding` | for a shape the table does not list, the nearest listed group's forwarded ranges |

Everything else falls to the built-in rules. Most real-model shapes are not
listed, so the built-in rules decide most launches; a gap on unseen shapes is
usually a rule problem, not a table problem.

**One folder per operator.** Each operator keeps its schedules in
`lib/Loom/Ops/<Name>/Schedules`: the generated tables and target rules, the
measured sources they are generated from, the generator, the tuning sweep and
a `schedules.cmake` that packages them under the operator's recipe directory
(packed matmul: `recipes/matmul/schedules/targets/`). Only the nearest-shape
lookup in `Core` is shared. `HIP_EP_LOOM_SCHEDULE_DIR` names packed matmul's
table directory (a tuning sweep points it at forced tables); an operator added
later takes its own `HIP_EP_LOOM_<OPERATOR>_SCHEDULE_DIR`.

**Generating a table.** The sweep (`Schedules/sweep`) times the built-in
schedule and every legal layout at the corpus shapes and row counts, for
several training formats that cover the kernel families, under a fixed
measurement protocol (cold weights, a measured warm-up floor, rocprofv3 kernel
times, every launch checked against its CPU prediction). The generator adds
or changes an entry only where the new choice beats the built-in schedule for
every training format by more than the measured noise and is no slower than
the previous table's choice for any of them. It keeps the previous table's
choice below a chosen row count (`--previous-below`) and at the points a
diff-timing found slower (`--keep`). `regenerate.py` rebuilds the shipped
tables byte for byte from the sources. The operator's
[Schedules README](../../lib/Loom/Ops/MatmulPacked/Schedules/README.md) has the
commands and how each shipped table is generated.

## Formats, targets and frontends

- **Formats.** A format is a decoder, a `Formats.def` row and its capability
  declarations. The format is a compile-time argument, so capability queries
  fold away and a compiled kernel contains only its selected path. Decoders
  with the same declarations get the same launches. A measured fast path that
  only some decoders qualify for is a `hip_decoder_qualified_*` capability
  listing the decoders it was measured on.
- **Targets.** A processor belongs to a recipe family (RDNA3 for gfx11, RDNA4
  for gfx12). The backend supports a processor only when the toolchain targets
  it and a recipe family covers it; admission, the compile pass and the
  compiler share that check.
- **Frontends.** The GGML frontend and `hipep_backend` learn which formats the
  backend compiles from the core query and decide with the shared admission
  check (`PackedMatmulAdmission.h`): precisions that allow Q8_1 activations
  (`MulMatProducts.h`) and no hint, bounded
  rows, columns, outputs and weight bytes so every launch fits HIP's grid
  limits. With Loom off the query is empty and nothing changes. ONNX can emit
  the same operation later; the operation and the execution path are
  frontend-neutral.

## Toolchain, package and identity

- **Toolchain.** `third_party/hrx-system` holds the Loom compiler source, and
  only Loom builds initialize it. `lib/Loom/Toolchain/build_toolchain.py` builds
  `loom-link`, `loom-compile` and `hip-loom-prepare` (from
  `lib/Loom/Tools/prepare`, inside the Loom build against its libraries) for
  the listed processors, and writes `toolchain.json` with the revision, the
  targets and the tools' hashes. Configuration fails when the tree's prepare
  sources differ from the recorded hash, so an edited tool needs a rebuilt
  toolchain. `hip-loom-prepare` uses Loom internals (IR, value facts, command
  programs) rather than a public interface; moving what it needs behind
  Loom's `loomc` API makes pin moves cheaper. Until ROCm/hrx-system#3770
  merges, the gitlink pins a fork tag of ROCm/hrx-system main plus that PR.
- **Package.** Configuration copies the tools, every layer's recipes and each
  operator's generated schedule files into one package tree
  (`share/hip-ep/loom`) and compiles their hashes into the backend, which
  verifies the package before it compiles anything.
- **Identity.** The package identity (tools, recipes, schedules and the
  backend's own sources), the board and the accepted formats are part of the
  compiled-model cache key, and each board gets its own cache directory, so a
  change to any of them recompiles instead of reusing a stale model.

### Recipe output cache

The `compile-cache` option of `loom-compile` takes an existing directory.
Core stores named, checksummed tool outputs under `loom-cache/v1` there.
An empty path or `HIP_EP_LOOM_COMPILE_CACHE=0` disables recipe cache reads
and writes. This setting does not disable the compiled-model cache.

The session uses the same invocation digest to share work within a module
and across graphs. During planning, the provider validates the device image
and builds the host grid function privately. If either step fails, the
session recompiles that invocation and replaces the rejected entry. A fully
cached compile starts no worker pool.

After all plans materialize successfully, the pass publishes new tool outputs in
one batch. It skips the batch if the publication locks cannot be acquired
within their shared timeout. Each file is written with mode 0600 on POSIX and
inherits the board directory's ACL on Windows. Readers see completed files
after an atomic rename. The cache keeps up to 512 MiB per board and evicts
entries oldest publication first. Lock-free hits leave the publication order
unchanged.

## Validation and performance

| Gate | What it shows | How |
|---|---|---|
| CPU tests | registry, format blindness, schedule tables up to date, generator and sweep logic, package, preparation, host-launch lowering, forwarding, launch limits | `ctest -R '^Loom\.' -LE gpu`; no GPU needed |
| Census | compiled launches change only where intended | predict each launch (entry, dispatch, grid, workgroup, code hash) from the base and the change for every format, storage, shape and row count of a corpus, on every target |
| Identity | a refactor changes no compiled code | compare image and grid-function bytes against the base for every format, storage and corpus shape |
| Numerics | results meet the arithmetic contract | `Loom.DeviceNumerics*` against float64 and GGML references, golden decodes, production kernels; byte comparison for bitwise claims |
| Diff-timing | a performance change is faster | every changed point of a fixed corpus sample, base and change in alternating process order, rocprofv3 kernel times, replays for regressions |
| Held-out set | the gain holds on shapes the change never saw | real-model shapes outside every corpus, plan and earlier set, chosen before the change is frozen, revealed after the freeze and scored once |

On a gfx1151 or gfx1201, `ctest -R '^(Loom\.|PackedMatmul|HipepBackend)'` in a
build with Loom, the GGML frontend (`HIPDNN_EP_BUILD_GGML=ON`) and TheRock
(`build.py --therock_dist`; without it, the Loom device tests and
`PackedMatmulLaunch` aren't registered) runs the CPU tests and the GPU tests:
numerics, launches, routing and a GGML graph. On Windows that build also
copies TheRock's HIP runtime next to the tests.
`Loom.DeviceNumericsProduction` is allowed up to an hour; `-E Production`
leaves it out.

Comparisons with llama.cpp's Vulkan backend report decode (M = 1) and prefill
(M = 128 to 512) separately, use both Vulkan builds (with and without integer
dot products), state the numerics difference (Vulkan quantizes activations),
and report output-projection shapes separately from layer shapes.
[packed-matmul-benchmarking.md](packed-matmul-benchmarking.md) gives the
shapes, the protocol and the sweep stages that run both sides. Results go in
the PR that changes performance; this note records the method, not the
numbers.

## Scaling the backend

### Why the first series has one operator

The upstream series compiles one operator end to end, on purpose. An earlier
HIP-to-Loom prototype already ran attention, MoE, gated delta and vision
operators through Loom, but three decisions kept that out of the first series:

- **Scope.** Packed matmul was the operator qualified to upstream standards on
  both GPUs; the others stayed in the prototype.
- **Integration point.** The prototype reached hip-ep through a compiler plugin;
  the backend is core integration, because hip-ep's
  [plugin interface](plugin-interface.md) serves downstream clients.
- **Execution model.** The prototype emitted command programs for a separate
  runtime adapter; the backend compiles images that hip-ep's own runtime
  launches, with Loom's host issue functions for dynamic M.

With one operator, a provider registry would have been an abstraction with a
single implementation, so packed matmul got a dedicated pass and launcher. That
does not scale: today a second operator would need its own pass, compiler,
image and launcher. The provider layer below fixes that before the second
operator lands.

### Operator providers

An operator joins the backend by implementing one interface
(`lib/Loom/Core/OperatorProvider.h`); the shared backend owns the compile
pass, the registry and the HIP-to-LLVM hook. The contract follows the
prototype's `OperationProvider`, without its runtime adapter:

```cpp
namespace mlir::hip::loom {
/// What a provider does with an operation it owns, on the current target.
enum class Disposition {
  Selected, ///< The provider compiles it.
  Declined, ///< The provider leaves it to hip-ep's own lowering.
  Rejected, ///< The provider cannot compile it, and nothing else may: an error.
};

class OperatorProvider {
public:
  virtual StringRef getName() const = 0;
  /// The operations it owns, by full name; one provider per name.
  virtual ArrayRef<StringRef> getOperationNames() const = 0;
  /// Recipes and a toolchain target exist for this processor.
  virtual llvm::Error checkTarget(const DeviceTarget &target) const = 0;
  /// Pure: no diagnostics or IR changes.
  virtual Probe probe(Operation *op, const CompileSession &session) const = 0;
  /// Plans without changing IR or emitting diagnostics.
  virtual llvm::Expected<std::unique_ptr<CompilePlan>>
  plan(ArrayRef<Operation *> ops, CompileSession &session) const = 0;
  /// Lowers the compiled operations to their launcher calls.
  virtual void populateLoweringPatterns(const LLVMTypeConverter &converter,
                                        RewritePatternSet &patterns) const = 0;
};
} // namespace mlir::hip::loom
```

- `Ops/Registry.cpp` builds the registry from each operator's registration
  function (`Ops/Providers.h`). It is the one list of operators; nothing
  else shared names one.
- One compile pass, `loom-compile` (`Core/CompilePass.cpp`), groups the
  module's operations by owner. A module without owned operations needs no
  device. Otherwise it resolves the target once, asks each provider's
  `checkTarget`, probes every operation (`Rejected` stops compilation with
  the provider's reason, `Declined` keeps hip-ep's path) and plans the
  selected ones in provider first-use order. The plans expose ordered products
  and diagnostic anchors. Core runs their preparation and independent device
  units in the session's pool, reports the first failure in plan order and
  joins the workers before the providers materialize images and grid functions
  on the pass thread. `loom-compile-packed-matmul` remains as an
  alias of the pass while scripts move.
- `include/hip/Loom/Loom.h` keeps four hooks: the compile pass, the lowering
  of every provider, the package identity and packed matmul's accepted
  encodings, the query its frontends use for admission.

Packed matmul is the first provider
(`Ops/MatmulPacked/Compiler/PackedMatmulProvider.cpp`). Its probe holds the
checks the pass used to make (dense rows, an entry function, the arithmetic,
a decoder for the encoding) and the packed compiler's 32-bit K and N limit
(`checkPackedDimensions`, which the compiler asks too), so a selected
operation compiles unless a tool fails. Its plan keeps one image and grid
function per distinct recipe invocation.

Two limits to lift before an operator other than packed matmul:

- **Target refusal.** `checkTarget` failing stops the module. That is right
  for packed matmul, which hip-ep cannot run another way, but an operator
  with a hip-ep fallback must decline its operations on an unsupported
  target instead.
- **Region ownership.** Providers own single operations; a fusion provider
  needs to claim a group of operations as one unit
  ([Fusion](#fusion)).

The next steps, each behavior-preserving and checked with the identity gate
(every image and grid function byte-identical to the base):

1. **Done:** the interface, the registry and the generic pass, with packed
   matmul as the first provider around its compiler.
2. **A shared recipe compiler.** Core owns the recipe invocation, the tool
   runner, the session's scheduler and the compile cache; each operator
   builds its invocations and assembles its image from the named tool
   outputs. Remaining: carry the live dimensions (issue scalars) and the
   buffer bindings with their roles and extents in the invocation, so
   `hip-loom-prepare` takes named bindings instead of the fixed projection
   roles.
3. **The general image and launcher** below, with packed matmul moved onto
   them (the code objects stay identical; the image format and its cache
   identity change).
4. **The second operator** on the layer.

### A general image and launcher

Today's image (`HPM1`) is specific to packed matmul: its argument roles are
activation, weights, output and tables, and it records N, K and the packed
size. The code objects, the dispatch list, the grid function and the tables
are already operator-neutral. The general image keeps those and replaces the
fixed roles with typed bindings: each binding has a role (input, output,
parameter, workspace, table), an access mode, and an extent the grid function
or a compile-time constant supplies; each dispatch argument names a binding or
a grid-function result. One launcher serves every operator, and a call may run
several dispatches in order when a command needs it. Workspaces are declared
in the image and allocated by hip-ep's memory planning, never by the launcher.

### Fusion

A fusion is a provider that claims a small region instead of one operation:
for example a packed matmul followed by a residual add or an activation. The
recipes already separate the matmul core from its epilogue, so the fused
kernel is the same recipe with an epilogue argument; the region's arithmetic
contract is the composition of its operations' contracts. Fusion needs the
general image (an extra input binding), a matching rule in the frontend or
the HIP pipeline that keeps the region together, and region ownership in the
registry: providers own single operations today, while a fusion provider
claims a group of operations as one unit.

### More operators

The prototype's attention (decode and prefill), MoE (indexed experts), gated
delta and vision attention providers are the candidates. Each needs, in this
order: a HIP IR operation with a stated domain and arithmetic contract,
bufferization with explicit workspaces, a provider, recipes under its own
`Ops/<Name>`, schedules if it has measured choices, numerics against an
independent reference, and the same qualification gates as packed matmul.

### Command programs

Larger subgraphs (a decoder layer, a whole attention block) can later compile
into one Loom command program that runs several kernels with planned
intermediates. That needs region outlining in the HIP pipeline and a launcher
that issues a command's dispatches in order; the general image's multi-dispatch
calls are the first step.

### Windows

The backend builds and runs on Windows as well as Linux, from the same recipes
and schedules. Windows differs in a few places:

- **Toolchain.** `build_toolchain.py` has a Windows path: MSVC, TheRock's
  Windows SDK and CMake 4.2 or newer. The
  [Toolchain README](../../lib/Loom/Toolchain/README.md) gives the command.
- **Compiler.** It finds its package with `GetModuleFileNameW`, passes UTF-8
  paths and runs the tools as `.exe` files, which carry a UTF-8 code-page
  manifest.
- **Compute units.** The physical compute-unit count comes from HIP's
  `hipDeviceGetDevResource` instead of ROCr, checked against
  `multiProcessorCount`, which counts WGPs there by default; the compiler and
  the launcher share the query (`Runtime/PackedComputeUnits.h`). It needs a HIP
  runtime with that function, such as TheRock's 7.18, next to the program:
  Windows loads the display driver's older runtime from System32 before
  `PATH`, and with it models compile without Loom.
- **Line endings.** `.gitattributes` keeps Loom's files LF on every checkout,
  so Windows and Linux checkouts of a commit give the same toolchain and
  package identities. A Windows checkout made before that rule refreshes its
  Loom files once, as the Toolchain README describes.
- **Tests and CI.** The Loom CPU and GPU tests run on Windows and pass on a
  gfx1151; a gfx1201 hasn't run them on Windows yet. CI builds with Loom on
  Windows (`build_loom` in `windows-build.yml`) and runs the CPU tests; the
  GPU tests on the Windows runners are next. The tuning sweep and the Vulkan
  benchmark use rocprofv3 and run on Linux only.

## Roadmap

| Step | Delivers | Gate |
|---|---|---|
| Done | Packed matmul end to end: operation, admission, compile pass, image, launcher, 27 formats, gfx1151 and gfx1201, generated schedules, per-operator schedule folders | CPU tests, numerics on both GPUs, identity, held-out scores |
| Done | Windows: toolchain, compiler, compute-unit query, tests and a CI build | the Loom CPU and GPU tests on a Windows gfx1151 |
| 1 | Operator providers: interface, registry, generic pass; packed matmul as the first provider (in progress) | identity 100%, CPU tests, lit |
| 2 | Shared recipe compiler in `Core`; named bindings in `hip-loom-prepare` | identity 100% |
| 3 | General image and launcher; packed matmul migrated | identity of code objects, numerics on both GPUs |
| 4 | First fusion (packed matmul with a residual or activation epilogue) | numerics, diff-timing, held-out |
| 5 | Next operators from the prototype, one at a time | each operator's numerics and qualification |
| 6 | ONNX `MatMulNBits` route | ONNX model tests |

## Decisions

| Decision | Reason | Record |
|---|---|---|
| Loom is an optional in-tree backend selected at build time; core integration, not a plugin | the plugin interface serves downstream clients | [packed-matmul-loom-backend.md](packed-matmul-loom-backend.md) |
| The first series covers packed matmul only | the operator qualified to upstream standards on both GPUs | this note |
| Ahead-of-time images launched by hip-ep's runtime, with Loom's host issue functions for dynamic M | one image serves every M without a runtime compiler or an extra device launch | ROCm/hrx-system#3770 |
| Loom implements `f16_operands_f32_accumulate_reassoc` with matching storage only | GGML models already accept operand rounding and reordered sums; exact arithmetic stays with hip-ep's other paths | [packed-matmul-loom-backend.md](packed-matmul-loom-backend.md) |
| The Loom compiler is a submodule pinned to a fork tag until #3770 merges | reproducible builds that only Loom builds fetch | #2235 |
| Schedule tables are generated from several training formats and stay format-blind | one table must be legal and fast for every format | #2233, #2296 |
| The tuning sweep's measurement protocol is versioned (protocol 2: a measured warm-up floor) | no source file may mix warm-up protocols | #2297 |
| Each operator owns its schedule folder and package directory | operators must not collide as the backend grows | #2301 |
| Operators join through providers before the second operator lands | a dedicated pass, compiler, image and launcher per operator does not scale | this note |

## Where to read more

- [packed-matmul-loom-backend.md](packed-matmul-loom-backend.md): the packed
  matmul operation, its image and launcher, and its GGML integration.
- [Schedules README](../../lib/Loom/Ops/MatmulPacked/Schedules/README.md):
  packed matmul's tables, generator and sweep.
- [packed-matmul-benchmarking.md](packed-matmul-benchmarking.md): how packed
  matmul is benchmarked against llama.cpp's Vulkan backend.
- [Toolchain README](../../lib/Loom/Toolchain/README.md): building and pinning
  the Loom tools.
- [ggml-backend.md](ggml-backend.md): building llama.cpp against hip-ep and
  running models through it.
- [The Loom skill](../../.cursor/skills/loom-backend/SKILL.md): the working
  checklist for changes, with references for recipes, schedules and validation.
