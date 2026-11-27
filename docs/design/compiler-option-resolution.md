<!--
Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
Licensed under the MIT License.
-->
# Compiler Option Resolution

**Document Type:** Design
**Status:** Implemented for the compile-time options the driver reads
**Related:** [compilation-options.md](compilation-options.md),
[plugin-interface.md](plugin-interface.md),
[../pipeline_pass_menu.md](../pipeline_pass_menu.md),
[../../COMPILER_PASS_GUIDELINES.md](../../COMPILER_PASS_GUIDELINES.md)

---

## 1. Problem

The compiler needs hardware targets, optimisation levels and a growing set of
options, and it had no model for them. Its settings came from
`CompilationOptions` (only `opt_level`, and only for the LLVM optimiser), from
MLIR pipeline options, and from environment variables read in the driver, in
the autotuner and inside a pipeline builder. A new option meant another
`getenv` wherever it was needed. Nothing listed the options, said what they
were for, or said which ones belong together.

Two things follow when settings are allowed to reach any pass directly:

- **A pass checks the chip name or the optimisation level because that is the
  easiest thing to do.** After a few of these nobody can reason about a pass
  on its own, and the same fact is decided in several places.
- **Nobody knows which options go with which.** Users, other teams and tests
  have to learn it from the code.

This design prevents the first **structurally**, and answers the second with
declarations the build checks.

## 2. The rule: each layer receives only what the layer above hands down

```
  front ends           environment variables, CompilationOptions
        |              (later: a command line, EP provider options)
        v
  Resolver             knows: hardware tables, hardware target,
        |                     optimisation level, the user's request
        |  OptionSet   (no hardware target, no optimisation level,
        |               no origin of any value)
        v
  Orchestrator         knows: the OptionSet only
        |  pass parameters
        v
  Passes               know: their parameters and the IR
```

The chip name is needed by code generation (rocMLIR, the LLVM backend), so it
travels separately, as the resolver's `CodegenTarget`. It never enters the
`OptionSet`.

| Layer | Where | Must not know |
|---|---|---|
| Front end | `lib/Compiler/OptionResolution.cpp`, `lib/Dialect/Transforms/PipelineRegistration.cpp` | — |
| Resolver | `lib/Options/resolver`, `lib/Options/legacy` | passes |
| Orchestrator | `lib/Compiler/Orchestrator.cpp` | the hardware target, the optimisation level, the environment |
| Pass | `lib/Dialect`, `lib/Conversion`, `lib/Target` | the environment, options, the hardware target |

Hardware facts reach a pass only as values: the rocMLIR fusion pass receives
`gemm-gemm-accel-types=f16,bf16,i8`, not a chip name to branch on. If a pass
needs a new hardware fact, the answer is always to add a capability, set it in
the hardware table, and pass it down as a parameter. It is never to hand the
pass the hardware target.

The build enforces this ([section 8](#8-what-the-build-enforces)), because a
rule that only asks people to be careful does not survive deadlines.

## 3. The four kinds

| Kind | Example | On/off | Values come from | A request writes |
|---|---|---|---|---|
| option | `rocmlir-fusion`, `hipsr` | yes | optimisation levels, the user | `+x`, `-x` |
| parameter | `rocmlir-autotune.space` | belongs to its option | hardware default, optimisation level, user | `x.p=v` (turns the option on) |
| setting | `llvm-opt-level` | no, always has a value | declared default, hardware, level, user | `s=v` |
| capability | `gemm-accel-types`, `rocmlir-codegen` | no, a fact | the hardware table only | `c=v`, narrowing only |

- **Options** are things the compiler can do or not do: a fusion, a pass, a
  pipeline variant.
- **Parameters** are the details of one option: a threshold, a mode, a size.
  A parameter only matters while its option is on, so setting one turns its
  option on. An option never has to be explained in another one's description.
- **Settings** are values the compiler needs whatever else is on.
- **Capabilities** state what a hardware target can do, never which chip it
  is. A user may narrow one (to test a fallback) but never claim more than the
  hardware has.

Two relations connect options:

- `implies`: `rocmlir-autotune` implies `rocmlir-fusion`. Turning the first on
  turns the second on.
- `requires`: `rocmlir-fusion` requires the capability `rocmlir-codegen`. If
  the hardware target lacks it, that is an error naming the option that asked
  for it. It is never dropped silently.

## 4. The tables

Everything is declared in YAML under `lib/Options/data`, checked at build time
by `option-gen` (`tools/option-gen`), and turned into C++.

- `options/<name>.yaml`: one file per option, setting or capability, so each
  has a place for its description, owner and history.
- `hardware.yaml`: hardware targets and what each optimisation level turns on.

```yaml
# options/rocmlir-autotune.yaml
name: rocmlir-autotune
kind: option
implies: [rocmlir-fusion]
params:
  - name: space
    type: str
    default_value: quick
    allowed_values: [quick, full, exhaustive]
    description: Size of the perfConfig search space.
description: Autotune rocMLIR kernels at compile time.
```

| Field | For | Meaning |
|---|---|---|
| `name`, `kind`, `description` | all | `kind` is `option`, `setting` or `capability` |
| `owner`, `available_from` | all | optional: whom to ask, and since when it exists |
| `implies`, `requires`, `params` | option | `params` take `name`, `type`, `default_value`, `description` and at most one of `allowed_values`, `range`, `power_of_two` |
| `type`, `default_value`, `allowed_values` / `range` / `power_of_two` | setting | |
| `type`, `narrowing`, `consumer` | capability | how it may be narrowed (`subset`, `to-false`, `lower`, `fixed`), and what reads it |

Types are `bool`, `int`, `str` and `list[str]`.

`hardware.yaml` writes every entry like a request (`+option`,
`option.param=value`, `setting=value`, `capability=value`), so an optimisation
level is a saved request:

```yaml
families:
  rdna3:
    chips: [gfx1100, gfx1101, gfx1102, gfx1103, gfx1150, gfx1151, gfx1152, gfx1153]
    is: gemm-accel-types=f16,bf16,i8  rocmlir-codegen=true
    level 0: llvm-opt-level=0
    level 1: llvm-opt-level=1
    ...
chips:                  # only where a chip differs from its family; none does today
  <chip>:
    is: <entries that replace the family's>
generic targets:
  gfx11-generic:
    family: rdna3
    is: rocmlir-codegen=false
default:                # a machine whose chip is unknown, or not needed
  is: gemm-accel-types= rocmlir-codegen=false
  level 0: llvm-opt-level=0
  ...
```

- **`is`** is what the hardware target is: its capabilities, and defaults for
  parameters and settings. It never turns an option on.
- **`level k`** is what optimisation level `k` adds. Levels are cumulative. No
  level turns an option on today, because every option is opt-in.
- **A family** is written once. **A chip** states only where it differs.
- **A generic target** gets the capabilities all its member chips share, and
  may only narrow them further. rocMLIR cannot compile for generic targets, so
  they state `rocmlir-codegen=false`.
- **`default`** has no ISA. It is what a compile gets when it needs no
  hardware, and what an unknown chip falls back to.

## 5. Resolution

`resolve(request, detector)` returns an `OptionSet` and a `CodegenTarget`.

**Values** are taken in this order: the user, the optimisation level, the
hardware target's `is`, the declared default.

**The request is a set.** Order does not matter, and lists are sets.
- Contradictions are errors: `+x` with `-x`, `x.p=v` with `-x`, two different
  values for one key.
- `-x` removes exactly `x`. If an option that stays on implies `x`, that is an
  error naming that option. Removing an option that is not on gives a note.
- Unknown names, wrong types and values outside their domain are errors, and
  they are reported together.

**Capabilities** can only be narrowed, never widened.

**The hardware target is looked up on demand.** Without a name the resolver
starts on `default` and asks the injected detector for the chip only if an
enabled option requires a capability. A compile that needs no hardware, the
default and hipsr pipelines, therefore never queries a device. A chip the
tables do not list stays on `default` with a note, and `+rocmlir-fusion` then
fails with "requires capability `rocmlir-codegen`" instead of stopping deep
inside rocMLIR on an unknown chip.

## 6. How the driver uses it today

The only request source is the environment, translated by
`requestFromLegacyEnvironment` (`lib/Options/legacy`), a pure function whose
environment is injected. It reproduces the current semantics, quirks included:

| Today | Becomes |
|---|---|
| `HIPDNN_EP_HIPSR`, any non-empty value, even `0` | `+hipsr`; wins over `HIPDNN_EP_ROCMLIR` |
| `HIPDNN_EP_ROCMLIR` (`hip_env_is_on`), rocMLIR builds only | `+rocmlir-fusion` |
| `HIPDNN_EP_ROCMLIR_NO_STANDALONE_ELEMENTWISE` | `rocmlir-fusion.standalone-elementwise=false` |
| autotune: on in the rocMLIR variant unless `HIP_ROCMLIR_SKIP_BENCHMARKING` is present and not `0` | `+rocmlir-autotune` |
| `HIPDNN_EP_ROCMLIR_AUTOTUNE=<space>` | `rocmlir-autotune.space`, and `shipped-lut=false` |
| `HIPDNN_EP_ROCMLIR_AUTOTUNE_BENCH` | `rocmlir-autotune.benchmark` |
| `HIP_ROCMLIR_COMPILE_JOBS` | `rocmlir-autotune.compile-jobs` |
| `HIPDNN_EP_BUFFERIZE_COPY_BEFORE_WRITE`, any non-empty value, even `0` | `+bufferize-copy-before-write` |
| `CompilationOptions.opt_level` | the optimisation level, which sets `llvm-opt-level` |

Bad values produce the same warnings as before. Under `HIPDNN_EP_PIPELINE` the
rocMLIR variant is never requested, because that override replaces the
built-in pipeline.

These stay outside the model: `HIPDNN_EP_PIPELINE`, the IR dump and verbosity
variables, `HIPDNN_EP_STRICT`, the debug and timing channel, `THEROCK_DIST`
and `HIP_CUSTOM_KERNELS_*`. `ROCK_ARCH` and the device query are inputs to
chip detection.

`CompilerDriver` resolves once per compile, before any dialect loads, because
the hipsr variant decides which ONNX dialect parses the input. The
orchestrator (`hip/Compiler/Orchestrator.h`) turns the `OptionSet` into
decisions: which variant runs, and the plan for the rocMLIR variant. The
driver hands those to the existing pipeline builders as pipeline options.

The registry (`PipelineRegistration.cpp`), which builds pipelines by name for
`hip-mlir-opt` and for a textual `HIPDNN_EP_PIPELINE`, has no driver in front
of it. It is a front end of its own and keeps honouring
`HIPDNN_EP_BUFFERIZE_COPY_BEFORE_WRITE`, so those entry points work as before.

## 7. How to add an option

Say what the option is for in one sentence, then:

1. **Pick the kind.** An on/off behaviour is an option. A threshold or mode of
   that behaviour is a parameter of it. A value that always exists is a
   setting. A fact about the hardware is a capability. Do not name a chip or a
   chip family in a name or a value: the build rejects it.
2. **Declare it.** Add `lib/Options/data/options/<name>.yaml` with a
   description a user can act on. Say what the default is only in
   `default_value`, never in the description, so the two cannot drift apart.
   `owner` and `available_from` are optional; set them so a reader knows whom
   to ask and since when the option exists.
3. **Build.** `option-gen` checks the declaration and generates the typed key,
   for example `keys::MyOption` and `keys::MyOptionLimit` for the parameter
   `limit`, in `hip/Options/Keys.h`. A mistake fails the build at its line in
   the YAML file.
4. **If it depends on the hardware,** state it in `hardware.yaml`: a
   capability in `is` for every hardware target (the build requires it), a
   parameter default in `is`, or `+name` in the `level k` entries that should
   turn it on.
5. **Use it where decisions are taken.** Read the key in the orchestrator
   (`lib/Compiler/Orchestrator.cpp`), add the value to a plan or to the
   pipeline option struct, and pass it to the pass as a pass option. The pass
   reads that option and nothing else: it never reads the environment, the
   hardware target or the optimisation level.
6. **Test.** Add the case to `test/unit/orchestrator_test.cpp`, a lit test for
   the pass with its option, and, if the table gained a rule, a case in
   `test/unit/options/test_table_rules.py`.
7. **Only if an environment variable must keep working,** add its rule to
   `lib/Options/legacy/LegacyEnvironment.cpp` with a test, and name the code
   whose semantics it reproduces. A new option does not need an environment
   variable.

### What the build checks for you

- every default parses as its type and lies in its domain;
- `implies` names options and has no cycle; `requires` names bool
  capabilities;
- every capability names what reads it, and states a narrowing rule that fits
  its type;
- every hardware target states every capability, with the same number of
  optimisation levels;
- no optimisation level turns on an option, directly or through `implies`,
  whose required capability the hardware target lacks;
- no declared name or value looks like a chip or a chip family
  (`gfx11`, `navi31`, `mi300`, `rdna`, `cdna`), so a chip cannot reach a pass
  through the option set. This is a heuristic: a value that maps one-to-one
  onto a family still passes, so changes to `lib/Options/data` need review;
- the generated keys are valid, unique C++ identifiers.

## 8. What the build enforces

Each is a test in `test/unit/options`.

- **The orchestrator cannot reach the resolver or the tables.** Probes placed
  where the orchestrator sits, linking only `HipCompilerOrchestrator`, try to
  include the resolver API and the table model, and must fail to compile with
  "not found".
- **Only the resolver can make an `OptionSet`.** A probe that constructs one
  must fail to compile with "private member".
- **Nothing that builds or runs passes reads the environment.** A test scans
  the passes, conversions, targets, the hipDNN graph code and the
  orchestrator, and fails on any behaviour-changing environment read. The
  registry's `HIPDNN_EP_BUFFERIZE_COPY_BEFORE_WRITE` shim is the one allowed
  exception.

## 9. Not covered

- **Declared conflicts.** `conflicts` is reserved and rejected. Today the
  legacy translation resolves hipsr over rocMLIR silently, as the driver
  always did; a declared conflict would make `+hipsr +rocmlir-fusion` an
  error.
- **Other request sources.** A command line or EP provider options would be
  further front ends producing the same request. When several sources
  disagree, whether that is an error or one ranks higher is not decided.
- **Runtime knobs and the debug channel.** This covers compile-time options
  only.
- **Optimisation levels with content.** The level rows set only
  `llvm-opt-level`, because every option is opt-in today.
