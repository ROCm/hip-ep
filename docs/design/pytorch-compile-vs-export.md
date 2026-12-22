<!--
Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
Licensed under the MIT License.
-->
# `torch.compile` vs `torch.export` behavior in hip-ep

Behavioral differences between the two Python entry points of the PyTorch
frontend, as implemented at commit `4a8e672003dd0d67cb4ad2047dcecc673bf2711f`.
Line numbers refer to that commit. See [pytorch-frontend.md](pytorch-frontend.md)
for the shared architecture and [../pytorch_compile_backend.md](../pytorch_compile_backend.md)
for usage. Rows about the cache key, autocast, state updates and the missing
library describe the code after the review follow-ups of #2212 and carry no
line references.

- **`torch.compile`**: `backend="hipep"` calls `compile_region`
  (`python/pytorch_hip/_backend.py:383`) once per Dynamo-captured region.
- **`torch.export`**: `pytorch_hip.compile_exported` (`_export.py:229`) returns a
  `CompiledProgram` (`_export.py:76`) around an `ExportedProgram`.

## What they share

Both call `import_mlir` (`_backend.py:201`) and `run_executable`
(`_backend.py:268`), so these behave the same:

- The graph is re-exported (`strict=False`), decomposed, and imported with
  `output_type="torch"`; the `keep_whole` ops (`scaled_dot_product_attention`,
  `native_layer_norm`, `native_group_norm`) stay undecomposed.
- Mutation outputs, non-tensor outputs, and outputs that alias an input or one
  another are refused (`_backend.py:246-252`), and so is `as_strided` over an
  input, because the graph runs on a contiguous copy of its inputs.
- The `keep_whole` list comes from the native library's capabilities document,
  and a dtype torch-mlir cannot import is reported as unsupported.
- A missing native library raises `HipepError`; it is an installation fault, so
  `torch.compile` does not fall back to PyTorch for it.
- Inputs are made contiguous; outputs are allocated by PyTorch on the current
  stream; stream capture is refused (`_backend.py:268-296`).
- A `UserError`/`ConstraintViolationError` from the static (non-symbolic) export
  is re-raised unwrapped (`_backend.py:237-239`).

## Differences

| Aspect | `torch.compile` | `torch.export` |
| --- | --- | --- |
| Input to the compiler | Dynamo `GraphModule` plus `example_inputs` (`_backend.py:383`) | `ExportedProgram`, wrapped as `program.module()` in `_TensorInputs` (`_export.py:148`) |
| Unsupported graph | Falls back to `graph_module.forward` (PyTorch) (`_backend.py:427-432`) | Always raises `HipepUnsupportedError`; there is no fallback (`_export.py:236-237`) |
| Strict mode | `options={"require_full_compilation": True}` turns the fallback into `HipepUnsupportedError` (`_backend.py:428-431`) | Not applicable; always strict |
| Options | `mode` must be `None`/`"default"`; the only option is `require_full_compilation` (must be `bool`); anything else is `ValueError` (`_backend.py:385-393`) | Only a `device=` keyword; no options or modes (`_export.py:229`) |
| Argument validation | Checked when Dynamo compiles | `TypeError` if not an `ExportedProgram` (`_export.py:240-241`) |
| When it compiles | Eagerly, inside Dynamo's compile of the region; one `Executable` per region (`_backend.py:424-426`) | Lazily on the first call for each key, or via `prepare(...)`; one `Executable` per key, kept in `_compiled` (`_export.py:163,198-226`) |
| Cache key | None of its own; Dynamo guards pick the compile. The signature is device, dtype, shape and autocast state (`_backend.py:407,412`) | `(tree spec, tensor slots, non-tensor values, input signature)`. A non-tensor value is keyed by type and exact value (`1`, `1.0` and `True` differ; a float by its hex form). Compilations are kept unless `max_cache_size` bounds them (LRU), and calls with a new signature share one compilation across threads |
| New input signature | Dynamo recompiles; a call that bypasses the guards raises `HipepUnsupportedError("Runtime inputs do not match the compiled graph")` (`_backend.py:434-445`) | Compiles another executable for the new key |
| Grad mode | Required off at compile (`:396`) and re-checked on every call; raises if it changed (`:438`) | Compiles under `torch.no_grad()` (`_export.py:154`); not checked on calls. Outputs carry no autograd history |
| Autocast | State recorded at compile and compared on every call; mismatch raises (`_backend.py:412,439`). Ambient autocast is active during import (`:414`) | Refused: a call under autocast raises, because the exported graph already fixes its dtypes |
| Program state | Dynamo owns the module and its guards | Weights are frozen into each compilation; an in-place update after `compile_exported` (seen through the version counters) makes later calls raise |
| Device | Taken from the input tensors; all must be on one `cuda` device, otherwise fallback (`_backend.py:408-410`). Defers to `torch.version.hip` check inside the fallback path (`:396`) | `device=` argument, default the current ROCm device. ROCm/GPU availability is checked up front and raises (`_export.py:242-248`). Every tensor argument must be on that device or the call raises (`_export.py:207-208`) |
| Where tracing runs | On the input device (`torch.cuda.device(device)`, `_backend.py:415`) | On the device that holds the program's state (`_trace_device`, `_export.py:48,151-153`); the program may live on any device. Mixed-device state raises |
| CPU-traced programs | CPU tensors are not supported; fallback | `torch.constant.device "cpu"` in the imported graph is rewritten to the target ROCm device (`_export.py:61-73,156-157`) |
| Non-tensor arguments | Any non-tensor, non-`SymInt` input raises "requires tensor inputs" (fallback) (`_backend.py:335-336`) | Python scalars and other leaves are fixed into the graph, must be hashable (else `HipepUnsupportedError`), and are part of the key (`_export.py:209-222`) |
| Calling convention | Positional tensors as Dynamo passes them | The program's own `*args, **kwargs` and output structure (`_export.py:167,199`); needs at least one tensor (`:204-205`) |
| Dynamic shape source | Dynamo's `shape_env.var_to_range` (`_backend.py:354-360`) | `program.range_constraints` and placeholder `meta["val"]` (`_export.py:94-141`); only if the call follows the program's input tree |
| Shape symbols as inputs | Dynamo passes each symbol as an extra integer input; `_GraphInputs` reads each from the carrying tensor dimension, and every symbol must be a size of some input (`_backend.py:299-322,364-380`) | Not applicable; there are no extra integer inputs |
| Symbolic export context | Runs under `torch._guards.tracing(None)`, because exporting inside Dynamo's own tracing context fails (`_backend.py:417-423`) | Normal context |
| Dynamic planning fails (derived size such as `2*batch`, call outside range, symbols not covering the call) | `HipepUnsupportedError`: fallback, or raise in strict mode (`_backend.py:361-362`) | Compiles at the concrete shapes instead (`_export.py:171-196,224`) |
| Dynamic compile fails | Fallback or raise | Result cached as `_NO_DYNAMIC` so it is not retried; concrete compile used (`_export.py:186-191`) |
| Out-of-range size at run time | Static axes are compared by `input_signature` and raise on mismatch; a dynamic axis outside the compiled range is rejected by `executable.output_shapes` inside `run_executable` | `output_shapes` is probed first; `ShapeMismatchError` sends the call to a concrete compile (`_export.py:192-196`) |
| Tooling | `torch.compile` only | `hip-torch-runner` (`.pt2` or Python model file, `--verify`, timing) uses only this path; it runs calls under `torch.inference_mode()` (`runner.py:186`) |

## Consequences

- A model that silently runs in PyTorch under `torch.compile` fails loudly under
  `compile_exported`. Use `require_full_compilation` to get the same behavior
  from `torch.compile`.
- A changed shape is handled by recompiling in both, but only `compile_exported`
  keeps the earlier executables and serves them again; `torch.compile` relies on
  Dynamo's guards and cache.
- A dynamic graph that the frontend cannot compile with symbols still works under
  `compile_exported` (per concrete shape), but falls back or fails under
  `torch.compile`.
- Only `torch.compile` is sensitive to grad mode changes between calls.
  Autocast is tracked by `torch.compile` and refused by `compile_exported`.
