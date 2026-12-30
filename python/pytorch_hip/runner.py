#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""hip-torch-runner: run a ``torch.export`` program in hip-ep.

The command line follows the torch-hip-plugin runner of the same name for the
model sources and checks it shares: a ``.pt2`` program or a Python file,
``--verify`` against PyTorch eager, and ``--warmup``/``--iterations`` timing.
"""

import argparse
import importlib.util
import sys
import time
from pathlib import Path

import torch
from torch.utils._pytree import tree_flatten, tree_map

from . import HipepError, HipepUnsupportedError
from ._export import compile_exported

EXIT_OK = 0
EXIT_ERROR = 1
EXIT_VERIFY_FAIL = 2
EXIT_RUN_ERROR = 4


class ModelSourceError(Exception):
    """A model source cannot be loaded or exported."""


def _load_python(path):
    spec = importlib.util.spec_from_file_location("hip_torch_runner_model", path)
    module = importlib.util.module_from_spec(spec)
    # Registered before execution: a dataclass with postponed annotations looks
    # its own module up in sys.modules while the class body runs.
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        del sys.modules[spec.name]
        raise
    model = getattr(module, "model", None)
    if not isinstance(model, torch.nn.Module) or not hasattr(module, "example_inputs"):
        raise ModelSourceError(
            f"{path} must define `model` (torch.nn.Module) and `example_inputs`"
        )
    args = tuple(module.example_inputs)
    kwargs = dict(getattr(module, "example_kwargs", {}))
    with torch.no_grad():
        program = torch.export.export(
            model.eval(),
            args,
            kwargs,
            dynamic_shapes=getattr(module, "dynamic_shapes", None),
            strict=False,
        )
    return program, args, kwargs


def load_model(path):
    """Return ``(program, args, kwargs)`` for a ``.pt2`` or Python model file."""
    path = Path(path)
    if not path.is_file():
        raise ModelSourceError(f"Model not found: {path}")
    if path.suffix == ".py":
        return _load_python(path)
    if path.suffix != ".pt2":
        raise ModelSourceError(f"Expected a .pt2 or .py model, got {path}")
    program = torch.export.load(str(path))
    example = program.example_inputs
    if example is None:
        raise ModelSourceError(f"{path} was saved without example inputs")
    args, kwargs = example
    return program, tuple(args), dict(kwargs)


def compare(actual, expected, *, cosine, rel_l2):
    """Return ``(passed, detail)`` for one output against its reference."""
    if actual.shape != expected.shape or actual.dtype != expected.dtype:
        return False, (
            f"got {actual.dtype}{list(actual.shape)}, "
            f"expected {expected.dtype}{list(expected.shape)}"
        )
    actual, expected = actual.cpu(), expected.cpu()
    if not expected.is_floating_point():
        match = (actual == expected).double().mean().item() if actual.numel() else 1.0
        return match == 1.0, f"match {match:.6f}"
    actual, expected = actual.double(), expected.double()
    finite = torch.isfinite(expected)
    # torch.equal treats NaN as unequal to itself, so NaNs are matched by
    # position and only the infinities are matched by value.
    infinite = torch.isinf(expected)
    if (
        not torch.equal(torch.isnan(actual), torch.isnan(expected))
        or not torch.equal(torch.isfinite(actual), finite)
        or not torch.equal(actual[infinite], expected[infinite])
    ):
        return False, "non-finite values differ"
    actual, expected = actual[finite], expected[finite]
    error = torch.linalg.vector_norm(actual - expected).item()
    norm = torch.linalg.vector_norm(expected).item()
    scale = norm * torch.linalg.vector_norm(actual).item()
    similarity = (
        (actual * expected).sum().item() / scale if scale else float(error == 0)
    )
    relative = error / norm if norm else error
    max_abs = (actual - expected).abs().max().item() if actual.numel() else 0.0
    passed = similarity >= cosine and relative <= rel_l2
    return (
        passed,
        f"cosine {similarity:.6f} rel_l2 {relative:.3e} max_abs {max_abs:.3e}",
    )


def _summary(tensor):
    values = tensor.detach().flatten()[:8].cpu().tolist()
    return f"{tensor.dtype}{list(tensor.shape)}: {values}"


def _timing(samples_ms):
    ordered = sorted(samples_ms)

    def percentile(p):
        return ordered[min(int(len(ordered) * p), len(ordered) - 1)]

    mean = sum(ordered) / len(ordered)
    return (
        f"Average {mean:.3f} ms, Min {ordered[0]:.3f} ms, P50 {percentile(0.5):.3f} ms, "
        f"P90 {percentile(0.9):.3f} ms, Max {ordered[-1]:.3f} ms, "
        f"Throughput {1000.0 / mean:.2f}/s"
    )


def _parser():
    parser = argparse.ArgumentParser(
        prog="hip-torch-runner",
        description="Compile a torch.export program with hip-ep and run it on "
        "the GPU with its example inputs.",
    )
    parser.add_argument(
        "-m",
        "--model",
        required=True,
        help="torch.export.save() program (.pt2), or a Python file that defines "
        "`model`, `example_inputs` and optionally `example_kwargs` and "
        "`dynamic_shapes`",
    )
    parser.add_argument(
        "--device", default="cuda", help="ROCm device (default: current device)"
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--verify", action="store_true", help="compare with PyTorch eager"
    )
    mode.add_argument(
        "--no-run", action="store_true", help="compile only, do not run the model"
    )
    parser.add_argument(
        "--cosine",
        type=float,
        default=0.999,
        help="minimum cosine similarity of a float output (default: 0.999)",
    )
    parser.add_argument(
        "--rel-l2",
        type=float,
        default=0.1,
        help="maximum relative L2 error of a float output (default: 0.1)",
    )
    parser.add_argument("--warmup", type=int, default=0, help="untimed runs")
    parser.add_argument("--iterations", type=int, default=0, help="timed runs")
    return parser


def run(argv=None):
    """Run the command line and return its exit code."""
    args = _parser().parse_args(argv)
    if args.warmup < 0 or args.iterations < 0:
        print("ERROR: --warmup and --iterations must not be negative", file=sys.stderr)
        return EXIT_ERROR
    try:
        program, example_args, example_kwargs = load_model(args.model)
        compiled = compile_exported(program, device=args.device)
        device = compiled.device
        inputs = tree_map(
            lambda value: value.to(device)
            if isinstance(value, torch.Tensor)
            else value,
            (example_args, example_kwargs),
        )
        start = time.perf_counter()
        compiled.prepare(*inputs[0], **inputs[1])
        print(f"Compile time: {time.perf_counter() - start:.3f} s")
    except (ModelSourceError, HipepError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return EXIT_ERROR
    if args.no_run:
        return EXIT_OK

    try:
        with torch.inference_mode():
            for _ in range(args.warmup):
                compiled(*inputs[0], **inputs[1])
            samples = []
            for _ in range(max(args.iterations, 1)):
                start = time.perf_counter()
                outputs = compiled(*inputs[0], **inputs[1])
                samples.append((time.perf_counter() - start) * 1000.0)
    except HipepUnsupportedError as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return EXIT_ERROR
    except HipepError as error:
        print(f"RUN ERROR: {error}", file=sys.stderr)
        return EXIT_RUN_ERROR

    results, _ = tree_flatten(outputs)
    for index, result in enumerate(results):
        print(f"output {index} {_summary(result)}")
    if args.iterations:
        print(f"{args.iterations} runs: {_timing(samples)}")
    if not args.verify:
        return EXIT_OK

    # The exported program is the reference, on the device it was traced on.
    with torch.no_grad():
        reference = program.module()(*example_args, **example_kwargs)
    expected, expected_tree = tree_flatten(reference)
    if expected_tree != tree_flatten(outputs)[1]:
        print("VERIFY FAIL: the output structure differs from PyTorch")
        return EXIT_VERIFY_FAIL
    passed = True
    for index, (actual, wanted) in enumerate(zip(results, expected)):
        ok, detail = compare(actual, wanted, cosine=args.cosine, rel_l2=args.rel_l2)
        passed &= ok
        print(f"verify output {index}: {'PASS' if ok else 'FAIL'} ({detail})")
    print("PASS" if passed else "VERIFY FAIL")
    return EXIT_OK if passed else EXIT_VERIFY_FAIL


def main():
    sys.exit(run())


if __name__ == "__main__":
    main()
