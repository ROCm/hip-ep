#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""Native OGA full-support, independent-Generator, append/reset/EOS controls."""

import argparse
import gc
from pathlib import Path
import time

from protocol import INSTALL, REFERENCE, save, sha
from engine import Engine


def main():
    import numpy as np

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--variant", choices=["Reference", "Original", "Eight"], required=True
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    reference = args.variant == "Reference"
    engine = Engine(
        "Original" if reference else args.variant,
        args.output,
        8192,
        REFERENCE / "install/turboquant" if reference else INSTALL,
    )
    if not reference:
        engine.audit(True, reset=True)
    rng = np.random.default_rng(20261130)
    tokens = rng.integers(100, 20000, 4096, dtype=np.int32)
    tensors, rows = {}, []
    result = dict(
        state="running",
        variant=args.variant,
        rows=rows,
        driver_sha256=sha(__file__),
        engine_sha256=sha(args.output / "engine.json"),
    )
    receipt = args.output / "qualification.json"
    save(receipt, result)

    def fresh(parts, generated=False):
        gen = engine.generator(suppress_eos=generated)
        for part in parts:
            gen.append_tokens(part)
            engine.sync()
        return gen

    for length in [1, 16, 257, 2049, 2052]:
        gen = fresh([tokens[:length]])
        logits = engine.logits(gen)
        tensors[f"full_{length}"] = logits
        rows.append(dict(control="full_support", prompt_tokens=length, finite=True))
        del gen
        gc.collect()
    if not reference:
        counts = engine.audit(True)
        assert counts["pruned_query_rows"] == 0, counts
        result["full_support_dispatch"] = counts
    for prefix in [1, 2, 3, 4, 2048, 2049, 2050, 2051]:
        parts = [tokens[:prefix], tokens[prefix : prefix + 7]]
        gen = fresh(parts)
        chunk = engine.logits(gen)
        tensors[f"append_{prefix}"] = chunk
        assert np.array_equal(np.asarray(gen.get_sequence(0)), tokens[: prefix + 7])
        del gen
        gen = fresh([tokens[: prefix + 7]])
        whole = engine.logits(gen)
        drift = float(
            np.sqrt(np.mean((chunk - whole) ** 2))
            / max(np.sqrt(np.mean(whole**2)), 1e-12)
        )
        rows.append(
            dict(
                control="multi_token_append",
                prefix_tokens=prefix,
                append_tokens=7,
                finite=True,
                full_vs_chunked_relative_rms=drift,
                full_vs_chunked_is_shipping_shape_control=True,
            )
        )
        del gen
        gc.collect()
        save(receipt, result)

    # Same shapes and data, with unrelated Generator calls interleaved. All
    # semantic state must belong to native Generator caches, never per-node
    # scratch. Both histories are beyond the first pruning boundary.
    parts_a = [tokens[:3001], tokens[3001:3008]]
    parts_b = [tokens[100:3103], tokens[3103:3110]]
    isolated = []
    for parts in [parts_a, parts_b]:
        gen = fresh(parts)
        isolated.append(engine.logits(gen))
        del gen
        gc.collect()
    a = fresh(parts_a[:1])
    b = fresh(parts_b[:1])
    a.append_tokens(parts_a[1])
    b.append_tokens(parts_b[1])
    for name, gen, expected in zip(["a", "b"], [a, b], isolated):
        actual = engine.logits(gen)
        assert np.array_equal(actual, expected), (
            f"Interleaved {name} changed native cached results"
        )
    rows.append(
        dict(
            control="two_interleaved_native_generators",
            bit_exact=True,
            pruning_context=True,
        )
    )
    del a, b
    gc.collect()

    # Native pending generated-token flush followed by a multi-token append.
    gen = fresh([tokens[:2049]], generated=True)
    gen.generate_next_token()
    generated = int(np.asarray(gen.get_next_tokens()).reshape(-1)[0])
    gen.append_tokens(tokens[2049:2056])
    expected = np.concatenate(
        [tokens[:2049], np.array([generated], np.int32), tokens[2049:2056]]
    )
    assert np.array_equal(np.asarray(gen.get_sequence(0)), expected)
    engine.logits(gen)
    rows.append(
        dict(
            control="pending_token_flush_and_append",
            prompt_tokens=2049,
            append_tokens=7,
            sequence_exact=True,
            finite=True,
        )
    )
    # Rewind zero must also reset the native recurrent and auxiliary state.
    gen.rewind_to(0)
    gen.append_tokens(tokens[:31])
    replay = engine.logits(gen)
    del gen
    gen = fresh([tokens[:31]])
    assert np.array_equal(replay, engine.logits(gen))
    rows.append(dict(control="native_rewind_zero_and_fresh_generator", bit_exact=True))
    del gen
    gc.collect()

    # Exercise native EOS interpretation, independently of semantic quality.
    gen = fresh([tokens[:16]])
    forced = np.full((1, 248320), -1000, dtype=np.float32)
    forced[0, min(engine.eos)] = 1000
    gen.set_logits(forced)
    gen.generate_next_token()
    assert int(np.asarray(gen.get_next_tokens()).reshape(-1)[0]) in engine.eos
    assert gen.is_done()
    rows.append(
        dict(control="native_eos_sampling", passed=True, external_logit_control=True)
    )
    del gen
    gc.collect()
    engine.sync()
    if not reference:
        result["dispatch_counts"] = engine.audit(False)
        assert (result["dispatch_counts"]["pruned_query_rows"] > 0) == (
            args.variant == "Eight"
        )
        if args.variant == "Eight":
            assert result["dispatch_counts"]["multi_token_append_calls"] > 0
    np.savez(args.output / "control-logits.npz", **tensors)
    result.update(
        state="passed_pending_cross_arm_comparison",
        finished_unix=time.time(),
        logits_sha256=sha(args.output / "control-logits.npz"),
        memory=engine.memory.read(),
    )
    save(receipt, result)
    print(f"Native {args.variant} lifecycle controls completed", flush=True)


if __name__ == "__main__":
    main()
