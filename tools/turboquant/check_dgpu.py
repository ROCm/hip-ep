#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""Check TQ4 allocation and cache reuse with the Linux GenAI test graph."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import onnxruntime_genai as og
from reference import encode, reconstruct, unpack_rows

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "kv_pareto"))
from check_genai import (
    MAX_LENGTH,
    VOCAB,
    D,
    G,
    attention_row,
    build,
    config,
)


def exercise(path, heads, codec, constants, invalid):
    rng = np.random.default_rng(227)
    tables = {
        kind: rng.normal(size=(VOCAB, count * D)).astype(np.float16)
        for kind, count in (("q", heads), ("k", G), ("v", G))
    }
    path.mkdir(parents=True)
    build(path, heads, tables, 66)
    config(
        path,
        heads,
        {
            "kvCacheQuantizationBits": "4",
            "kv_cache_codec": "tq4_mse_qr_v1",
            "kv_cache_codec_file": str(codec.resolve()),
        },
        "custom-config",
    )
    model = og.Model(str(path))
    params = og.GeneratorParams(model)
    params.set_search_options(
        max_length=MAX_LENGTH, min_length=MAX_LENGTH, do_sample=False
    )
    gen = og.Generator(model, params)
    try:
        gen.append_tokens(np.arange(3, 8, dtype=np.int32))
        gen.get_logits()
    except RuntimeError as exc:
        if not invalid:
            raise
        print("Truncated codec rejected", str(exc), flush=True)
        return {"truncated_codec_rejected": True}
    if invalid:
        raise AssertionError("truncated codec accepted")

    def rows(kind, length):
        cache = gen.get_output("present.0." + kind)
        assert cache.shape == (1, G, MAX_LENGTH, 66), cache.shape
        return cache.view(np.uint8).reshape(G, MAX_LENGTH, 132)[:, :length].copy()

    rotation = constants["rotation"]
    errors = []
    previous = {}

    def verify(dense_tail):
        # get_logits materializes any pending decode. Only the newly appended
        # prompt rows are dense when computing attention over packed history.
        logits = np.asarray(gen.get_logits()).reshape(-1, VOCAB)[-1].copy()
        seq = gen.get_sequence(0).copy()
        values = []
        for kind in ("key", "value"):
            actual = rows(kind, len(seq))
            if kind in previous:
                old = previous[kind]
                np.testing.assert_array_equal(actual[:, : old.shape[1]], old)
            previous[kind] = actual
            cb = constants["cb_" + kind[0]]
            dense = tables[kind[0]][seq].reshape(-1, G, D).transpose(1, 0, 2)
            expected = encode(dense, rotation, cb)
            np.testing.assert_array_equal(actual[..., 4:], expected[..., 4:])
            np.testing.assert_allclose(
                unpack_rows(actual)[1], unpack_rows(expected)[1], rtol=3e-7, atol=2e-6
            )
            decoded = reconstruct(actual, rotation, cb)
            if dense_tail:
                decoded[:, -dense_tail:] = dense[:, -dense_tail:]
            values.append(decoded)
        want = attention_row(tables["q"][seq[-1]].reshape(heads, D), *values, heads)
        np.testing.assert_allclose(logits, want, atol=5e-3, rtol=0)
        errors.append(float(np.max(np.abs(logits - want))))

    verify(5)
    for pending, ids in ((False, [8, 9, 10]), (True, [11, 12, 13, 14])):
        for _ in range(3):
            gen.generate_next_token()
            verify(0)
        if pending:
            gen.generate_next_token()
        prefix = gen.get_sequence(0).copy()
        gen.append_tokens(np.array(ids, np.int32))
        verify(len(ids))
        np.testing.assert_array_equal(
            gen.get_sequence(0), np.concatenate((prefix, ids))
        )
    return {"heads": heads, "width": 66, "pending_append": True, "max_abs": max(errors)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--codec-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True)
    good = args.codec_dir / "codec.bin"
    bad = out / "truncated.bin"
    bad.write_bytes(good.read_bytes()[:16])
    with np.load(args.codec_dir / "constants.npz") as constants:
        results = [
            exercise(out / f"h{heads}", heads, good, constants, False)
            for heads in (16, 24)
        ]
        results.append(exercise(out / "invalid", 16, bad, constants, True))
    (out / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    print("PASS", results)


if __name__ == "__main__":
    main()
