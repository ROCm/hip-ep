#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""Full-graph/cache destination controls, separate from task accuracy."""

import argparse
import json
import hashlib
import os
import time
from common import WORK, save, sha

os.environ["QSA_ORT_PROFILE_DIR"] = str(WORK / "validation-profiles")
from native_inference import Native
from validate_kernels import relative
from reference import Reference
from fixture import load_timing_fixture
import torch


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-reference", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    timing, raw_fixture, values = load_timing_fixture()
    ids = torch.tensor(values[:4160], device="cuda", dtype=torch.int64)[None]
    result = dict(
        state="running",
        timing_fixture_sha256=hashlib.sha256(raw_fixture).hexdigest(),
        controls={},
        source_cached_logit_discrepancy_relative_rms=0.241799548,
        source_discrepancy_resolved=False,
    )
    start = time.perf_counter()
    original = Native(WORK / "models/Original", 4160)
    result["Original_cold_load_seconds"] = time.perf_counter() - start
    originals = {}
    for n in [16, 2052, 2056, 4096]:
        logits = original.forward(ids[:, :n]).clone()
        assert torch.isfinite(logits).all()
        originals[n] = logits
    assert torch.equal(original.forward(ids[:, :4096]), originals[4096])
    result["controls"]["Original_replay_bitexact"] = True
    start = time.perf_counter()
    eight = Native(WORK / "models/Eight", 4160, caches=original.caches)
    result["Eight_cold_load_seconds"] = time.perf_counter() - start
    changed = {}
    for n in [16, 2052, 2056, 4096]:
        logits = eight.forward(ids[:, :n]).clone()
        assert torch.isfinite(logits).all()
        changed[n] = logits
        if n <= 2052:
            assert torch.equal(logits, originals[n]), (
                n,
                relative(logits, originals[n]),
            )
    result["controls"]["full_support_bitexact_positions_0_through_2051"] = True
    assert torch.equal(eight.forward(ids[:, :4096]), changed[4096])
    result["controls"]["Eight_pruning_active_replay_bitexact"] = True
    pointers = {k: t.data_ptr() for k, t in original.caches.items()}
    for model, full in [(original, originals), (eight, changed)]:
        for prefix, end in [(2052, 2056), (4092, 4096)]:
            model.forward(ids[:, :prefix])
            y = None
            for position in range(prefix, end):
                y = model.forward(ids[:, position : position + 1], past=position)
            error = relative(y, full[end])
            assert error <= 0.03, (model.folder.name, prefix, error)
            result["controls"][
                f"{model.folder.name}_cached_{prefix}_to_{end}_relative_rms"
            ] = error
    assert pointers == {k: t.data_ptr() for k, t in eight.caches.items()}
    result["controls"]["shared_KV_pointers_stable"] = True
    if not args.skip_reference:
        ref = Reference()
        for sparse, outputs, name, n in [
            (False, originals, "Original", 16),
            (False, originals, "Original", 4096),
            (True, changed, "Eight", 4096),
        ]:
            start = time.perf_counter()
            expected = ref.forward(ids[:, :n], sparse=sparse)
            error = relative(outputs[n], expected)
            result["controls"][f"{name}_independent_Torch_{n}_relative_rms"] = error
            print(
                name,
                n,
                error,
                "reference seconds",
                time.perf_counter() - start,
                flush=True,
            )
            save(WORK / "model-validation-progress.json", result)
            assert error <= 0.03, (name, n, error)
    result["profiles"] = {}
    for model in [original, eight]:
        profile = __import__("pathlib").Path(model.sess.end_profiling())
        events = json.loads(profile.read_text())
        kernels = [
            e
            for e in events
            if e.get("cat") == "Node" and e["name"].endswith("_kernel_time")
        ]
        assert kernels and all(
            e["args"].get("provider") == "OLMoHipEP" for e in kernels
        )
        result["profiles"][model.folder.name] = dict(
            path=str(profile),
            sha256=sha(profile),
            kernel_names=sorted(set(e["name"] for e in kernels)),
            cpu_fallback=False,
        )
        assert len(set(e["name"] for e in kernels)) == 1
    result.update(
        state="passed",
        elapsed_seconds=time.perf_counter() - start,
        task_accuracy_measured=False,
    )
    save(WORK / "model-validation.json", result)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
