#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""Reject invalid native QSA position and cache transitions and verify recovery."""

from common import WORK, save
from native_inference import Native
import torch


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    model = Native(WORK / "models/Eight", 4160)
    ids = torch.arange(16, device="cuda", dtype=torch.int64)[None] + 100
    controls = {}

    def rejected(label, prepared):
        try:
            model.execute(prepared)
        except Exception as error:
            controls[label] = dict(rejected=True, error=str(error)[-1000:])
        else:
            raise AssertionError(label + " unexpectedly accepted")

    for tensor in model.caches.values():
        tensor.zero_()
    rejected("decode_without_prefill", model.prepare(ids[:, :1], past=100))
    original = Native(WORK / "models/Original", 4160, caches=model.caches)
    full_ids = torch.arange(2052, device="cuda", dtype=torch.int64)[None] + 100
    dense = original.forward(full_ids, all_logits=True).clone()
    changed = model.forward(full_ids, all_logits=True)
    assert torch.equal(dense, changed)
    controls["all_2052_full_support_position_logits_bitexact"] = True
    del dense, changed

    expected = model.forward(ids).clone()
    prepared = model.prepare(ids)
    prepared["inputs"]["position_ids"][0, 5] = 6
    rejected("noncontiguous_position_ids", prepared)
    assert torch.equal(model.forward(ids), expected)
    rejected("discontinuous_decode", model.prepare(ids[:, :1], past=18))
    model.forward(ids)
    key = "present_0_key"
    prepared = model.prepare(ids[:, :1], past=16)
    # Bind a distinct output tensor rather than the persistent K input.
    from runtime import binding

    prepared["outputs"][key] = torch.empty_like(model.caches["past_0_key"])
    prepared["io"] = binding(model.sess, prepared["inputs"], prepared["outputs"])
    # Layer0 is dense; change an actual QSA node's output as well.
    key = "present_12_key"
    prepared["outputs"][key] = torch.empty_like(model.caches["past_12_key"])
    prepared["io"] = binding(model.sess, prepared["inputs"], prepared["outputs"])
    rejected("non_inplace_sparse_decode_cache", prepared)
    assert torch.equal(model.forward(ids), expected)
    model.forward(ids[:, :1], past=16)
    controls["fresh_prefill_recovery_and_decode"] = True
    save(WORK / "guard-validation.json", dict(state="passed", controls=controls))
    print("Native transition guards passed", flush=True)


if __name__ == "__main__":
    main()
