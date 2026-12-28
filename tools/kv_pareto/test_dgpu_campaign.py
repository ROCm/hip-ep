#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""Host-only checks for the gfx1201 runner's reporting and failure handling."""

import os
import sys

import numpy as np
import pytest
from dgpu_campaign import cache_prefix, check_dispatch, run_leg, summarize


def leg(mode, rnd, decode_ms=10, prompt_hash="same"):
    return {
        "mode": mode,
        "prompt": 4096,
        "turns": 1,
        "round": rnd,
        "peak": {"vram": 2**30, "gtt": 2**29},
        "vram_delta": 2**29,
        "status": "ok",
        "results": [
            {
                "turn": 1,
                "ttft_s": 0.7,
                "prefill_s": 0.6,
                "decode_ms_mean": decode_ms,
                "prompt_sha256": prompt_hash,
            }
        ],
    }


def test_summary_uses_paired_complete_rounds():
    data = [leg("stock", n) for n in range(3)]
    data += [leg("ring", n, ms) for n, ms in enumerate([4, 5, 50])]
    data += [leg("k8v8", n) for n in range(2)]
    rows = {r["mode"]: r for r in summarize(data)}
    assert set(rows) == {"stock", "ring"}
    assert rows["ring"]["decode_tps_gain_pct"] == pytest.approx(100)
    assert rows["ring"]["peak_vram_gib"] == 1
    assert rows["ring"]["max_vram_delta_gib"] == 0.5
    assert rows["ring"]["peak_gtt_gib"] == 0.5
    data[1]["status"] = "oom"
    [row] = summarize(data)
    assert row["mode"] == "ring" and "decode_tps_gain_pct" not in row


def test_mismatched_prompts_are_rejected():
    with pytest.raises(ValueError, match="prompt mismatch"):
        summarize([leg("stock", 0), leg("tq4", 0, prompt_hash="other")], rounds=1)


@pytest.mark.parametrize(
    "mode,marker",
    [("ring", "Ring GQA"), ("tq4", "TurboQuant KV"), ("k8v8", "KV-Pareto prefill")],
)
def test_dispatch_checks_all_phases(mode, marker):
    dense = "[REAL] wrap_group_query_attention (slim/fused)"
    decode = marker.replace("prefill", "decode")
    lines = [f"{marker} q=17 past=0", f"{marker} q=33 past=19", f"{decode} q=1 past=17"]
    text = "\n".join(lines * 8 + ["DISPATCH_OK"])
    assert check_dispatch(text, mode, 8)
    assert not check_dispatch(text, mode, 9)
    assert not check_dispatch(text + dense, mode, 8)
    assert not check_dispatch(text.replace("q=33", "q=1"), mode, 8)
    assert not check_dispatch("DISPATCH_OK", "stock", 8)
    stock = [f"{dense}: batch=1 seq_q={q} seq_kv=256" for q in (17, 1, 33)]
    assert not check_dispatch("\n".join(stock + ["DISPATCH_OK"]), "stock", 8)
    assert check_dispatch("\n".join(stock * 8 + ["DISPATCH_OK"]), "stock", 8)


def test_oom_does_not_hide_unrelated_failures(tmp_path):
    for name in ("gtt", "vram"):
        (tmp_path / f"mem_info_{name}_used").write_text("16")
    for message, status in [
        ("hipErrorOutOfMemory", "oom"),
        ("bad shape", "error"),
        ("ok", "ok"),
    ]:
        cmd = [sys.executable, "-c", f"print({message!r}); exit({int(status != 'ok')})"]
        leg_result = run_leg(cmd, tmp_path / "output.log", tmp_path, os.environ, 5)
        assert leg_result["status"] == status


def test_busy_gpu_skips_launch(tmp_path):
    for name in ("gtt", "vram"):
        (tmp_path / f"mem_info_{name}_used").write_text(str(2**30))
    result = run_leg([], tmp_path / "out", tmp_path, os.environ, 5, max_idle_mib=768)
    assert result["status"] == "busy"
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("width", [256, 140, 66])
def test_cache_prefix_ignores_unused_rows(width):
    cache = np.zeros((1, 4, 256, width), dtype=np.float16)
    raw = cache.view(np.uint8).reshape(-1)
    old = cache_prefix(cache, width)
    assert len(old) == 4 * 17 * 2 * width
    offset = 0
    for size in (256, 16, 8) if width == 140 else (width * 2,):
        raw[offset + 17 * size] = 1
        assert cache_prefix(cache, width) == old
        raw[offset + (3 * 256 + 16) * size] = 1
        assert cache_prefix(cache, width) != old
        raw.fill(0)
        offset += 4 * 256 * size
    with pytest.raises(ValueError, match="physical cache"):
        cache_prefix(cache, width + 1)
