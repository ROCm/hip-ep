#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""Greedy/EOS/cap control: no extra decode or silent context-budget reduction."""

import sys
from pathlib import Path
from types import SimpleNamespace
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts/longbench_hip"))
import worker


@pytest.mark.parametrize(
    "sequence,maximum,expected,eos",
    [([3, 2, 4], 3, [3, 2], True), ([3, 4, 5], 3, [3, 4, 5], False)],
)
def test_exact_generation_stopping(
    sequence, maximum, expected, eos, tmp_path, monkeypatch
):
    engine = object.__new__(worker.Engine)
    engine.torch = torch
    engine.capacity = 16
    engine.eos = {2}
    engine.variant = "Changed"
    engine.identity_sha = "fixture"
    engine.identity = {"layers": [1]}
    engine.paths = {"threshold": 4}
    engine.tokenizer = SimpleNamespace(decode=lambda tokens, **kwargs: str(tokens))
    engine.encoded = lambda prompt: [7, 8, 9]
    engine.tensor = lambda ids: torch.tensor([ids])
    calls = []

    def forward(ids, past=0):
        calls.append((ids.tolist(), past))
        engine.seen = past + ids.shape[1]
        out = torch.zeros((1, 1, 10))
        out[..., sequence[len(calls) - 1]] = 1
        return out

    engine.forward = forward
    monkeypatch.setattr(worker, "power", lambda: {"ac": 1})
    result = engine.generate("fixture", maximum, tmp_path / "progress.json")
    assert result["tokens"] == expected
    assert len(calls) == len(expected)
    assert [past for _, past in calls] == [0] + list(range(3, 3 + len(expected) - 1))
    assert result["stopped_on_eos"] == eos and result["hit_token_cap"] != eos
    assert result["cache_tokens_processed"] == 3 + len(expected) - 1
    assert not result["context_budget_reduced"]


def test_oversize_fixed_reserve_fails_before_execution(tmp_path):
    engine = object.__new__(worker.Engine)
    engine.capacity = 3
    engine.encoded = lambda prompt: [1, 2, 3]
    with pytest.raises(AssertionError, match="fixed reserve"):
        engine.generate("fixture", 1, tmp_path / "progress.json")
