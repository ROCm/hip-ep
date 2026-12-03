#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""Logical native steps: passive reads and EOS never advance a pending token."""

import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest


def load_driver():
    folder = Path(__file__).resolve().parents[2] / "scripts/qwen_oga_qsa"

    def load(name, path):
        spec = importlib.util.spec_from_file_location(name, path)
        result = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(result)
        return result

    protocol = load("native_oga_test_protocol", folder / "protocol.py")
    previous = sys.modules.get("protocol")
    try:
        sys.modules["protocol"] = protocol
        return load("native_oga_test_engine", folder / "engine.py")
    finally:
        if previous is None:
            sys.modules.pop("protocol", None)
        else:
            sys.modules["protocol"] = previous


driver = load_driver()


class Generator:
    def __init__(self, sequence):
        self.sequence = sequence
        self.tokens = []
        self.prompt = []
        self.forwards = 0
        self.host_token_reads = 0

    def append_tokens(self, tokens):
        assert not self.prompt
        self.prompt = tokens.tolist()

    def generate_next_token(self):
        self.forwards += int(bool(self.tokens))
        self.tokens.append(self.sequence[len(self.tokens)])

    def get_next_tokens(self):
        self.host_token_reads += 1
        return np.asarray(self.tokens[-1:], np.int32)

    def get_sequence(self, index):
        assert index == 0
        tokens = self.tokens
        if getattr(self, "omit_terminal_eos", False) and self.is_done():
            tokens = tokens[:-1]
        return np.asarray(self.prompt + tokens, np.int32)

    def get_output(self, name):
        assert name == "logits"
        return np.zeros((1, 1, 248320), np.float16)

    def get_logits(self):
        raise AssertionError("GetLogits may execute a pending token")

    def is_done(self):
        return bool(self.tokens) and self.tokens[-1] == 2


def engine(sequence, prompt_length=2053):
    result = object.__new__(driver.Engine)
    result.np = np
    result.variant = "Eight"
    result.eos = {2}
    result.capacity = 65536
    result.sync = lambda: None
    result.receipt = dict(after_model_load_memory=dict(peak=0))
    result.tokenizer = SimpleNamespace(
        encode=lambda text: list(range(100, 100 + prompt_length)),
        decode=lambda tokens: str(tokens.tolist()),
    )
    generator = Generator(sequence)
    result.generator = lambda **options: generator
    return result, generator


@pytest.mark.parametrize(
    "tokens,limit,expected",
    [([3, 2, 7], 3, [3, 2]), ([3, 4, 5], 3, [3, 4, 5]), ([2, 9], 2, [2])],
)
@pytest.mark.parametrize("omit_terminal_eos", [False, True])
def test_native_eos_and_caps_without_extra_forward(
    tokens, limit, expected, omit_terminal_eos
):
    instance, gen = engine(tokens)
    gen.omit_terminal_eos = omit_terminal_eos
    row = instance.generate("fixture", limit)
    assert row["output_token_ids"] == expected
    assert gen.forwards == row["decode_model_forwards"] == len(expected) - 1
    assert row["stopped_on_eos"] == (expected[-1] == 2)
    assert row["hit_token_cap"] == (expected[-1] != 2)
    assert (
        row["pruning_exposure"]["decode_forward_query_positions"] == len(expected) - 1
    )


def test_missing_non_eos_token_is_still_rejected():
    instance, gen = engine([3, 4])
    gen.get_sequence = lambda index: np.asarray(gen.prompt + gen.tokens[:-1], np.int32)
    with pytest.raises(AssertionError):
        instance.generate("fixture", 2)


def test_perf_128_emissions_are_127_logical_decode_steps(monkeypatch):
    instance, gen = engine([3] * 128, prompt_length=16)
    instance.memory = SimpleNamespace(
        read=lambda reset: dict(peak=0, unknown_frees=0, failures=0)
    )
    monkeypatch.setattr(driver, "power", lambda: None)
    row = instance.performance(np.arange(16, dtype=np.int32), "fixture")
    assert len(gen.tokens) == 128 and gen.forwards == 127
    assert gen.host_token_reads == 1 and row["first_host_token_read_timed"]
    assert row["generated_tokens"] == 128 and row["decode_model_forwards"] == 127


def test_full_reserve_required_before_generator_allocation():
    instance, gen = engine([3])
    instance.capacity = 2053
    with pytest.raises(AssertionError, match="full reserve"):
        instance.generate("fixture", 1)
    assert not gen.prompt


@pytest.mark.parametrize("vocab,eos", [(248320, 248046), (128256, 128009)])
def test_profile_specific_vocabulary_and_native_eos(monkeypatch, vocab, eos):
    monkeypatch.setattr(
        driver, "SPEC", dict(vocab=vocab, model="llama" if vocab == 128256 else "qwen")
    )
    instance, gen = engine([vocab - 1, eos])
    instance.eos = {eos}
    gen.is_done = lambda: bool(gen.tokens) and gen.tokens[-1] == eos
    gen.omit_terminal_eos = True
    gen.get_output = lambda name: np.zeros((1, 1, vocab), np.float16)
    row = instance.generate("fixture", 3)
    assert row["output_token_ids"] == [vocab - 1, eos]
    assert row["stopped_on_eos"] and not row["hit_token_cap"]
    assert row["decode_model_forwards"] == gen.forwards == 1


def test_decoder_only_amd_release_keeps_graph_and_source_config(tmp_path, monkeypatch):
    import json

    source = tmp_path / "source"
    source.mkdir()
    original = source / "Original"
    original.mkdir()
    graph = original / "model.onnx"
    graph.write_bytes(b"immutable released graph")
    config = dict(
        model=dict(
            context_length=131072,
            decoder=dict(session_options=dict(provider_options=[dict(dml={})])),
        ),
        search=dict(do_sample=True),
    )
    config_path = original / "genai_config.json"
    config_path.write_text(json.dumps(config))
    frozen = config_path.read_bytes()
    monkeypatch.setitem(driver.prepare_model.__globals__, "MODELS", source)
    destination = tmp_path / "run-model"
    routed = driver.prepare_model("Original", destination, 65536, tmp_path / "install")
    assert (destination / "model.onnx").read_bytes() == graph.read_bytes()
    assert config_path.read_bytes() == frozen
    session = routed["model"]["decoder"]["session_options"]
    assert session["session.disable_cpu_ep_fallback"] == "1"
    assert list(session["provider_options"][0]) == ["AMDGPU"]
    assert routed["model"]["context_length"] == 65536


@pytest.mark.parametrize("positions", [1, 16])
def test_native_llama_full_sequence_logits_are_passive(positions, monkeypatch):
    monkeypatch.setattr(driver, "SPEC", dict(vocab=128256, model="llama"))
    instance, gen = engine([3])
    values = np.zeros((1, positions, 128256), np.float16)
    values[:, -1, :] = 7
    gen.get_output = lambda name: values
    logits = instance.logits(gen)
    assert logits.shape == (128256,) and (logits == 7).all()
    assert gen.forwards == 0 and not gen.tokens
