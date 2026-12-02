#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""Actual native OGA Model/Generator execution; no direct-ORT cache wrapper."""

import ctypes as c
import gc
import hashlib
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

from protocol import (
    ROOT,
    WORK,
    INSTALL,
    MODELS,
    DEV,
    CORE,
    SPEC,
    PROFILE,
    GENAI,
    MEMORY_COUNTER,
    MEMORY_SCOPE,
    load,
    save,
    sha,
    text_sha,
    load_oga,
    prepare_model,
    power,
)


class Engine:
    def __init__(self, variant, directory, capacity, install=INSTALL):
        import numpy as np
        import psutil

        self.np, self.variant = np, variant
        self.capacity, self.directory = capacity, directory
        self.install = install
        self.handles = [
            os.add_dll_directory(str(path))
            for path in [install / "bin", DEV / "bin", CORE / "bin"]
        ]
        os.environ["LIB"] = (
            os.pathsep.join(map(str, [DEV / "lib", install / "lib"]))
            + os.pathsep
            + os.environ.get("LIB", "")
        )
        self.hip = c.CDLL(str(CORE / "bin/amdhip64_7.dll"))
        self.kernels = c.CDLL(str(install / "bin/custom_kernels_gfx1151.dll"))
        ep_name = "hipgpu.dll"
        self.ep = c.CDLL(str(install / "bin" / ep_name))
        sys.path.insert(0, str(ROOT / "tools/turboquant/benchmark"))
        from windows_memory import Memory

        assert MEMORY_COUNTER.parent.name == "build"
        self.memory = Memory(MEMORY_COUNTER.parent.parent, self.hip, self.ep)
        self.og = load_oga()
        config = prepare_model(variant, directory / "model", capacity, install)
        self.eos = set(config["model"]["eos_token_id"])
        export = load(MODELS / "export.json")
        source = MODELS / variant
        expected = (
            export["release_files"][SPEC["filename"]]["sha256"]
            if variant == "Original"
            else export["derivative_graph_sha256"]
        )
        assert sha(source / SPEC["filename"]) == expected
        if variant != "Original":
            assert sha(source / "qsa.selectors.bin") == export["selector_data_sha256"]
        assert config["model"]["type"] == SPEC["model_type"]
        assert not config["model"]["decoder"].get("pipeline")
        self.receipt = dict(
            state="loading",
            profile=PROFILE,
            variant=variant,
            execution_stack="native_oga_amd_release",
            model=export["model"],
            revision=export["revision"],
            graph_sha256=expected,
            export_receipt_sha256=sha(MODELS / "export.json"),
            runtime_config_sha256=sha(directory / "model/genai_config.json"),
            capacity=capacity,
            native_oga_execution_attempted=True,
            native_oga_qualified=False,
            native_cache_owner="GenAI Generator",
            genai_version=self.og.__version__,
            genai_module=self.og.__file__,
            genai_source_commit=self.og.__commit__,
            genai_qsa_patch_applied=False,
            genai_python_package_sha256={
                p.name: sha(p)
                for p in (GENAI / "onnxruntime_genai").iterdir()
                if p.is_file() and p.suffix.lower() in [".py", ".pyd", ".dll"]
            },
            memory_scope=MEMORY_SCOPE,
            memory_counter_sha256=sha(MEMORY_COUNTER),
            memory_counter_hooks=self.memory.hooked,
            system=dict(
                platform=platform.platform(), python=sys.version, numpy=np.__version__
            ),
            source_sha256={p.name: sha(p) for p in Path(__file__).parent.glob("*.py")},
            source_head=subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
            ).strip(),
            environment={
                k: v
                for k, v in os.environ.items()
                if k.startswith(("HIPDNN_", "OMP_", "OPENBLAS_", "AMDGPU_", "ORT_"))
            },
            power=power(),
        )
        hip_version = c.c_int()
        assert self.hip.hipRuntimeGetVersion(c.byref(hip_version)) == 0
        self.receipt["actual_hip_runtime_version"] = hip_version.value
        device = c.c_int()
        assert self.hip.hipGetDevice(c.byref(device)) == 0
        device_name = c.create_string_buffer(256)
        assert self.hip.hipDeviceGetName(device_name, 256, device.value) == 0
        self.receipt["gpu"] = dict(device=device.value, name=device_name.value.decode())
        self.checkpoint()
        start = time.perf_counter()
        self.model = self.og.Model(str(directory / "model"))
        self.sync()
        self.receipt["load_jit_seconds"] = time.perf_counter() - start
        self.tokenizer = self.og.Tokenizer(self.model)
        assert set(self.tokenizer.eos_token_ids) == self.eos
        names = {
            ep_name,
            "custom_kernels_gfx1151.dll",
            "onnxruntime.dll",
            "onnxruntime-genai.dll",
            "libomp.dll",
            "amdhip64_7.dll",
        }
        loaded = sorted(
            {
                m.path
                for m in psutil.Process().memory_maps()
                if Path(m.path).name.lower() in names
            }
        )
        self.receipt["loaded_binaries"] = {str(p): sha(p) for p in loaded}
        if install == INSTALL:
            build = load(WORK / "build-proof.json")
            for path, digest in self.receipt["loaded_binaries"].items():
                if Path(path).name in build["binaries_sha256"]:
                    assert digest == build["binaries_sha256"][Path(path).name]
        ort_path = next(p for p in loaded if Path(p).name.lower() == "onnxruntime.dll")
        ort_dll = c.CDLL(ort_path)

        class ApiBase(c.Structure):
            _fields_ = [("get_api", c.c_void_p), ("get_version_string", c.c_void_p)]

        ort_dll.OrtGetApiBase.restype = c.POINTER(ApiBase)
        get_version = c.CFUNCTYPE(c.c_char_p)(
            ort_dll.OrtGetApiBase().contents.get_version_string
        )
        version = get_version().decode()
        assert version.startswith("1.31.0"), version
        self.receipt["actual_loaded_ort_version"] = version
        assert str((install / "bin" / ep_name).resolve()).lower() in {
            str(Path(p).resolve()).lower() for p in loaded
        }
        assert any(
            Path(p).name == "onnxruntime-genai.dll" and GENAI in Path(p).parents
            for p in loaded
        )
        self.receipt["after_model_load_memory"] = self.memory.read(True)
        self.receipt["state"] = "loaded_not_qualified"
        self.checkpoint()

    def checkpoint(self):
        save(self.directory / "engine.json", self.receipt)

    def sync(self):
        assert self.hip.hipDeviceSynchronize() == 0

    def audit(self, enabled, reset=False):
        function = getattr(self.kernels, "hip_" + SPEC["model"] + "_qsa_audit")
        function.argtypes = [c.c_int, c.c_int, c.POINTER(c.c_uint64)]
        function.restype = None
        values = (c.c_uint64 * 4)()
        self.sync()
        function(int(enabled), int(reset), values)
        return dict(
            zip(
                [
                    "select_calls",
                    "selected_query_rows",
                    "pruned_query_rows",
                    "multi_token_append_calls",
                ],
                map(int, values),
            )
        )

    def generator(self, suppress_eos=False, min_length=None):
        params = self.og.GeneratorParams(self.model)
        params.set_search_options(
            max_length=self.capacity,
            min_length=self.capacity if suppress_eos else (min_length or 0),
            batch_size=1,
            num_beams=1,
            do_sample=False,
            top_k=1,
            top_p=1.0,
        )
        return self.og.Generator(self.model, params)

    def logits(self, generator):
        # GetOutput is a passive read. GetLogits after sampling could execute a
        # pending model token and would invalidate generation/timing semantics.
        output = self.np.asarray(generator.get_output("logits"))
        if SPEC["model"] == "llama":
            # The immutable AMD Llama graph emits all prompt positions. Keep
            # that output-head work and passively validate its last position.
            assert output.ndim == 3 and output.shape[1] > 0, output.shape
            output = output[:, -1:, :]
        assert output.shape == (1, 1, SPEC["vocab"]), output.shape
        assert self.np.isfinite(output).all(), "Non-finite native OGA logits"
        return output.reshape(-1).astype(self.np.float32).copy()

    def performance(self, tokens, label):
        np = self.np
        assert 0 < len(tokens) and len(tokens) + 128 <= self.capacity
        gen = self.generator(suppress_eos=True)
        self.sync()
        before = self.memory.read(True)
        power()
        start = time.perf_counter()
        gen.append_tokens(tokens)
        self.sync()
        prefill_end = time.perf_counter()
        prefill_memory = self.memory.read(True)
        selection_start = time.perf_counter()
        gen.generate_next_token()
        first_token = np.asarray(gen.get_next_tokens()).copy()
        assert first_token.size == 1
        self.sync()
        first_end = time.perf_counter()
        for _ in range(127):
            gen.generate_next_token()
        self.sync()
        end = time.perf_counter()
        decode_memory = self.memory.read(True)
        sequence = np.asarray(gen.get_sequence(0)).copy()
        assert len(sequence) == len(tokens) + 128
        assert np.array_equal(sequence[: len(tokens)], tokens)
        assert int(first_token.reshape(-1)[0]) == int(sequence[len(tokens)])
        assert decode_memory["unknown_frees"] == decode_memory["failures"] == 0
        row = dict(
            label=label,
            prompt_tokens=len(tokens),
            generated_tokens=128,
            decode_model_forwards=127,
            source_derived_decode_session_run_calls=128
            if SPEC["model"] == "qwen" and self.variant == "Original"
            else 127,
            physical_run_count_scope="Derived from pinned native GenAI recurrent-capture fixup; no HIP-EP graph replay assumed",
            generator_generate_next_token_calls=128,
            prompt_token_ids_sha256=hashlib.sha256(
                tokens.astype("<i4").tobytes()
            ).hexdigest(),
            generated_token_ids_sha256=hashlib.sha256(
                sequence[len(tokens) :].astype("<i4").tobytes()
            ).hexdigest(),
            prefill_seconds=prefill_end - start,
            first_token_selection_seconds=first_end - selection_start,
            ttft_seconds=first_end - start,
            ttft_inference_phases_seconds=prefill_end
            - start
            + first_end
            - selection_start,
            ttft_observer_gap_seconds=selection_start - prefill_end,
            first_host_token_read_timed=True,
            decode_seconds=end - first_end,
            decode_ms_per_model_forward=(end - first_end) * 1000 / 127,
            decode_tokens_per_second=127 / (end - first_end),
            before_memory=before,
            prefill_memory=prefill_memory,
            decode_memory=decode_memory,
            phase_peak_tracked_bytes=max(prefill_memory["peak"], decode_memory["peak"]),
            generator_setup_peak_bytes=before["peak"],
            peak_tracked_bytes=max(
                before["peak"],
                prefill_memory["peak"],
                decode_memory["peak"],
                self.receipt["after_model_load_memory"]["peak"],
            ),
            timing_scope="Synchronized CPU wall phases; excludes model/JIT, Generator setup, counter reads and sequence readback; inference allocations included",
            ttft_scope="Wall append start through materialized first host token, including the separately reported memory-counter observer gap",
        )
        del gen
        gc.collect()
        self.sync()
        return row

    def generate(self, prompt, limit, progress=None):
        np = self.np
        ids = np.asarray(self.tokenizer.encode(prompt), dtype=np.int32)
        assert len(ids) + limit <= self.capacity, (
            "Untruncated prompt plus full reserve exceeds qualified capacity"
        )
        gen = self.generator()
        self.sync()
        begin = time.perf_counter()
        gen.append_tokens(ids)
        self.sync()
        prefill = time.perf_counter() - begin
        self.logits(gen)
        tokens = []
        decode_begin = time.perf_counter()
        for index in range(limit):
            assert not gen.is_done(), (
                "Native Generator finished before the requested token step"
            )
            gen.generate_next_token()
            values = np.asarray(gen.get_next_tokens()).reshape(-1)
            assert len(values) == 1 and 0 <= int(values[0]) < SPEC["vocab"]
            tokens.append(int(values[0]))
            if index % 64 == 0 or tokens[-1] in self.eos or index + 1 == limit:
                self.logits(gen)
                if progress:
                    progress(index + 1)
            if tokens[-1] in self.eos:
                assert gen.is_done(), "Native EOS was not recognized by Generator"
                break
        self.sync()
        decode = time.perf_counter() - decode_begin
        sequence = np.asarray(gen.get_sequence(0)).copy()
        assert np.array_equal(sequence[: len(ids)], ids)
        # Native AMDGPU uses CPU greedy search, which does not append the EOS
        # that marks the entire batch done. GetNextTokens still exposes it.
        assert sequence[len(ids) :].tolist() == tokens or (
            tokens[-1] in self.eos
            and gen.is_done()
            and sequence[len(ids) :].tolist() == tokens[:-1]
        )
        result = dict(
            prompt_sha256=text_sha(prompt),
            prompt_tokens=len(ids),
            input_token_ids_sha256=hashlib.sha256(
                ids.astype("<i4").tobytes()
            ).hexdigest(),
            output_token_ids=tokens,
            output_tokens=len(tokens),
            text=self.tokenizer.decode(np.asarray(tokens, dtype=np.int32)),
            stopped_on_eos=tokens[-1] in self.eos,
            hit_token_cap=len(tokens) == limit and tokens[-1] not in self.eos,
            finite_sampled_logits=True,
            finite_checks_every_tokens=64,
            prefill_seconds=prefill,
            generation_seconds=decode,
            decode_model_forwards=max(0, len(tokens) - 1),
            cache_tokens_processed=len(ids) + len(tokens) - 1,
            decode_timing_includes="First selection, native token reads, EOS checks and sampled passive finite-logit checks",
            capacity=self.capacity,
            fresh_generator=True,
            pruning_exposure=dict(
                possible=self.variant != "Original"
                and len(ids) + len(tokens) - 1 > 2052,
                prefill_query_positions=max(0, len(ids) - 2052)
                if self.variant != "Original"
                else 0,
                decode_forward_query_positions=sum(
                    len(ids) + i - 1 >= 2052 for i in range(1, len(tokens))
                )
                if self.variant != "Original"
                else 0,
            ),
        )
        del gen
        gc.collect()
        self.sync()
        return result
