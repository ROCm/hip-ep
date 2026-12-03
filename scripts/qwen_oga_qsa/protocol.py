#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""Pinned AMD-release/OGA paths and receipts; independent of custom RTN runs."""

import ctypes
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
WORK = Path(os.environ.get("QSA_OGA_WORK_DIR", ROOT / "_local/qwen-oga-current-main"))
INSTALL = Path(os.environ.get("QSA_OGA_HIP_EP_INSTALL", WORK / "install"))
MODELS = Path(os.environ.get("QSA_OGA_MODEL_ROOT", WORK / "models/release-v1"))
GENAI = Path(
    os.environ.get("QSA_OGA_GENAI_PATH", Path(sys.prefix) / "Lib/site-packages")
)
DEV = CORE = Path(os.environ.get("QSA_OGA_ROCM_ROOT", WORK / "deps/therock/rocm"))
SEALED = ROOT / "_local/common-longbench"
MEMORY_COUNTER = Path(
    os.environ.get("QSA_OGA_MEMORY_COUNTER", WORK / "build/windows_memory_counter.dll")
)
PROFILE = os.environ.get("QSA_OGA_PROFILE", "qwen-eight")
PROFILES = {
    "qwen-four": dict(
        model="qwen",
        variant="Four",
        filename="text.onnx",
        model_type="qwen3_5",
        vocab=248320,
        hidden=5120,
        layers=[27, 31, 35, 39],
    ),
    "qwen-eight": dict(
        model="qwen",
        variant="Eight",
        filename="text.onnx",
        model_type="qwen3_5",
        vocab=248320,
        hidden=5120,
        layers=[3, 7, 23, 27, 31, 35, 39, 63],
    ),
    "llama-eight": dict(
        model="llama",
        variant="Eight",
        filename="model.onnx",
        model_type="llama",
        vocab=128256,
        hidden=4096,
        layers=[12, 17, 18, 19, 23, 26, 28, 29],
    ),
}
SPEC = PROFILES[PROFILE]
LAYERS = SPEC["layers"]
MEMORY_SCOPE = (
    "Live requested HIP device plus mapped-host allocation bytes through the "
    "measured EP DLL's hipMalloc/hipHostMalloc/hipFree/hipHostFree imports, "
    "including retained EP pools. Excludes runtime/BLAS-internal allocations "
    "outside these imports, CPU interpreter, rounding and WDDM physical residency."
)


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for data in iter(lambda: stream.read(8 << 20), b""):
            digest.update(data)
    return digest.hexdigest()


def text_sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def power():
    class Status(ctypes.Structure):
        _fields_ = [
            ("ac", ctypes.c_ubyte),
            ("flag", ctypes.c_ubyte),
            ("percent", ctypes.c_ubyte),
            ("reserved", ctypes.c_ubyte),
            ("life", ctypes.c_uint32),
            ("full", ctypes.c_uint32),
        ]

    status = Status()
    assert ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(status))
    assert status.ac == 1, "AC power required"
    return dict(ac=int(status.ac), battery_percent=int(status.percent))


def environment():
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(
            ("HIP_GQA_", "HIP_EP_GQA_", "HIPDNN_GQA_", "HIPDNN_EP_GQA_", "TQ_")
        )
    }
    env.update(
        AMDGPU_EP_PATH=str(INSTALL / "bin/hipgpu.dll"),
        HIPDNN_EP_STRICT="1",
        HIPDNN_EP_DEBUG="0",
        HIPDNN_EP_PERF="0",
        HIPDNN_EP_USE_RING_ATTENTION="0",
        THEROCK_DIST=str(DEV),
        OMP_NUM_THREADS="2",
        OPENBLAS_NUM_THREADS="2",
        PYTHONPATH=str(GENAI),
        HIP_EP_PROFILE_ALLOCATOR_DLL=str(MEMORY_COUNTER),
    )
    env.pop("KMP_DUPLICATE_LIB_OK", None)
    env["PATH"] = (
        os.pathsep.join(
            map(str, [INSTALL / "bin", DEV / "bin", CORE / "bin", DEV / "lib/llvm/bin"])
        )
        + os.pathsep
        + env.get("PATH", "")
    )
    env["LIB"] = (
        os.pathsep.join(map(str, [DEV / "lib", INSTALL / "lib"]))
        + os.pathsep
        + env.get("LIB", "")
    )
    return env


def load_oga():
    # Tokenizer(path) uses the native CPU tokenizer without constructing Model.
    sys.path.insert(0, str(GENAI))
    import onnxruntime_genai as og

    assert og.__version__ == "0.19.0"
    assert og.__commit__ == "5431cbd3129c60a882a1e19c942159735f10d287", (
        "Use the resolved GenAI fork revision from the current-main baseline"
    )
    assert Path(og.__file__).resolve().parent == (GENAI / "onnxruntime_genai").resolve()
    return og


def native_template():
    directory = MODELS / "Original"
    path = directory / "chat_template.jinja"
    return (
        path.read_text(encoding="utf-8")
        if path.exists()
        else load(directory / "tokenizer_config.json")["chat_template"]
    )


def native_wrapper(tokenizer, text):
    template = native_template()
    # GenAI 0.19 has no arbitrary template-kwargs argument. This sets the sealed
    # thinking-disabled option while leaving the released Jinja file immutable.
    return tokenizer.apply_chat_template(
        json.dumps([dict(role="user", content=text)], ensure_ascii=False),
        template_str=(
            "{% set enable_thinking = false %}" if SPEC["model"] == "qwen" else ""
        )
        + template,
        add_generation_prompt=True,
    )


def prepare_model(variant, directory, capacity, install=INSTALL):
    directory.mkdir(parents=True, exist_ok=False)
    source = MODELS / variant
    for path in source.iterdir():
        if path.is_file() and path.name != "genai_config.json":
            os.link(path, directory / path.name)
    config = load(source / "genai_config.json")
    # Capacity/search limits and provider routing only; no graph/weight edits.
    config["model"]["context_length"] = capacity
    config["search"].update(
        max_length=capacity, min_length=0, past_present_share_buffer=True
    )
    assert "chunk_size" not in config["search"]
    for name in [n for n in ["embedding", "decoder"] if n in config["model"]]:
        session = config["model"][name]["session_options"]
        session["provider_options"] = [
            {
                "AMDGPU": {
                    "profile": "hip",
                    "config_file": str(install / "bin/morphizen_config.json"),
                }
            }
        ]
        session["session.disable_cpu_ep_fallback"] = "1"
    # The unused shipping vision graph is retained, with its original routing.
    save(directory / "genai_config.json", config)
    return config
