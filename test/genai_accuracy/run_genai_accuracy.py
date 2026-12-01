#!/usr/bin/env python3
#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""GenAI end-to-end accuracy gate for the Windows GPU workflow.

Runs the accuracy test framework vendored in test/genai_accuracy/framework/
(run_accuracy.py) on a GenAI model through the AMDGPU (HIP) EP from a
gpu-test-package, and compares the result with the latest main run. See
test/genai_accuracy/README.md.

Subcommands:
  prepare  Copy the vendored framework into the cache root, build or reuse the
           Python venv, install the package's ORT/OGA wheels, and make each model available: in the
           model store, else downloaded from Hugging Face, else the copy staged
           for the OGA/VLM benchmarks used in place. A model found nowhere is
           skipped by run.
  run      Mirror the model, generate its AMDGPU genai_config, run the test and
           write <results-dir>/result.json. Exits 1 when the test fails.
  report   Render one Markdown table of every model's result.json against
           the main baseline and list perplexity regressions beyond the
           tolerance.

Only the standard library is used here; the framework runs in the venv.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

# The framework is vendored next to this script (see framework/README.md and
# README.md for its upstream origin). Each result records a hash of its
# contents, so a baseline taken with different framework sources is reported
# as not comparable instead of being gated against.
FRAMEWORK_SOURCE_DIR = Path(__file__).resolve().parent / "framework"
VLM_TEMPLATE_CONFIG = "test_config_vlm.json"
TEXT_TEMPLATE_CONFIG = "test_config.json"

# Mirrors one entry of the GenAI modelzoo used by the HIP EP GenAI CI.
MODELS = {
    "Qwen3.8-Flash-Next": {
        "hf_repo": "amd/Qwen3.8-Flash-Next_gpuep_1.0_gpu_128",
        "revision": "52f7f5d1c5184c47146cdb2cc92814c8e46c2ebe",
        "test": "PPL_VLM",
        "variant": "allgpu",
        # The modelzoo entry's ci_options. HIP_CHUNK_SIZE sets search.chunk_size
        # in the generated AMDGPU config; LLM_TOKENS_MITRIX only drives the
        # performance cases and is logged for parity with the Jenkins flow.
        "ci_options": {
            "LLM_TOKENS_MITRIX": "128|128,2048|128,16384|128",
            "HIP_CHUNK_SIZE": 512,
        },
        "hip_provider_options": {},
    },
    # The models below have no Hugging Face source: they are the models the OGA
    # and VLM benchmark steps use, staged once on the runner under
    # <staged-root>/<WORKSPACE_MODEL_DIRS>/<name>, and are used in place. A model
    # that is not staged is skipped. The keys are the staged directory names.
    "gpt-oss-20b-webgpu-int4-rtn-block-32": {
        "hf_repo": None,
        "revision": None,
        # LLMs run the text PPL test the way the Jenkins flow does: wikitext2, a
        # 512-token window, 2% of the corpus (the template's stride is kept).
        "test": "PPL",
        "template": TEXT_TEMPLATE_CONFIG,
        "seq_len": 512,
        "param_overrides": {"nsamples": 0.02},
        "ci_options": {
            "LLM_TOKENS_MITRIX": "128|128,2048|128,16384|128",
            "HIP_CHUNK_SIZE": 512,
        },
        "hip_provider_options": {},
    },
    "Llama-3.1-8B-awq-g128-int4-asym-fp16-onnx-dml": {
        "hf_repo": None,
        "revision": None,
        "test": "PPL",
        "template": TEXT_TEMPLATE_CONFIG,
        "seq_len": 512,
        "param_overrides": {"nsamples": 0.02},
        "ci_options": {
            "LLM_TOKENS_MITRIX": "128|128,2048|128,16384|128",
            "HIP_CHUNK_SIZE": 512,
        },
        "hip_provider_options": {},
    },
    "gemma-4-E4B-it-fp16-int4-kquant-prune-logits": {
        "hf_repo": None,
        "revision": None,
        "test": "PPL_VLM",
        "template": VLM_TEMPLATE_CONFIG,
        "variant": "allgpu",
        "ci_options": {
            "LLM_TOKENS_MITRIX": "128|128,2048|128,16384|128",
        },
        "hip_provider_options": {"enable_graph_capture": "0"},
    },
    "Qwen3.8-27B-fp16-ve-fp16-int4-k_quant-gs128-text-dml-onnx": {
        "hf_repo": None,
        "revision": None,
        "test": "PPL_VLM",
        "template": VLM_TEMPLATE_CONFIG,
        "variant": "allgpu",
        "ci_options": {
            "LLM_TOKENS_MITRIX": "128|128,2048|128,16384|128",
            "HIP_CHUNK_SIZE": 512,
        },
        "hip_provider_options": {},
    },
}
DEFAULT_MODEL = "Qwen3.8-Flash-Next"
# Directories under --staged-root holding the models the OGA and VLM benchmark
# steps use, one subdirectory per model.
WORKSPACE_MODEL_DIRS = ("amdgpu-oga-models", "amdgpu-vlm-models")
# result.json source label for a model without a pinned Hugging Face revision.
STAGED_SOURCE = "staged"

AMDGPU_GENAI_CONFIG = "genai_config_AMDGPU.json"
CPU_FALLBACK_KEY = "session.disable_cpu_ep_fallback"
AMDGPU_PROVIDER = {"AMDGPU": {"profile": "hip"}}

PINNED_PACKAGES = (
    "transformers==5.6.2",
    "tokenizers==0.22.2",
    "huggingface_hub==1.11.0",
    "typer==0.24.0",
    "click==8.2.1",
    "safetensors==0.7.0",
    "regex==2026.4.4",
    "numpy==2.4.4",
    "pandas==3.0.2",
    "psutil",
    "colorama==0.4.6",
    "tqdm==4.67.3",
    "thefuzz==0.22.1",
    "onnx==1.21.0",
    "torch==2.11.0+cpu",
    "datasets",
    "Pillow",
)
GENAI_WHEEL_PATTERNS = (
    "onnxruntime_directml-*.whl",
    "onnxruntime_genai_directml-*.whl",
)


def _log(message: str) -> None:
    print(message, flush=True)


def _run(command: list, **kwargs) -> subprocess.CompletedProcess:
    _log("[CMD] " + subprocess.list2cmdline([str(c) for c in command]))
    return subprocess.run([str(c) for c in command], check=True, **kwargs)


def _model_spec(name: str) -> dict:
    if name not in MODELS:
        raise SystemExit(f"Unknown model {name!r}; known: {', '.join(MODELS)}")
    return MODELS[name]


def _venv_python(venv_dir: Path) -> Path:
    if os.name == "nt":
        return venv_dir / "Scripts" / "python.exe"
    return venv_dir / "bin" / "python"


def _default_models_root() -> str:
    env = os.environ.get("GENAI_MODELS_ROOT")
    if env:
        return env
    return r"C:\models" if os.name == "nt" else str(Path.home() / "models")


def _paths(args, model: str) -> dict:
    cache_root = Path(args.cache_root).resolve()
    models_root = Path(args.models_root).resolve()
    return {
        # A per-prepare copy of the vendored framework: run drops the EP DLL
        # into it and run_accuracy.py runs from it, so the source tree is
        # never written to.
        "framework": cache_root / "accuracy-framework",
        "venv": cache_root / "genai-accuracy-venv",
        "hf_home": cache_root / "hf-home",
        # The model lives in the model store (models_root; CI puts it under the
        # runner workspace); "model" is the link to it under the cache root that
        # the rest of the flow reads.
        "model_store": models_root / model,
        "model": cache_root / "genai-models" / model,
    }


def _sweep_entry(spec: dict):
    """The framework's seq_lengths entry: a window size or a variant name."""
    return spec.get("seq_len") or spec["variant"]


# ---------------------------------------------------------------------------
# prepare
# ---------------------------------------------------------------------------


def _ignore_pycache(_directory: str, names: list[str]) -> set[str]:
    return {n for n in names if n == "__pycache__" or n.endswith((".pyc", ".pyo"))}


def _sync_framework(framework_dir: Path) -> None:
    """Replace the cached framework copy with the vendored sources.

    A fresh copy also drops EP DLLs and caches a previous run left in it.
    """
    if not (FRAMEWORK_SOURCE_DIR / "run_accuracy.py").is_file():
        raise SystemExit(f"Vendored framework not found: {FRAMEWORK_SOURCE_DIR}")
    if framework_dir.exists():
        shutil.rmtree(framework_dir)
    framework_dir.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(FRAMEWORK_SOURCE_DIR, framework_dir, ignore=_ignore_pycache)
    _log(f"Framework copied from {FRAMEWORK_SOURCE_DIR}, hash {_framework_hash()}")


def _framework_hash() -> str:
    """SHA-256 over the vendored framework's relative paths and contents.

    Hashes the source tree, not the cached copy, so the EP DLL that run adds
    to the copy does not change it. Line endings are normalized so a checkout
    with core.autocrlf yields the same hash as one without.
    """
    digest = hashlib.sha256()
    files = sorted(
        p
        for p in FRAMEWORK_SOURCE_DIR.rglob("*")
        if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc"
    )
    for path in files:
        digest.update(path.relative_to(FRAMEWORK_SOURCE_DIR).as_posix().encode())
        digest.update(b"\0")
        digest.update(path.read_bytes().replace(b"\r\n", b"\n"))
        digest.update(b"\0")
    return digest.hexdigest()


def _venv_manifest() -> dict:
    return {
        "python": ".".join(map(str, sys.version_info[:2])),
        "base_executable": str(Path(sys.executable).resolve()),
        "packages": list(PINNED_PACKAGES),
    }


def _ensure_venv(venv_dir: Path) -> Path:
    manifest_path = venv_dir / "genai-accuracy-manifest.json"
    venv_python = _venv_python(venv_dir)
    desired = _venv_manifest()
    if manifest_path.is_file() and venv_python.is_file():
        try:
            current = json.loads(manifest_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            current = None
        if current == desired:
            _log(f"Reusing GenAI accuracy venv: {venv_dir}")
            return venv_python

    if venv_dir.exists():
        shutil.rmtree(venv_dir)
    _run([sys.executable, "-m", "venv", venv_dir])
    _run(
        [
            venv_python,
            "-m",
            "pip",
            "install",
            "--disable-pip-version-check",
            "--upgrade",
            "pip",
        ]
    )
    _run(
        [
            venv_python,
            "-m",
            "pip",
            "install",
            "--disable-pip-version-check",
            "--index-url",
            "https://pypi.org/simple",
            "--extra-index-url",
            "https://download.pytorch.org/whl/cpu",
            *PINNED_PACKAGES,
        ]
    )
    manifest_path.write_text(json.dumps(desired, indent=2) + "\n", encoding="utf-8")
    return venv_python


def _package_wheels(package_dir: Path) -> list:
    wheels = []
    for pattern in GENAI_WHEEL_PATTERNS:
        matches = sorted((package_dir / "wheels").glob(pattern))
        if not matches:
            raise SystemExit(f"Missing {pattern} under {package_dir / 'wheels'}")
        wheels.append(matches[-1])
    return wheels


def _check_wheels(wheels: list) -> None:
    """Fail with a clear message when a package wheel is not a valid archive,
    which means the gpu-test-package download was corrupted."""
    for wheel in wheels:
        try:
            with zipfile.ZipFile(wheel) as archive:
                bad = archive.testzip()
        except (OSError, zipfile.BadZipFile) as exc:
            bad = str(exc)
        if bad is not None:
            raise SystemExit(
                f"{wheel} is corrupt ({bad}): the gpu-test-package download is "
                "damaged; re-run the job"
            )


def _install_package_wheels(
    venv_python: Path, venv_dir: Path, package_dir: Path
) -> None:
    wheels = _package_wheels(package_dir)
    try:
        _check_wheels(wheels)
        # The wheel version does not change between builds, so force the
        # reinstall to pick up this package. Dependencies are reinstalled too,
        # as the Jenkins flow does for the dynamic modelzoo; that resolves numpy
        # to the latest release the ORT wheel accepts, overriding the pin above.
        _run(
            [
                venv_python,
                "-m",
                "pip",
                "install",
                "--disable-pip-version-check",
                "--force-reinstall",
                *wheels,
            ]
        )
    except (SystemExit, subprocess.CalledProcessError):
        # The venv still holds the previous run's wheels. Remove it so run
        # stops with "Run the prepare subcommand first" instead of measuring
        # a stale package; the next prepare rebuilds it.
        shutil.rmtree(venv_dir, ignore_errors=True)
        raise


# Present while a download into the model store is in progress, so an
# interrupted download is not mistaken for a complete model.
DOWNLOAD_MARKER = ".download_incomplete"


def _model_present(model_dir: Path) -> bool:
    return (model_dir / "genai_config.json").is_file() and not (
        model_dir / DOWNLOAD_MARKER
    ).exists()


def _download_model(
    venv_python: Path, spec: dict, model_dir: Path, hf_home: Path
) -> None:
    model_dir.mkdir(parents=True, exist_ok=True)
    marker = model_dir / DOWNLOAD_MARKER
    marker.write_text(f"{spec['hf_repo']}@{spec['revision']}\n", encoding="utf-8")
    # snapshot_download into local_dir is incremental: complete files are
    # verified from local metadata and skipped.
    script = (
        "import sys\n"
        "from huggingface_hub import snapshot_download\n"
        "snapshot_download(repo_id=sys.argv[1], revision=sys.argv[2], local_dir=sys.argv[3])\n"
    )
    env = dict(os.environ, HF_HOME=str(hf_home), HF_HUB_DISABLE_TELEMETRY="1")
    _run(
        [venv_python, "-c", script, spec["hf_repo"], spec["revision"], model_dir],
        env=env,
    )
    marker.unlink()


def _is_link(path: Path) -> bool:
    return os.path.islink(path) or (
        hasattr(os.path, "isjunction") and os.path.isjunction(path)
    )


def _link_model(store_dir: Path, link: Path) -> None:
    """Make `link` point at the model in the shared store."""
    link.parent.mkdir(parents=True, exist_ok=True)
    if os.path.lexists(link):
        if not _is_link(link):
            raise SystemExit(
                f"{link} exists and is not a link; remove it so it can be "
                f"linked to {store_dir}"
            )
        if os.path.realpath(link) == os.path.realpath(store_dir):
            _log(f"Model link up to date: {link} -> {store_dir}")
            return
        # rmdir removes a directory symlink or junction without touching the
        # target; a POSIX symlink needs unlink.
        if os.name == "nt":
            os.rmdir(link)
        else:
            os.unlink(link)
    try:
        os.symlink(store_dir, link, target_is_directory=True)
        _log(f"Linked model: {link} -> {store_dir}")
    except OSError as exc:
        if os.name != "nt":
            raise
        # Creating a symlink needs admin or Developer Mode on Windows; a
        # directory junction needs neither and works for a same-machine target.
        _log(f"[INFO] symlink failed ({exc}); using a directory junction")
        _run(["cmd", "/c", "mklink", "/J", link, store_dir])


def _find_staged_model(name: str, staged_root: Path | None) -> Path | None:
    """The OGA/VLM benchmark copy of the model under the staged root, if any."""
    if staged_root is None:
        return None
    for subdir in WORKSPACE_MODEL_DIRS:
        candidate = staged_root / subdir / name
        if (candidate / "genai_config.json").is_file():
            return candidate
    return None


def _ensure_model(
    venv_python: Path, spec: dict, paths: dict, name: str, staged_root: Path | None
) -> bool:
    """Make the model available; return False when it cannot be obtained.

    Order: already in the store, download from Hugging Face, the staged
    OGA/VLM benchmark copy. A model with none of these is skipped instead of
    failing the run.
    """
    store = paths["model_store"]
    if _model_present(store):
        _log(f"Model already in store, skipping download: {store}")
    elif spec["hf_repo"] is not None:
        _log(f"Model not found in store, downloading to: {store}")
        _download_model(venv_python, spec, store, paths["hf_home"])
    else:
        staged = _find_staged_model(name, staged_root)
        if staged is None:
            _log(
                f"[SKIP] {name} is not in {store} and not staged under "
                f"{staged_root} ({', '.join(WORKSPACE_MODEL_DIRS)}); its test is "
                "skipped."
            )
            if os.environ.get("GITHUB_ACTIONS") == "true":
                print(f"::warning::GenAI accuracy: {name} not found, test skipped")
            return False
        # Used in place: run mirrors it into the work dir and never writes here.
        _log(f"Using the staged benchmark model: {staged}")
        store = staged
    _link_model(store, paths["model"])
    return True


def cmd_prepare(args) -> int:
    package_dir = Path(args.package_dir).resolve()
    first = _paths(args, args.model[0])
    _sync_framework(first["framework"])
    venv_python = _ensure_venv(first["venv"])
    staged_root = Path(args.staged_root).resolve() if args.staged_root else None
    _install_package_wheels(venv_python, first["venv"], package_dir)
    failed = []
    for name in args.model:
        try:
            _ensure_model(
                venv_python, _model_spec(name), _paths(args, name), name, staged_root
            )
        except (SystemExit, subprocess.CalledProcessError, OSError) as exc:
            # One model failing to copy or download must not stop the others.
            _log(f"[ERROR] could not prepare {name}: {exc}")
            failed.append(name)
    if failed:
        _log(f"[ERROR] prepare failed for: {', '.join(failed)}")
        return 1
    return 0


# ---------------------------------------------------------------------------
# run
# ---------------------------------------------------------------------------


def _mirror_model(source: Path, target: Path) -> None:
    """Hard-link the model into the work dir.

    run_accuracy.py switches configs by overwriting genai_config.json in the
    model dir, so it must not run on the shared download. Hard links keep the
    weights out of a second copy; metadata files are copied. Subdirectories
    are mirrored too: some models keep a component (e.g. vision_encoder/) in
    its own directory referenced from genai_config.json.
    """
    if target.exists():
        shutil.rmtree(target)
    target.mkdir(parents=True)
    # followlinks: the model dir and its subdirectories may be links into the
    # store or the staged benchmark copy.
    for root, dirs, files in os.walk(source, followlinks=True):
        dirs[:] = [d for d in dirs if not d.startswith(".")]
        target_root = target / Path(root).relative_to(source)
        target_root.mkdir(parents=True, exist_ok=True)
        for name in files:
            if name.startswith("."):
                continue
            entry = Path(root) / name
            destination = target_root / name
            if entry.suffix == ".json":
                shutil.copy2(entry, destination)
                continue
            try:
                os.link(entry, destination)
            except OSError as exc:
                raise SystemExit(
                    f"Cannot hard-link {entry} into {target} ({exc}); keep the "
                    "work dir on the same volume as the model store"
                ) from None


def _rewrite_sessions(node, provider_options: list) -> None:
    if isinstance(node, dict):
        session_options = node.get("session_options")
        if isinstance(session_options, dict):
            original = session_options.get("provider_options")
            keep_original = isinstance(original, list) and any(
                isinstance(option, dict) and "AMDGPU" in option for option in original
            )
            options = copy.deepcopy(original if keep_original else provider_options)
            preserved = {
                key: value
                for key, value in session_options.items()
                if key not in (CPU_FALLBACK_KEY, "provider_options")
            }
            session_options.clear()
            session_options.update(preserved)
            # Without this, a node the EP rejects silently runs on the CPU EP
            # and the score no longer reflects the GPU path.
            session_options[CPU_FALLBACK_KEY] = "1"
            session_options["provider_options"] = options
        for value in node.values():
            _rewrite_sessions(value, provider_options)
    elif isinstance(node, list):
        for value in node:
            _rewrite_sessions(value, provider_options)


def _write_amdgpu_genai_config(model_dir: Path, spec: dict) -> None:
    config = json.loads((model_dir / "genai_config.json").read_text(encoding="utf-8"))
    provider = copy.deepcopy(AMDGPU_PROVIDER)
    provider["AMDGPU"].update(spec["hip_provider_options"])
    _rewrite_sessions(config.get("model", {}), [provider])
    chunk_size = spec["ci_options"].get("HIP_CHUNK_SIZE")
    if str(chunk_size).strip().lower() == "null":
        # Matches the Jenkins flow: "null" drops the template's chunk_size.
        config.get("search", {}).pop("chunk_size", None)
    elif chunk_size is not None:
        config.setdefault("search", {})["chunk_size"] = int(chunk_size)
    (model_dir / AMDGPU_GENAI_CONFIG).write_text(
        json.dumps(config, indent=4) + "\n", encoding="utf-8"
    )


def _venv_site_packages(venv_python: Path) -> Path:
    result = _run(
        [
            venv_python,
            "-c",
            "import sysconfig; print(sysconfig.get_paths()['purelib'])",
        ],
        capture_output=True,
        text=True,
    )
    return Path(result.stdout.strip())


def _install_dll_search_hook(venv_python: Path, package_bin: Path) -> None:
    """Put the package's onnxruntime.dll and HIP runtime first on the DLL path.

    The ORT wheel ships its own onnxruntime.dll; the AMDGPU EP must load next
    to the package build instead.
    """
    if os.name != "nt":
        return
    site_dir = _venv_site_packages(venv_python)
    dll_dirs = [str(site_dir / "onnxruntime_genai"), str(package_bin)]
    (site_dir / "_genai_dll_init.py").write_text(
        "import os\n"
        f"_DLL_DIRS = {json.dumps(dll_dirs)}\n"
        "_dirs = [d for d in _DLL_DIRS if os.path.isdir(d)]\n"
        "_norm = lambda p: os.path.normcase(os.path.normpath(p))\n"
        "_keep = [p for p in os.environ.get('PATH', '').split(os.pathsep)\n"
        "         if p and _norm(p) not in {_norm(d) for d in _dirs}]\n"
        "os.environ['PATH'] = os.pathsep.join(_dirs + _keep)\n"
        "for _d in _dirs:\n"
        "    os.add_dll_directory(_d)\n",
        encoding="utf-8",
    )
    (site_dir / "_genai_dll_init.pth").write_text(
        "import _genai_dll_init\n", encoding="utf-8"
    )


def _write_compat_sitecustomize(target_dir: Path) -> None:
    # perplexity_vlm.py has a literal '%' in an argparse help string, which
    # Python 3.14 rejects when the parser is built.
    target_dir.mkdir(parents=True, exist_ok=True)
    (target_dir / "sitecustomize.py").write_text(
        "import argparse\n"
        "_check_help = getattr(argparse.ArgumentParser, '_check_help', None)\n"
        "def _lenient_check_help(self, action):\n"
        "    try:\n"
        "        return _check_help(self, action)\n"
        "    except ValueError as exc:\n"
        "        if str(exc) != 'badly formed help string':\n"
        "            raise\n"
        "if _check_help is not None:\n"
        "    argparse.ArgumentParser._check_help = _lenient_check_help\n",
        encoding="utf-8",
    )


def _test_params(framework_dir: Path, spec: dict) -> dict:
    template_name = spec.get("template", VLM_TEMPLATE_CONFIG)
    template = json.loads((framework_dir / template_name).read_text(encoding="utf-8"))
    params = copy.deepcopy(template["tests"][spec["test"]].get("params", {}))
    params.update(spec.get("param_overrides", {}))
    return params


# Per-file tail printed to the CI log on failure; the full logs stay in the
# results artifact.
FAILURE_LOG_TAIL_LINES = 200


def _print_failure_logs(model: str, case_dir: Path) -> None:
    """Print the tail of every framework log so the root cause of a failed
    run is visible in the CI log without downloading the artifact."""
    logs_dir = case_dir / "logs"
    files = (
        sorted(p for p in logs_dir.rglob("*") if p.is_file())
        if logs_dir.is_dir()
        else []
    )
    if not files:
        _log(f"[ERROR] {model}: no framework logs under {logs_dir}")
        return
    for path in files:
        try:
            lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError as exc:
            _log(f"[ERROR] could not read {path}: {exc}")
            continue
        shown = lines[-FAILURE_LOG_TAIL_LINES:]
        omitted = len(lines) - len(shown)
        _log(f"::group::{model} framework log: {path.relative_to(case_dir)}")
        if omitted:
            _log(f"... {omitted} earlier lines omitted (full log in artifact) ...")
        for line in shown:
            _log(line)
        _log("::endgroup::")


def _write_skipped_result(args, spec: dict, results_dir: Path, reason: str) -> None:
    result = {
        "model": args.model,
        "hf_repo": spec["hf_repo"] or STAGED_SOURCE,
        "revision": spec["revision"] or STAGED_SOURCE,
        "framework_hash": _framework_hash(),
        "test": spec["test"],
        "ep": "hip",
        "variant": str(_sweep_entry(spec)),
        "params": {},
        "skipped": True,
        "success": False,
        "error": reason,
        "metrics": {},
        "elapsed_seconds": 0,
    }
    (results_dir / "result.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )


def cmd_run(args) -> int:
    paths = _paths(args, args.model)
    spec = _model_spec(args.model)
    package_dir = Path(args.package_dir).resolve()
    work_dir = Path(args.work_dir).resolve()
    results_dir = Path(args.results_dir).resolve()
    venv_python = _venv_python(paths["venv"])
    if spec["hf_repo"] is None and not _model_present(paths["model"]):
        # No Hugging Face source, and prepare linked it neither from the store
        # nor from the staged benchmark models: skip, do not fail the job.
        reason = (
            f"{args.model} is not in {paths['model_store']} and is not staged "
            "for the OGA/VLM benchmarks"
        )
        results_dir.mkdir(parents=True, exist_ok=True)
        _write_skipped_result(args, spec, results_dir, reason)
        _log(f"[SKIP] {reason}")
        return 0
    if (
        not venv_python.is_file()
        or not (paths["model"] / "genai_config.json").is_file()
    ):
        raise SystemExit("Run the prepare subcommand first")

    for directory in (work_dir, results_dir):
        if directory.exists():
            shutil.rmtree(directory)
        directory.mkdir(parents=True)

    for key, value in spec["ci_options"].items():
        _log(f"[INFO] GenAI model {args.model}: applied ci option {key}={value}")
    _log(f"=== GenAI accuracy test: {args.model} ===")

    model_dir = work_dir / "model" / args.model
    _mirror_model(paths["model"], model_dir)
    _write_amdgpu_genai_config(model_dir, spec)
    _log(
        f"[INFO] generated {AMDGPU_GENAI_CONFIG} for GenAI model {args.model}: "
        f"{model_dir / AMDGPU_GENAI_CONFIG}"
    )

    test = spec["test"]
    # PPL sweeps a window size, PPL_VLM a provider variant name; the framework
    # maps either to a genai_config file by its string form.
    sweep = _sweep_entry(spec)
    params = _test_params(paths["framework"], spec)
    case_dir = work_dir / "output"
    run_config = {
        "model_dir": str(model_dir),
        "output_dir": str(case_dir),
        "package_dir": str(package_dir),
        # gpu-test-package bundles the HIP runtime in bin/.
        "therock_dist": str(package_dir),
        "genai_configs": {str(sweep): AMDGPU_GENAI_CONFIG},
        "tests": {test: {"seq_lengths": [sweep], "params": params}},
    }
    run_config_path = work_dir / "run_accuracy_config.json"
    run_config_path.write_text(
        json.dumps(run_config, indent=2) + "\n", encoding="utf-8"
    )

    _install_dll_search_hook(venv_python, package_dir / "bin")
    ep_dll = package_dir / "bin" / "amdgpu-ep.dll"
    if ep_dll.is_file():
        shutil.copy2(ep_dll, paths["framework"] / ep_dll.name)
    compat_dir = work_dir / "python-compat"
    _write_compat_sitecustomize(compat_dir)

    env = dict(os.environ)
    env["HF_HOME"] = str(paths["hf_home"])
    env["HF_HUB_DISABLE_TELEMETRY"] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONPATH"] = os.pathsep.join(
        filter(None, [str(compat_dir), env.get("PYTHONPATH")])
    )

    command = [
        venv_python,
        paths["framework"] / "run_accuracy.py",
        "--config",
        run_config_path,
        "--tests",
        test,
        "--output-dir",
        case_dir,
        "--package-dir",
        package_dir,
    ]
    start = time.monotonic()
    return_code = subprocess.run(
        [str(c) for c in command], cwd=paths["framework"], env=env
    ).returncode
    elapsed = round(time.monotonic() - start, 1)

    records = []
    detail_path = case_dir / "results_detail.json"
    if detail_path.is_file():
        records = json.loads(detail_path.read_text(encoding="utf-8"))
    record = records[0] if records else {}
    success = return_code == 0 and bool(record.get("success"))
    error = record.get("error") or ""
    if return_code != 0 and not error:
        error = f"run_accuracy.py exited with code {return_code}"
    if not records and not error:
        error = "run_accuracy.py produced no result records"

    result = {
        "model": args.model,
        "hf_repo": spec["hf_repo"] or STAGED_SOURCE,
        "revision": spec["revision"] or STAGED_SOURCE,
        "framework_hash": _framework_hash(),
        "test": test,
        "ep": "hip",
        "variant": str(sweep),
        "params": params,
        "success": success,
        "error": error,
        "metrics": record.get("metrics", {}),
        "elapsed_seconds": elapsed,
    }
    (results_dir / "result.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    for name in ("logs", "results_summary.csv", "results_detail.json"):
        source = case_dir / name
        if source.is_dir():
            shutil.copytree(source, results_dir / name)
        elif source.is_file():
            shutil.copy2(source, results_dir / name)
    shutil.copy2(model_dir / AMDGPU_GENAI_CONFIG, results_dir / AMDGPU_GENAI_CONFIG)

    if not success:
        _print_failure_logs(args.model, case_dir)
    _log(json.dumps(result, indent=2))
    return 0 if success else 1


# ---------------------------------------------------------------------------
# report
# ---------------------------------------------------------------------------

COMPARABLE_KEYS = ("model", "revision", "framework_hash", "test", "ep", "params")


def _load_result(path: str | None) -> dict | None:
    if not path or not Path(path).is_file():
        return None
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _perplexity(result: dict | None) -> float | None:
    if not result or not result.get("success"):
        return None
    value = result.get("metrics", {}).get("perplexity")
    return float(value) if value is not None else None


def _report_row(model: str, current: dict | None, baseline: dict | None, tolerance):
    """One summary table row, an optional note, and an optional regression."""
    if current is None:
        cells = [model, "-", "-", "-", "-", "-", "-", "FAIL"]
        return cells, f"`{model}`: the run did not produce result.json.", None
    test = current.get("test", "-")
    if current.get("skipped"):
        cells = [model, test, "-", "-", "-", "-", "-", "SKIPPED"]
        reason = current.get("error") or "model not available"
        return cells, f"`{model}` skipped: {reason}", None

    cur = _perplexity(current)
    base = _perplexity(baseline)
    comparable = baseline is not None and all(
        current.get(key) == baseline.get(key) for key in COMPARABLE_KEYS
    )
    metrics = current.get("metrics", {})
    samples = (
        f"{metrics['samples_evaluated']}/{metrics['samples_total']}"
        if "samples_evaluated" in metrics and "samples_total" in metrics
        else "-"
    )
    note = regression = None
    main_cell = f"{base:.4f}" if base is not None and comparable else "-"
    delta_cell = "-"
    if cur is None:
        status = "FAIL"
        note = f"`{model}` failed: {current.get('error') or 'no perplexity'}"
    elif base is None or not comparable:
        status = "PASS (no baseline)"
        if baseline is not None and not comparable:
            note = (
                f"`{model}`: the main baseline used a different model revision, "
                "framework sources or test parameters, so it was not compared."
            )
    else:
        delta = (cur - base) / base
        delta_cell = f"{delta * 100:+.2f}%"
        if delta > tolerance:
            status = "REGRESSION"
            regression = (
                f"{model} {test}: perplexity {cur:.4f} vs main {base:.4f} "
                f"({delta * 100:+.2f}% > {tolerance * 100:.1f}%)"
            )
        else:
            status = "PASS"
    cells = [
        model,
        test,
        f"{cur:.4f}" if cur is not None else "-",
        main_cell,
        delta_cell,
        samples,
        str(current.get("elapsed_seconds", "-")),
        status,
    ]
    return cells, note, regression


def cmd_report(args) -> int:
    results_dir = Path(args.results_dir)
    baseline_dir = Path(args.baseline_dir) if args.baseline_dir else None
    tolerance = args.tolerance
    rows, notes, regressions = [], [], []
    framework = None
    for model in args.model:
        current = _load_result(results_dir / model / "result.json")
        baseline = (
            _load_result(baseline_dir / model / "result.json") if baseline_dir else None
        )
        cells, note, regression = _report_row(model, current, baseline, tolerance)
        rows.append("| " + " | ".join(cells) + " |")
        if note:
            notes.append(f"- {note}")
        if regression:
            regressions.append(regression)
        if current and not framework:
            framework = current.get("framework_hash")

    lines = [
        "## GenAI Accuracy Results (HIP EP)",
        "",
        "| Model | Test | Perplexity | main | Delta | Samples | Time (s) | Status |",
        "|-------|------|-----------:|-----:|------:|--------:|---------:|--------|",
        *rows,
        "",
        "Lower perplexity is better; PRs fail above "
        f"+{tolerance * 100:.1f}% vs main."
        + (f" Framework `{framework[:8]}`." if framework else ""),
    ]
    if args.baseline_note:
        lines.append(f"Main baseline: {args.baseline_note}")
    if notes:
        lines += ["", *notes]

    summary = "\n".join(lines) + "\n"
    Path(args.summary_out).write_text(summary, encoding="utf-8")
    if regressions:
        Path(args.regressions_out).write_text(
            "\n".join(regressions) + "\n", encoding="utf-8"
        )
    _log(summary)
    return 0


def main() -> int:
    # Windows runners default stdout to the ANSI code page (cp1252); never let a
    # non-encodable character in model output or the summary abort the run.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)

    def add_common(p):
        p.add_argument("--package-dir", required=True, help="gpu-test-package root")
        p.add_argument(
            "--cache-root",
            required=True,
            help="Persistent dir for the framework copy, venv, HF cache and model link",
        )
        p.add_argument(
            "--models-root",
            default=_default_models_root(),
            help="Model store; a missing model is downloaded here (default: "
            "$GENAI_MODELS_ROOT, C:\\models on Windows)",
        )

    p_prepare = sub.add_parser("prepare", help="Sync framework, venv and models")
    p_prepare.add_argument(
        "--model",
        nargs="+",
        default=[DEFAULT_MODEL],
        choices=sorted(MODELS),
        help="Models to prepare (framework, venv and wheels are set up once)",
    )
    p_prepare.add_argument(
        "--staged-root",
        help="Root holding the OGA/VLM benchmark models ("
        + ", ".join(WORKSPACE_MODEL_DIRS)
        + "); models without a Hugging Face source are used from there in place",
    )
    add_common(p_prepare)
    p_prepare.set_defaults(func=cmd_prepare)

    p_run = sub.add_parser("run", help="Run the accuracy test")
    p_run.add_argument("--model", default=DEFAULT_MODEL, choices=sorted(MODELS))
    add_common(p_run)
    p_run.add_argument("--work-dir", required=True, help="Per-run scratch dir")
    p_run.add_argument("--results-dir", required=True, help="Per-run results dir")
    p_run.set_defaults(func=cmd_run)

    p_report = sub.add_parser("report", help="Compare against a main baseline")
    p_report.add_argument(
        "--model",
        nargs="+",
        required=True,
        choices=sorted(MODELS),
        help="Models to report, one table row each",
    )
    p_report.add_argument(
        "--results-dir", required=True, help="Holds <model>/result.json of this run"
    )
    p_report.add_argument(
        "--baseline-dir", help="Holds <model>/result.json of the main baseline"
    )
    p_report.add_argument(
        "--baseline-note", default="", help="Markdown baseline source"
    )
    p_report.add_argument(
        "--tolerance",
        type=float,
        default=0.02,
        help="Allowed relative perplexity increase (default 0.02)",
    )
    p_report.add_argument("--summary-out", required=True)
    p_report.add_argument("--regressions-out", required=True)
    p_report.set_defaults(func=cmd_report)

    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
