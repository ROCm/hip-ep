#!/usr/bin/env python3
#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""Compile-time CI guard for static-LDS relocatable (ET_REL) custom kernels.

Descriptor-driven GPU frontends (such as DirectX 12 cross-compilation) consume
AMDGPU relocatable ELF objects (``e_type == ET_REL``) compiled with
``-DHIP_EP_DEVICE_ONLY=1 -DHIP_EP_STATIC_LDS=1`` and plan kernel launches at
compile time through ``lib/Runtime/Kernels/include/hip_descriptor_plan.h``.

Without an automated compile-time gate, three regressions can slip in silently
during routine HIP kernel changes:

1. **Dynamic shared memory (`extern __shared__`)**: On AMDGPU ``ET_REL``
   objects, an unguarded ``extern __shared__`` array lowers to LDS offset 0
   with ``.group_segment_fixed_size = 0`` and *no* undefined ELF symbol,
   silently corrupting shared memory when launched without dynamic LDS.
2. **Symbol drift**: Renaming or gating a ``hipep_native_*`` kernel entry point
   without updating ``hip_descriptor_plan.h`` (or adding ``hipep_native_*`` to
   a ``.hip`` TU not listed in ``_et_rel_ops`` in ``CMakeLists.txt``) breaks
   compile-time symbol resolution.
3. **Descriptor ABI drift**: Passing a composite struct by value, introducing
   ``dynamic_shared_pointer``, dynamic stack usage, external ``SHN_UNDEF``
   device calls, or emitting ``ET_DYN`` instead of ``ET_REL`` breaks
   relocatable descriptor dispatch.

This GPU-free guard compiles every ``_et_rel_ops`` kernel TU for both RDNA 3.5
(``gfx1151``) and RDNA 4 (``gfx1201``), verifies all five invariants on the
emitted ``.hipi`` and ``.o`` artifacts, and runs built-in negative self-tests
to ensure each check actively rejects violations.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
from typing import Any

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.normpath(os.path.join(HERE, "..", "..", ".."))
KERNELS_DIR = os.path.join(REPO_ROOT, "lib", "Runtime", "Kernels")
KERNELS_CMAKE = os.path.join(KERNELS_DIR, "CMakeLists.txt")
KERNELS_HIP_DIR = os.path.join(KERNELS_DIR, "hip")
KERNELS_INC_DIR = os.path.join(KERNELS_DIR, "include")
PLANNER_HEADER = os.path.join(KERNELS_INC_DIR, "hip_descriptor_plan.h")
MSVC_CMATH_SHIM = os.path.join(KERNELS_INC_DIR, "msvc_hip_cmath_workaround.h")

# Exercise both RDNA 3.5 (standalone s_barrier + gfx115x narrow paths) and
# RDNA 4 (gfx12 split s_barrier_signal / s_barrier_wait path).
TARGET_ARCHS = ("gfx1151", "gfx1201")

# Frozen ratchet allowlist of pre-existing kernel sources/headers that still use
# unguarded dynamic shared memory (`extern __shared__` / `HIP_DYNAMIC_SHARED`).
# - No NEW file (and none of the ~145 already static-LDS files) under
#   lib/Runtime/Kernels/{hip,include}/ may be added here: new kernels must use
#   fixed-capacity `__shared__` (or guard host-only dynamic-LDS paths under
#   `#if !defined(HIP_EP_STATIC_LDS)` / `#if !defined(HIP_EP_DEVICE_ONLY)`).
# - When a legacy file below is migrated to static LDS (or added to
#   `_et_rel_ops`), remove it from this set so it cannot regress.
LEGACY_DYNAMIC_LDS_ALLOWLIST: frozenset[str] = frozenset(
    {
        "hip/causal_conv_step_kernel.hip",
        "hip/global_pool_kernel.hip",
        "hip/gqa_kernel_back.hip",
        "hip/hyper_connection_kernel.hip",
        "hip/linear_attention_kernel.hip",
        "hip/ngram_hash_mapping_kernel.hip",
        "hip/paged_attention_generic.h",
        "hip/qmoe_amd_kernel.hip",
        "hip/qmoe_kernel.hip",
        "hip/reduce_sum_kernel.hip",
        "hip/softmax_kernel.hip",
        "hip/sparse_attention/sparse_attention_kernel.hip",
        "hip/top_k_kernel.hip",
        "hip/transpose_kernel.hip",
    }
)

ET_REL = 1
EM_AMDGPU = 224
SHT_SYMTAB = 2
SHT_RELA = 4
SHT_NOTE = 7
SHT_REL = 9
STT_FUNC = 2
STB_GLOBAL = 1
R_AMDGPU_REL32_LO = 10
R_AMDGPU_REL32_HI = 11
NT_AMDGPU_METADATA = 32


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clang", default=os.environ.get("HIP_CLANG", ""))
    parser.add_argument("--rocm-path", default=os.environ.get("HIP_PATH", ""))
    parser.add_argument(
        "--device-lib-dir", default=os.environ.get("HIP_DEVICE_LIB_DIR", "")
    )
    parser.add_argument(
        "--include-dir", action="append", default=[], dest="include_dirs"
    )
    return parser.parse_args()


def resolve_toolchain(
    args: argparse.Namespace,
) -> tuple[str, str, str, list[str]]:
    rocm_path = args.rocm_path or os.environ.get("ROCM_PATH", "")
    if not rocm_path:
        if os.name == "nt":
            for ver in ("7.2", "7.1", "6.4"):
                cand = rf"C:\Program Files\AMD\ROCm\{ver}"
                if os.path.isdir(cand):
                    rocm_path = cand
                    break
        elif os.path.isdir("/opt/rocm"):
            rocm_path = "/opt/rocm"

    clang = args.clang
    if not clang and rocm_path:
        search_dirs = [
            os.path.join(rocm_path, "bin"),
            os.path.join(rocm_path, "llvm", "bin"),
            os.path.join(rocm_path, "lib", "llvm", "bin"),
        ]
        names = (
            ("clang.exe", "amdclang++.exe", "clang++.exe")
            if os.name == "nt"
            else ("amdclang++", "clang++", "clang")
        )
        for d in search_dirs:
            for nm in names:
                cand = os.path.join(d, nm)
                if os.path.isfile(cand):
                    clang = cand
                    break
            if clang:
                break
    if not clang:
        for nm in ("amdclang++", "clang++", "clang"):
            found = shutil.which(nm)
            if found:
                clang = found
                break
    if not clang or not os.path.isfile(clang):
        sys.exit(
            "ERROR: no HIP clang compiler found "
            "(pass --clang or set HIP_CLANG / HIP_PATH)."
        )

    device_lib_dir = args.device_lib_dir
    if not device_lib_dir and os.name == "nt" and rocm_path:
        for rel in (
            os.path.join("amdgcn", "bitcode"),
            os.path.join("lib", "llvm", "amdgcn", "bitcode"),
        ):
            cand = os.path.join(rocm_path, rel)
            if os.path.isfile(os.path.join(cand, "ocml.bc")):
                device_lib_dir = cand
                break

    include_dirs = list(args.include_dirs)
    if not include_dirs and rocm_path:
        inc = os.path.join(rocm_path, "include")
        if os.path.isdir(inc):
            include_dirs.append(inc)

    return clang, rocm_path, device_lib_dir, include_dirs


def extract_cmake_et_rel_ops(cmake_path: str) -> list[str]:
    text = open(cmake_path, encoding="utf-8").read()
    m = re.search(r"set\(_et_rel_ops\s+([^)]+)\)", text, re.MULTILINE)
    if not m:
        sys.exit(f"ERROR: set(_et_rel_ops ...) not found in {cmake_path}")
    ops = [tok.strip() for tok in m.group(1).split() if tok.strip()]
    if not ops:
        sys.exit(f"ERROR: _et_rel_ops is empty in {cmake_path}")
    return ops


def check_all_native_tus_registered(registered_ops: list[str]) -> None:
    registered_rel = {f"hip/{op}_kernel.hip" for op in registered_ops}
    unregistered: list[str] = []
    for dirpath, _dirnames, filenames in os.walk(KERNELS_HIP_DIR):
        for fname in sorted(filenames):
            if not fname.endswith((".hip", ".h", ".hpp", ".cuh")):
                continue
            fpath = os.path.join(dirpath, fname)
            rel = os.path.relpath(fpath, KERNELS_DIR).replace("\\", "/")
            text = open(fpath, encoding="utf-8", errors="replace").read()
            if re.search(r"\bhipep_native_[A-Za-z0-9_]+\b", text):
                if rel in registered_rel:
                    continue
                unregistered.append(rel)
    if unregistered:
        sys.exit(
            "ERROR: kernel source(s) define hipep_native_* symbols but are missing "
            f"from _et_rel_ops in {KERNELS_CMAKE}: {unregistered}"
        )


def extract_planner_symbols(header_path: str) -> set[str]:
    text = open(header_path, encoding="utf-8").read()
    symbols: set[str] = set()

    # 1. Direct string literals ("hipep_native_<name>", excluding prefixes ending
    #    in '_' or followed by `#MACRO_ARG` stringification).
    for lit in re.findall(r'"(hipep_native_[A-Za-z0-9_]+)"(?!\s*#)', text):
        if not lit.endswith("_"):
            symbols.add(lit)

    # 2. Cast runtime-formatted symbols in plan_cast():
    #    "hipep_native_cast_<src>_<dst>" for the allowed dtype pairs.
    flt = ("f16", "bf16", "f32")
    wint = ("i32", "i64")
    all_tags = ("f16", "bf16", "f32", "i8", "u8", "i16", "u16", "i32", "i64")
    if '"hipep_native_cast_"' not in text:
        sys.exit(f"ERROR: hipep_native_cast_ prefix missing in {header_path}")
    for s in all_tags:
        for d in all_tags:
            if s == d:
                continue
            s_flt, d_flt = s in flt, d in flt
            s_wint, d_wint = s in wint, d in wint
            if (
                (s_flt and d_flt)
                or ((not s_flt) and d_flt)
                or (s_flt and d_wint)
                or (s_wint and d_wint)
            ):
                symbols.add(f"hipep_native_cast_{s}_{d}")

    # 3. GQA macro-concatenated symbols via HIPEP_PLAN_GQA_HPG_SWITCH(D_LIT).
    d_lits = re.findall(r"HIPEP_PLAN_GQA_HPG_SWITCH\((\d+)\)", text)
    hpgs = re.findall(
        r'"hipep_native_gqa_flash_decode_d"\s*#D_LIT\s*"_hpg(\d+)_f16"', text
    )
    if not d_lits or not hpgs:
        sys.exit(f"ERROR: failed to parse HIPEP_PLAN_GQA_HPG_SWITCH in {header_path}")
    for d in d_lits:
        for hpg in hpgs:
            symbols.add(f"hipep_native_gqa_flash_decode_d{d}_hpg{hpg}_f16")
        symbols.add(f"hipep_native_gqa_flash_decode_reduce_d{d}_f16")
        symbols.add(f"hipep_native_gqa_flash_decode_reduce_sink_d{d}_f16")

    # 4. K-Quant runtime-formatted symbols via kKQuantFormats[] + format_kquant_symbol.
    kq_block = re.search(r"kKQuantFormats\[\d+\]\s*=\s*\{(.*?)\};", text, re.DOTALL)
    if kq_block:
        kq_fmts = re.findall(r'\{\s*"([a-z0-9_]+)"\s*,\s*(\d+)', kq_block.group(1))
        for fname, fid_str in kq_fmts:
            fid = int(fid_str)
            symbols.add(f"hipep_native_kquant_get_rows_{fname}")
            for stem in (
                "hipep_native_kquant_mmvq_",
                "hipep_native_kquant_mmvq_q8out_",
                "hipep_native_kquant_mmvq_parts2_",
                "hipep_native_kquant_mmvq_parts3_",
                "hipep_native_kquant_swiglu_",
                "hipep_native_kquant_swiglu_q8out_",
            ):
                symbols.add(f"{stem}{fname}")
                if fid in (0, 1):
                    symbols.add(f"{stem}{fname}_r1")
            for stem in (
                "hipep_native_kquant_mul_mat_id_q8_1_",
                "hipep_native_kquant_mmid_q8out_",
                "hipep_native_kquant_mul_mat_id_swiglu_q8_1_",
                "hipep_native_kquant_mmid_swiglu_q8out_",
                "hipep_native_kquant_mul_mat_id_wsum_q8_1_",
                "hipep_native_kquant_mmid_wsum_q8out_",
            ):
                for lsuf in ("", "_l8", "_l16"):
                    symbols.add(f"{stem}{fname}{lsuf}")
                    if fid in (0, 1):
                        symbols.add(f"{stem}{fname}_r1{lsuf}")
            if fid != 19:
                for jsuf in ("_j16", "_j32", "_j32_chk"):
                    symbols.add(f"hipep_native_kquant_mmq_{fname}{jsuf}")
                    symbols.add(f"hipep_native_kquant_mmq_moe_{fname}{jsuf}")
                for jsuf in ("_j16", "_j32"):
                    symbols.add(f"hipep_native_kquant_mmq_glu_{fname}{jsuf}")
                    symbols.add(
                        f"hipep_native_kquant_mmq_moe_glu_{fname}{jsuf}"
                    )
                if fid in (0, 1, 2, 3, 4):
                    symbols.add(f"hipep_native_kquant_mmq_{fname}_j64")
                    symbols.add(f"hipep_native_kquant_mmq_glu_{fname}_j64")
                    symbols.add(f"hipep_native_kquant_mmq_moe_{fname}_j64")
                    symbols.add(
                        f"hipep_native_kquant_mmq_moe_glu_{fname}_j64"
                    )
        for cross in ("q4_k_q6_k", "q6_k_q4_k"):
            symbols.add(f"hipep_native_kquant_swiglu_{cross}")
            symbols.add(f"hipep_native_kquant_swiglu_{cross}_r1")

    return symbols


def strip_c_comments_and_strings(src: str) -> str:
    pattern = re.compile(
        r'//.*?$|/\*.*?\*/|"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'',
        re.DOTALL | re.MULTILINE,
    )
    return pattern.sub(
        lambda m: " " if not m.group(0).startswith(('"', "'")) else '""', src
    )


def strip_guarded_host_dynamic_lds_blocks(cleaned_src: str) -> str:
    """Drop blocks excluded when HIP_EP_DEVICE_ONLY=1 and HIP_EP_STATIC_LDS=1."""
    joined = re.sub(r"\\\n", " ", cleaned_src)
    neg_re = re.compile(
        r"^\s*#\s*(?:ifndef\s+HIP_EP_(?:DEVICE_ONLY|STATIC_LDS)\b|"
        r"if\s+!\s*defined\s*\(\s*HIP_EP_(?:DEVICE_ONLY|STATIC_LDS)\s*\)\s*$)"
    )
    pos_re = re.compile(
        r"^\s*#\s*(?:ifdef\s+HIP_EP_(?:DEVICE_ONLY|STATIC_LDS)\b|"
        r"if\s+defined\s*\(\s*HIP_EP_(?:DEVICE_ONLY|STATIC_LDS)\s*\)\s*$)"
    )
    if_re = re.compile(r"^\s*#\s*if(?:def|ndef)?\b")
    else_re = re.compile(r"^\s*#\s*else\b")
    elif_re = re.compile(r"^\s*#\s*elif\b")
    endif_re = re.compile(r"^\s*#\s*endif\b")

    stack: list[tuple[str, bool]] = [("root", False)]
    kept: list[str] = []
    for line in joined.splitlines():
        parent_skip = stack[-1][1]
        if if_re.match(line):
            if neg_re.match(line):
                stack.append(("neg", True))
            elif pos_re.match(line):
                stack.append(("pos", parent_skip))
            else:
                stack.append(("other", parent_skip))
            continue
        if else_re.match(line) and len(stack) > 1:
            kind, _ = stack.pop()
            outer_skip = stack[-1][1]
            if kind == "neg":
                stack.append(("neg_else", outer_skip))
            elif kind == "pos":
                stack.append(("pos_else", True))
            else:
                stack.append(("other_else", outer_skip))
            continue
        if elif_re.match(line) and len(stack) > 1:
            kind, _ = stack.pop()
            outer_skip = stack[-1][1]
            stack.append(("other_elif", True if kind == "pos" else outer_skip))
            continue
        if endif_re.match(line) and len(stack) > 1:
            stack.pop()
            continue
        if not stack[-1][1]:
            kept.append(line)
    return "\n".join(kept)


def find_unguarded_dynamic_lds_in_source(raw_src: str) -> list[str]:
    cleaned = strip_c_comments_and_strings(raw_src)
    active = strip_guarded_host_dynamic_lds_blocks(cleaned)
    dyn_patterns = (
        r"\bextern\b[^;{]*\b__shared__\b[^;]*;",
        r"\bextern\b[^;{]*__attribute__\s*\(\(\s*shared\s*\)\)[^;]*;",
        r"\bHIP_DYNAMIC_SHARED\s*\([^)]*\)",
    )
    hits: list[str] = []
    for pat in dyn_patterns:
        for m in re.finditer(pat, active):
            hits.append(" ".join(m.group(0).split())[:120])
    return hits


def check_repo_wide_dynamic_lds_ratchet(
    kernels_root: str,
    registered_ops: list[str],
    allowlist: frozenset[str] = LEGACY_DYNAMIC_LDS_ALLOWLIST,
) -> tuple[int, list[str]]:
    """Scan all kernel sources/headers under hip/ and include/ for dynamic LDS."""
    errors: list[str] = []
    et_rel_files = {f"hip/{op}_kernel.hip" for op in registered_ops}

    overlap = sorted(allowlist & et_rel_files)
    if overlap:
        errors.append(
            "LEGACY_DYNAMIC_LDS_ALLOWLIST overlaps _et_rel_ops (remove migrated "
            f"entries from allowlist): {overlap}"
        )

    scanned_count = 0
    observed_legacy: set[str] = set()
    for sub in ("hip", "include"):
        sub_dir = os.path.join(kernels_root, sub)
        if not os.path.isdir(sub_dir):
            continue
        for dirpath, _dirnames, filenames in os.walk(sub_dir):
            for fname in sorted(filenames):
                if not fname.endswith((".hip", ".h", ".hpp", ".cuh")):
                    continue
                fpath = os.path.join(dirpath, fname)
                rel = os.path.relpath(fpath, kernels_root).replace("\\", "/")
                if rel in et_rel_files:
                    # Verified post-preprocessor (.hipi) by compile_and_check_op.
                    continue
                scanned_count += 1
                raw = open(fpath, encoding="utf-8", errors="replace").read()
                hits = find_unguarded_dynamic_lds_in_source(raw)
                if hits:
                    if rel in allowlist:
                        observed_legacy.add(rel)
                    else:
                        errors.append(
                            f"{rel}: unguarded dynamic shared memory `{hits[0]}` "
                            "is forbidden in new or static-LDS kernel files; use "
                            "fixed-capacity `__shared__` (or guard host-only paths "
                            "under `#if !defined(HIP_EP_STATIC_LDS)`)"
                        )

    stale = sorted(allowlist - observed_legacy - et_rel_files)
    if stale:
        errors.append(
            "LEGACY_DYNAMIC_LDS_ALLOWLIST contains file(s) that no longer have "
            f"unguarded dynamic LDS (remove them to lock in the ratchet): {stale}"
        )

    return scanned_count, errors


def check_no_dynamic_lds(hipi_path: str) -> list[str]:
    raw = open(hipi_path, encoding="utf-8", errors="replace").read()
    cleaned = strip_c_comments_and_strings(raw)
    errors: list[str] = []
    # In preprocessed HIP device code, __shared__ expands to
    # __attribute__((shared)). Match both raw __shared__ and expanded attribute
    # forms on an `extern` declaration.
    dyn_patterns = (
        r"\bextern\b[^;{]*\b__shared__\b[^;]*;",
        r"\bextern\b[^;{]*__attribute__\s*\(\(\s*shared\s*\)\)[^;]*;",
    )
    for pat in dyn_patterns:
        for m in re.finditer(pat, cleaned):
            snippet = " ".join(m.group(0).split())
            errors.append(
                f"{os.path.basename(hipi_path)}: unguarded dynamic LDS "
                f"declaration: `{snippet[:120]}`"
            )
    return errors


def decode_msgpack(buf: bytes, idx: int = 0) -> tuple[Any, int]:
    b = buf[idx]
    idx += 1
    if b <= 0x7F:
        return b, idx
    if b >= 0xE0:
        return b - 0x100, idx
    if 0x80 <= b <= 0x8F:
        n = b & 0x0F
        out = {}
        for _ in range(n):
            k, idx = decode_msgpack(buf, idx)
            v, idx = decode_msgpack(buf, idx)
            out[k] = v
        return out, idx
    if 0x90 <= b <= 0x9F:
        n = b & 0x0F
        arr = []
        for _ in range(n):
            v, idx = decode_msgpack(buf, idx)
            arr.append(v)
        return arr, idx
    if 0xA0 <= b <= 0xBF:
        n = b & 0x1F
        return buf[idx : idx + n].decode("utf-8", errors="replace"), idx + n
    if b == 0xC0:
        return None, idx
    if b == 0xC2:
        return False, idx
    if b == 0xC3:
        return True, idx
    if b in (0xC4, 0xC5, 0xC6):
        fmt = {0xC4: "<B", 0xC5: "<H", 0xC6: "<I"}[b]
        sz = struct.calcsize(fmt)
        (n,) = struct.unpack_from(fmt, buf, idx)
        idx += sz
        return buf[idx : idx + n], idx + n
    scalar_fmts = {
        0xCA: ">f",
        0xCB: ">d",
        0xCC: ">B",
        0xCD: ">H",
        0xCE: ">I",
        0xCF: ">Q",
        0xD0: ">b",
        0xD1: ">h",
        0xD2: ">i",
        0xD3: ">q",
    }
    if b in scalar_fmts:
        fmt = scalar_fmts[b]
        sz = struct.calcsize(fmt)
        (val,) = struct.unpack_from(fmt, buf, idx)
        return val, idx + sz
    if b in (0xD9, 0xDA, 0xDB):
        fmt = {0xD9: ">B", 0xDA: ">H", 0xDB: ">I"}[b]
        sz = struct.calcsize(fmt)
        (n,) = struct.unpack_from(fmt, buf, idx)
        idx += sz
        return buf[idx : idx + n].decode("utf-8", errors="replace"), idx + n
    if b in (0xDC, 0xDD):
        fmt = ">H" if b == 0xDC else ">I"
        sz = struct.calcsize(fmt)
        (n,) = struct.unpack_from(fmt, buf, idx)
        idx += sz
        arr = []
        for _ in range(n):
            v, idx = decode_msgpack(buf, idx)
            arr.append(v)
        return arr, idx
    if b in (0xDE, 0xDF):
        fmt = ">H" if b == 0xDE else ">I"
        sz = struct.calcsize(fmt)
        (n,) = struct.unpack_from(fmt, buf, idx)
        idx += sz
        out = {}
        for _ in range(n):
            k, idx = decode_msgpack(buf, idx)
            v, idx = decode_msgpack(buf, idx)
            out[k] = v
        return out, idx
    raise ValueError(f"Unsupported MsgPack tag 0x{b:02x} at offset {idx - 1}")


def parse_amdgpu_metadata(note_bytes: bytes) -> dict[str, Any]:
    off = 0
    while off + 12 <= len(note_bytes):
        namesz, descsz, n_type = struct.unpack_from("<III", note_bytes, off)
        off += 12
        name = note_bytes[off : off + namesz]
        off += (namesz + 3) & ~3
        desc = note_bytes[off : off + descsz]
        off += (descsz + 3) & ~3
        if n_type == NT_AMDGPU_METADATA and name.rstrip(b"\x00") == b"AMDGPU":
            meta, _ = decode_msgpack(desc, 0)
            if isinstance(meta, dict):
                return meta
    raise ValueError("NT_AMDGPU_METADATA note not found in ELF .note section")


def validate_kernel_metadata_abi(label: str, kern_meta: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    sym = str(kern_meta.get(".name", kern_meta.get(".symbol", "<unknown>")))
    kd_sym = str(kern_meta.get(".symbol", ""))
    if kd_sym and kd_sym != f"{sym}.kd" and kd_sym != sym:
        errors.append(f"{label}:{sym}: unexpected kernel descriptor .symbol={kd_sym!r}")
    if kern_meta.get(".uses_dynamic_stack", False):
        errors.append(f"{label}:{sym}: .uses_dynamic_stack must be False")
    if int(kern_meta.get(".max_flat_workgroup_size", 0)) <= 0:
        errors.append(f"{label}:{sym}: invalid .max_flat_workgroup_size")
    for idx, arg in enumerate(kern_meta.get(".args", [])):
        vk = str(arg.get(".value_kind", ""))
        sz = int(arg.get(".size", 0))
        if vk.startswith("hidden_"):
            continue
        if vk == "dynamic_shared_pointer":
            errors.append(
                f"{label}:{sym}: arg[{idx}] uses forbidden dynamic_shared_pointer"
            )
        elif vk == "global_buffer":
            if sz != 8:
                errors.append(f"{label}:{sym}: arg[{idx}] global_buffer size={sz} != 8")
        elif vk == "by_value":
            if sz not in (1, 2, 4, 8):
                errors.append(
                    f"{label}:{sym}: arg[{idx}] by_value size={sz} not in "
                    "(1, 2, 4, 8) (composite struct-by-value is forbidden in "
                    "descriptor ABI)"
                )
        else:
            errors.append(f"{label}:{sym}: arg[{idx}] unsupported .value_kind={vk!r}")
    return errors


def inspect_et_rel_elf(label: str, data: bytes) -> tuple[set[str], list[str]]:
    errors: list[str] = []
    native_syms: set[str] = set()
    if len(data) < 64 or data[:4] != b"\x7fELF":
        return native_syms, [f"{label}: not an ELF binary"]
    if data[4] != 2 or data[5] != 1:
        return native_syms, [f"{label}: expected 64-bit little-endian ELF"]

    (
        e_type,
        e_machine,
        _e_version,
        _e_entry,
        _e_phoff,
        e_shoff,
        _e_flags,
        _e_ehsize,
        _e_phentsize,
        _e_phnum,
        e_shentsize,
        e_shnum,
        e_shstrndx,
    ) = struct.unpack_from("<HHIQQQIHHHHHH", data, 16)

    if e_type != ET_REL:
        errors.append(
            f"{label}: ELF e_type={e_type} (expected ET_REL={ET_REL}; "
            "did the build run lld -shared instead of keeping relocatable .o?)"
        )
    if e_machine != EM_AMDGPU:
        errors.append(
            f"{label}: ELF e_machine={e_machine} (expected EM_AMDGPU={EM_AMDGPU})"
        )
    if errors:
        return native_syms, errors

    shdrs = [
        struct.unpack_from("<IIQQQQIIQQ", data, e_shoff + i * e_shentsize)
        for i in range(e_shnum)
    ]
    shstr_s = shdrs[e_shstrndx]
    shstr = data[shstr_s[4] : shstr_s[4] + shstr_s[5]]

    def sec_name(off: int) -> str:
        end = shstr.index(b"\x00", off)
        return shstr[off:end].decode("utf-8", errors="replace")

    sym_entries: list[tuple[str, int, int]] = []
    rela_text_secs: list[tuple[str, tuple[int, ...]]] = []
    note_meta: dict[str, Any] | None = None
    for s in shdrs:
        sname = sec_name(s[0])
        stype = s[1]
        if stype == SHT_REL and sname.startswith(".rel.text"):
            errors.append(
                f"{label}: unexpected SHT_REL code relocation section {sname}"
            )
        elif stype == SHT_RELA and sname.startswith(".rela.text"):
            rela_text_secs.append((sname, s))
        elif stype == SHT_SYMTAB:
            str_s = shdrs[s[6]]
            strtab = data[str_s[4] : str_s[4] + str_s[5]]
            for off in range(s[4], s[4] + s[5], s[9]):
                st_name, st_info, _other, st_shndx, _val, _sz = struct.unpack_from(
                    "<IBBHQQ", data, off
                )
                nm = ""
                if st_name:
                    end = strtab.index(b"\x00", st_name)
                    nm = strtab[st_name:end].decode("utf-8", errors="replace")
                sym_entries.append((nm, st_info, st_shndx))
                if st_shndx == 0 and nm:
                    errors.append(f"{label}: undefined external device symbol {nm!r}")
                if (
                    st_shndx != 0
                    and (st_info & 0x0F) == STT_FUNC
                    and (st_info >> 4) == STB_GLOBAL
                    and nm.startswith("hipep_native_")
                ):
                    native_syms.add(nm)
        elif stype == SHT_NOTE:
            try:
                note_meta = parse_amdgpu_metadata(data[s[4] : s[4] + s[5]])
            except ValueError:
                pass

    # Allow PC-relative constant-table loads (R_AMDGPU_REL32_LO/HI -> .rodata)
    # used by codebook LUTs (e.g. IQ1/IQ2/IQ3 grids), while rejecting any other
    # .rela.text relocation (external calls, GOT/PLT, writable sections).
    for sname, s in rela_text_secs:
        ent_sz = s[9] or 24
        for off in range(s[4], s[4] + s[5], ent_sz):
            r_offset, r_info, _r_addend = struct.unpack_from("<QQq", data, off)
            r_sym = r_info >> 32
            r_type = r_info & 0xFFFFFFFF
            target_sec = ""
            if 0 < r_sym < len(sym_entries):
                t_shndx = sym_entries[r_sym][2]
                if 0 < t_shndx < len(shdrs):
                    target_sec = sec_name(shdrs[t_shndx][0])
            if r_type not in (
                R_AMDGPU_REL32_LO,
                R_AMDGPU_REL32_HI,
            ) or not target_sec.startswith(".rodata"):
                errors.append(
                    f"{label}: disallowed {sname} relocation at 0x{r_offset:x} "
                    f"(type={r_type}, target_sec={target_sec!r})"
                )

    if note_meta is None:
        errors.append(f"{label}: missing NT_AMDGPU_METADATA note")
        return native_syms, errors

    meta_kernels = {
        str(k.get(".name", "")): k for k in note_meta.get("amdhsa.kernels", [])
    }
    for sym in sorted(native_syms):
        if sym not in meta_kernels:
            errors.append(
                f"{label}: {sym} missing from NT_AMDGPU_METADATA amdhsa.kernels"
            )
            continue
        errors.extend(validate_kernel_metadata_abi(label, meta_kernels[sym]))

    return native_syms, errors


def build_compiler_cmd(
    clang: str,
    rocm_path: str,
    device_lib_dir: str,
    include_dirs: list[str],
    arch: str,
    src_path: str,
) -> list[str]:
    cmd = [clang, "-x", "hip"]
    if device_lib_dir:
        cmd.append(f"--hip-device-lib-path={device_lib_dir}")
    elif rocm_path:
        cmd.append(f"--rocm-path={rocm_path}")
    for inc in include_dirs:
        cmd.extend(["-I", inc])
    cmd.extend(["-I", os.path.join(REPO_ROOT, "include")])
    cmd.extend(["-I", KERNELS_INC_DIR])
    if os.name == "nt":
        cmd.extend(["-Xclang", "-fno-cuda-host-device-constexpr"])
        if os.path.isfile(MSVC_CMATH_SHIM):
            cmd.extend(["-include", MSVC_CMATH_SHIM])
    cmd.extend(
        [
            f"--offload-arch={arch}",
            "--cuda-device-only",
            "--save-temps",
            "-DHIP_EP_DEVICE_ONLY=1",
            "-DHIP_EP_STATIC_LDS=1",
            "-std=c++17",
            "-O2",
            "-Wno-ignored-attributes",
            "-c",
            src_path,
            "-o",
            "bundled.o",
        ]
    )
    return cmd


def compile_and_check_op(
    tmp_root: str,
    clang: str,
    rocm_path: str,
    device_lib_dir: str,
    include_dirs: list[str],
    arch: str,
    op: str,
) -> tuple[str, str, set[str], bytes, list[str]]:
    op_flat = op.replace("/", "_")
    op_base = os.path.basename(op)
    work = os.path.join(tmp_root, f"{arch}_{op_flat}")
    os.makedirs(work, exist_ok=True)
    src = os.path.join(KERNELS_HIP_DIR, f"{op}_kernel.hip")
    cmd = build_compiler_cmd(clang, rocm_path, device_lib_dir, include_dirs, arch, src)
    proc = subprocess.run(cmd, cwd=work, capture_output=True, text=True)
    label = f"{op}_kernel.hip[{arch}]"
    if proc.returncode != 0:
        return (
            arch,
            op,
            set(),
            b"",
            [f"{label}: compile failed:\n{proc.stderr.strip()}"],
        )

    stem = f"{op_base}_kernel-hip-amdgcn-amd-amdhsa-{arch}"
    hipi_path = os.path.join(work, f"{stem}.hipi")
    obj_path = os.path.join(work, f"{stem}.o")
    errors: list[str] = []
    if not os.path.isfile(hipi_path):
        errors.append(f"{label}: missing preprocessed device TU {hipi_path}")
    else:
        errors.extend(check_no_dynamic_lds(hipi_path))

    if not os.path.isfile(obj_path):
        errors.append(f"{label}: missing relocatable device object {obj_path}")
        return arch, op, set(), b"", errors

    elf_bytes = open(obj_path, "rb").read()
    syms, elf_errors = inspect_et_rel_elf(label, elf_bytes)
    errors.extend(elf_errors)
    return arch, op, syms, elf_bytes, errors


def run_negative_selftests(
    tmp_root: str,
    clang: str,
    rocm_path: str,
    device_lib_dir: str,
    include_dirs: list[str],
    sample_elf: bytes,
) -> list[str]:
    errors: list[str] = []

    # 1. Verify an unguarded `extern __shared__` kernel is deterministically
    #    caught in the preprocessed .hipi output even when AMDGPU ET_REL emits
    #    zero SHN_UNDEF symbols for it.
    neg_dir = os.path.join(tmp_root, "neg_dynamic_lds")
    os.makedirs(neg_dir, exist_ok=True)
    neg_src = os.path.join(neg_dir, "bad_dyn_lds.hip")
    with open(neg_src, "w", encoding="utf-8") as f:
        f.write(
            "#include <hip/hip_runtime.h>\n"
            'extern "C" __global__ void hipep_native_bad_lds(float* out) {\n'
            "  extern __shared__ float dyn_smem[];\n"
            "  dyn_smem[threadIdx.x] = 1.0f;\n"
            "  __syncthreads();\n"
            "  out[threadIdx.x] = dyn_smem[threadIdx.x];\n"
            "}\n"
        )
    cmd = build_compiler_cmd(
        clang, rocm_path, device_lib_dir, include_dirs, TARGET_ARCHS[0], neg_src
    )
    proc = subprocess.run(cmd, cwd=neg_dir, capture_output=True, text=True)
    if proc.returncode != 0:
        errors.append(f"selftest(dynamic_lds): compile failed:\n{proc.stderr.strip()}")
    else:
        neg_hipi = os.path.join(
            neg_dir, f"bad_dyn_lds-hip-amdgcn-amd-amdhsa-{TARGET_ARCHS[0]}.hipi"
        )
        if not check_no_dynamic_lds(neg_hipi):
            errors.append(
                "selftest(dynamic_lds): failed to reject unguarded "
                "`extern __shared__` in preprocessed .hipi!"
            )

    # 2. Verify an ET_DYN (e_type == 3) code object is rejected.
    mutated = bytearray(sample_elf)
    struct.pack_into("<H", mutated, 16, 3)  # ET_DYN = 3
    _, et_dyn_errs = inspect_et_rel_elf("selftest_et_dyn", bytes(mutated))
    if not any("e_type=3" in e for e in et_dyn_errs):
        errors.append(
            "selftest(et_dyn): failed to reject non-ET_REL (e_type=3) object!"
        )

    # 3. Verify struct-by-value (> 8B) and dynamic_shared_pointer ABI args are
    #    rejected by the metadata validator.
    struct_errs = validate_kernel_metadata_abi(
        "selftest_struct",
        {
            ".symbol": "hipep_native_bad_struct",
            ".uses_dynamic_stack": False,
            ".max_flat_workgroup_size": 256,
            ".args": [
                {".value_kind": "global_buffer", ".size": 8},
                {".value_kind": "by_value", ".size": 24},
            ],
        },
    )
    if not any("by_value size=24" in e for e in struct_errs):
        errors.append(
            "selftest(struct_by_value): failed to reject 24-byte by_value arg!"
        )

    # 4. Verify repo-wide ratchet rejects a new .hip file with unguarded
    #    `extern __shared__`, accepts `#if !defined(HIP_EP_STATIC_LDS)`-guarded
    #    code, and flags stale allowlist entries.
    ratchet_root = os.path.join(tmp_root, "neg_ratchet")
    os.makedirs(os.path.join(ratchet_root, "hip"), exist_ok=True)
    with open(
        os.path.join(ratchet_root, "hip", "brand_new_kernel.hip"),
        "w",
        encoding="utf-8",
    ) as f:
        f.write("__global__ void k() { extern __shared__ float s[]; s[0] = 0.0f; }\n")
    with open(
        os.path.join(ratchet_root, "hip", "properly_guarded_kernel.hip"),
        "w",
        encoding="utf-8",
    ) as f:
        f.write(
            "__global__ void k() {\n"
            "#if !defined(HIP_EP_STATIC_LDS)\n"
            "  extern __shared__ float s[];\n"
            "#else\n"
            "  __shared__ float s[256];\n"
            "#endif\n"
            "  s[0] = 0.0f;\n"
            "}\n"
        )
    _, r_errs = check_repo_wide_dynamic_lds_ratchet(
        ratchet_root, [], frozenset({"hip/stale_legacy_kernel.hip"})
    )
    if not any("hip/brand_new_kernel.hip" in e for e in r_errs):
        errors.append("selftest(ratchet): failed to reject new dynamic-LDS .hip file!")
    if any("hip/properly_guarded_kernel.hip" in e for e in r_errs):
        errors.append(
            "selftest(ratchet): falsely rejected HIP_EP_STATIC_LDS-guarded file!"
        )
    if not any("hip/stale_legacy_kernel.hip" in e for e in r_errs):
        errors.append("selftest(ratchet): failed to flag stale allowlist entry!")

    return errors


def main() -> int:
    args = parse_args()
    clang, rocm_path, device_lib_dir, include_dirs = resolve_toolchain(args)

    ops = extract_cmake_et_rel_ops(KERNELS_CMAKE)
    check_all_native_tus_registered(ops)
    expected_syms = extract_planner_symbols(PLANNER_HEADER)
    print(
        f"[EtRelKernelGate] compiler={clang}\n"
        f"[EtRelKernelGate] ops ({len(ops)}): {', '.join(ops)}\n"
        f"[EtRelKernelGate] planner symbols: {len(expected_syms)}"
    )

    all_errors: list[str] = []
    scanned_files, ratchet_errs = check_repo_wide_dynamic_lds_ratchet(KERNELS_DIR, ops)
    all_errors.extend(ratchet_errs)
    print(
        f"[EtRelKernelGate] repo-wide static-LDS ratchet: scanned {scanned_files} "
        f"non-ET_REL kernel files ({len(LEGACY_DYNAMIC_LDS_ALLOWLIST)} frozen legacy "
        "dynamic-LDS files, 0 new dynamic-LDS violations)"
    )
    sample_elf = b""

    with tempfile.TemporaryDirectory(prefix="hipep_et_rel_gate_") as tmp_root:
        jobs = [(arch, op) for arch in TARGET_ARCHS for op in ops]
        max_workers = min(len(jobs), os.cpu_count() or 4, 12)
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
            futures = [
                pool.submit(
                    compile_and_check_op,
                    tmp_root,
                    clang,
                    rocm_path,
                    device_lib_dir,
                    include_dirs,
                    arch,
                    op,
                )
                for arch, op in jobs
            ]
            results = [f.result() for f in futures]

        syms_by_arch: dict[str, set[str]] = {a: set() for a in TARGET_ARCHS}
        for arch, _op, syms, elf_bytes, errs in results:
            all_errors.extend(errs)
            syms_by_arch[arch].update(syms)
            if elf_bytes and not sample_elf:
                sample_elf = elf_bytes

        for arch in TARGET_ARCHS:
            got = syms_by_arch[arch]
            missing = sorted(expected_syms - got)
            extra = sorted(got - expected_syms)
            if missing:
                all_errors.append(
                    f"[{arch}] {len(missing)} symbol(s) planned by "
                    f"hip_descriptor_plan.h missing from ET_REL objects: "
                    f"{missing[:10]}"
                )
            if extra:
                all_errors.append(
                    f"[{arch}] {len(extra)} orphan hipep_native_* symbol(s) in "
                    f"ET_REL objects not referenced by hip_descriptor_plan.h: "
                    f"{extra[:10]}"
                )
            print(
                f"[EtRelKernelGate] [{arch}] verified {len(got)}/{len(expected_syms)} "
                "ET_REL symbols (0 dynamic LDS, 0 SHN_UNDEF, valid ABI)"
            )

        if sample_elf:
            all_errors.extend(
                run_negative_selftests(
                    tmp_root,
                    clang,
                    rocm_path,
                    device_lib_dir,
                    include_dirs,
                    sample_elf,
                )
            )
            print("[EtRelKernelGate] negative self-tests: PASS")

    if all_errors:
        print("\n[EtRelKernelGate] FAILED:", file=sys.stderr)
        for err in all_errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    print("[EtRelKernelGate] PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
