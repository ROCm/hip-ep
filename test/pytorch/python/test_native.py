#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""GPU-free checks of the ctypes binding against a fake native library."""

import ctypes
import gc
import sys
import types

import pytest
import torch

from pytorch_hip import HipepError, HipepUnsupportedError, _native


class _FakeLibrary:
    """Implements the hipep_pytorch calls Executable makes."""

    HANDLE = 0x1234

    def __init__(self, compile_status=0, desc_status=0, dtype=1):
        self.compile_status = compile_status
        self.desc_status = desc_status
        self.dtype = dtype
        self.released = []
        self._sizes = (ctypes.c_int64 * 2)(2, 3)
        self._strides = (ctypes.c_int64 * 2)(3, 1)

    def hipep_pytorch_compile_mlir(
        self, data, size, blobs, blob_count, device, options_json, out
    ):
        assert size == len(data)
        assert options_json is None
        out._obj.value = self.HANDLE
        return self.compile_status

    def hipep_pytorch_get_output_desc(self, handle, index, out):
        desc = out._obj
        desc.dtype = self.dtype
        desc.rank = 2
        desc.sizes = self._sizes
        desc.strides = self._strides
        return self.desc_status

    def hipep_pytorch_release_graph(self, handle):
        self.released.append(handle.value)

    def hipep_pytorch_last_error(self):
        return b"aten.foo is not lowered"


def test_executable_reads_output_descriptors_and_releases():
    library = _FakeLibrary()
    executable = _native.Executable(library, 0, _native.ImportedGraph(b"module {}"), 1)
    assert executable.outputs == [(torch.float32, (2, 3), (3, 1))]
    del executable
    gc.collect()
    assert library.released == [_FakeLibrary.HANDLE]


@pytest.mark.parametrize(
    "kwargs, error, message",
    [
        ({"compile_status": 1}, HipepUnsupportedError, "aten.foo is not lowered"),
        ({"compile_status": 3}, HipepError, "compilation failed"),
        ({"desc_status": 2}, HipepError, "output descriptor"),
        ({"dtype": 99}, HipepError, "unknown dtype 99"),
    ],
)
def test_executable_maps_native_failures(kwargs, error, message):
    library = _FakeLibrary(**kwargs)
    with pytest.raises(error, match=message) as raised:
        _native.Executable(library, 0, _native.ImportedGraph(b"module {}"), 1)
    if error is HipepError:
        assert not isinstance(raised.value, HipepUnsupportedError)
    # An executable that failed after compiling is released immediately.
    assert library.released == ([] if "compile_status" in kwargs else [library.HANDLE])


def test_keep_whole_ops_come_from_the_library_capabilities():
    class Library:
        def __init__(self, document):
            self.hipep_pytorch_capabilities_json = lambda: document

    ops = _native.keep_whole_ops(
        Library(b'{"schema": 3, "keep_whole": ["aten.a", "aten.b"]}')
    )
    assert ops == ("aten.a", "aten.b")
    for document in (b'{"schema": 3}', b"not json", b"[]"):
        with pytest.raises(HipepError, match="keep_whole"):
            _native.keep_whole_ops(Library(document))


def test_built_library_keeps_attention_and_norms_whole():
    try:
        library = _native.configured_library()
    except HipepError as error:
        pytest.skip(str(error))
    assert {
        "aten.scaled_dot_product_attention",
        "aten.native_layer_norm",
        "aten.native_group_norm",
    } <= set(_native.keep_whole_ops(library))


def test_override_library_must_exist(monkeypatch, tmp_path):
    missing = tmp_path / "missing" / "hipep_pytorch.dll"
    monkeypatch.setenv(_native.LIBRARY_ENV, str(missing))
    with pytest.raises(HipepError, match=_native.LIBRARY_ENV) as raised:
        _native.library_path()
    assert not isinstance(raised.value, HipepUnsupportedError)

    missing.parent.mkdir()
    missing.write_bytes(b"")
    assert _native.library_path() == missing.resolve()


def test_bundled_library_is_used_without_override(monkeypatch, tmp_path):
    bundled = tmp_path / "_libs" / "hipep_pytorch.dll"
    monkeypatch.delenv(_native.LIBRARY_ENV, raising=False)
    monkeypatch.setattr(_native, "_BUNDLED_LIBRARY", bundled)
    with pytest.raises(HipepError, match="installed package") as raised:
        _native.library_path()
    assert not isinstance(raised.value, HipepUnsupportedError)


@pytest.mark.parametrize(
    "runtime, compatible",
    [("7.17.26434-abc", True), ("7.18.1", False), (None, False)],
)
def test_hip_runtime_must_match_build(monkeypatch, runtime, compatible):
    build_info = types.ModuleType("pytorch_hip._build_info")
    build_info.HIP_VERSION = "7.17.26434"
    monkeypatch.setitem(sys.modules, "pytorch_hip._build_info", build_info)
    monkeypatch.setattr(torch.version, "hip", runtime)
    if compatible:
        _native._check_hip_runtime()
    else:
        with pytest.raises(HipepError, match="built for HIP 7.17.26434"):
            _native._check_hip_runtime()
