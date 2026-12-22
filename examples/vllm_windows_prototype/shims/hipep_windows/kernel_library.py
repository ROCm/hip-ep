#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""Paged attention from the custom kernel DLL, for a hipep_pytorch without it.

``hipep_pytorch_paged_attention`` is newer than the published wheels, but the
kernel DLL beside the library has the kernel it calls. This stands in for the
two C functions. Delete it once a wheel exports them.
"""

import ctypes as C
import glob
import os

from pytorch_hip import _attention, _native


def _kernel_path(directory):
    paths = glob.glob(os.path.join(directory, "custom_kernels_*.dll"))
    if len(paths) != 1:
        raise RuntimeError(f"expected one kernel library in {directory}, got {paths}")
    return paths[0]


class KDesc(C.Structure):  # hip_paged_attention_f16_desc
    _fields_ = ([(n, C.c_void_p) for n in "q k_new v_new k_pool v_pool o block_table cum past cos sin".split()]
        + [(n, C.c_int32) for n in ("batch tokens num_heads kv_num_heads head_dim num_pages page_size table_columns "
           "max_position phase do_rotary rotary_interleaved rotary_dim local_window_size").split()]
        + [("scale", C.c_float), ("softcap", C.c_float)])

class Lib:
    _paged_attention_bound = True
    def __init__(self):
        d = os.path.dirname(str(_native.library_path()))
        with os.add_dll_directory(d):
            self.k = C.CDLL(_kernel_path(d))
        self.k.hip_paged_attention_scratch_bytes.argtypes = [C.c_int64] * 7
        self.k.hip_paged_attention_scratch_bytes.restype = C.c_size_t
        self.k.hip_paged_attention_f16_runtime.argtypes = [C.c_void_p, C.POINTER(KDesc), C.c_void_p, C.c_size_t] + [C.c_void_p] * 5
        self.k.hip_paged_attention_f16_runtime.restype = C.c_int
        self.calls, self.error = 0, b""
    def hipep_pytorch_last_error(self): return self.error
    def hipep_pytorch_paged_attention_workspace_size(self, desc, out):
        d = desc._obj
        n = self.k.hip_paged_attention_scratch_bytes(d.num_heads, d.num_kv_heads, d.num_tokens, d.head_size, d.num_batch, d.block_size, d.max_blocks)
        out._obj.value = n
        self.error = b"" if n else b"paged attention does not support this geometry"
        return 0 if n else 1
    def hipep_pytorch_paged_attention(self, desc, ws, n, status, stream):
        d = desc._obj
        k = KDesc(q=d.query, k_new=d.key, v_new=d.value, k_pool=d.key_cache, v_pool=d.value_cache, o=d.output,
                  block_table=d.block_table, cum=d.query_start, past=d.past_lengths, batch=d.num_batch, tokens=d.num_tokens,
                  num_heads=d.num_heads, kv_num_heads=d.num_kv_heads, head_dim=d.head_size, num_pages=d.num_blocks,
                  page_size=d.block_size, table_columns=d.max_blocks, local_window_size=-1, scale=d.scale)
        rc = self.k.hip_paged_attention_f16_runtime(stream or None, C.byref(k), ws, n, None, None, status, d.key_cache, d.value_cache)
        self.calls += 1
        self.error = f"kernel status {rc}".encode()
        return 0 if rc == 0 else (1 if rc == -2 else 3)


LIBRARY = None


def install():
    global LIBRARY
    if LIBRARY is None:
        LIBRARY = Lib()
        _attention.configured_library = lambda: LIBRARY
