#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""The inputs stage: weights, activations, sampled output indices and their
float64 references for every (encoding, shape, M) of the plan (CPU only).

The data are those the shipped sources were measured with:

- weights(encoding, n, k): default_rng(N * 7919 + K). gguf-py encodings:
  random block bytes, then each scale field of gguf_reference.SCALE_FIELDS
  drawn uniform in [2^-11, 2^-8] as F16, in order (plus the iq1_m and mxfp4
  scale rules). GGML-only encodings (q1_0, ...): GGML's reference quantizer
  on uniform(-1, 1) / 64 values in row chunks, then random codes in every
  other block (ggml_reference.CODE_BYTES).
- activations(m, k): default_rng(M * 104729 + K).uniform(-1, 1, (M, K)),
  rounded to F16 and stored as F32, drawn in chunks of 512 rows.
- indices(n, k, m): 0 and M * N - 1, then tile-edge (row, column) pairs,
  then default_rng(N + K + M) draws, until min(M * N, 512) flat indices.
- reference: float64 dot products for the sampled outputs, decoding only the
  needed weight rows; bound = 2^-10 * sum(|a| * |w terms|) + 1e-6, where the
  terms are d * q and the separate minimum where an encoding has one. F16
  output adds 2^-10 |ref| for the output rounding.

Writes WORK/inputs/<encoding>/<NxK>/: weights.bin, and per M a_<M>.f32
(a link into WORK/inputs/_activations, shared by the encodings), idx_<M>.i64
and ref_<M>.npz (idx, ref, bound). A directory with .done is skipped."""

import ctypes
import os
import sys

import numpy as np

from config import LOOM_TESTS

SAMPLES = 512
CHUNK_ROWS = 512
ROW_TILES = (16, 32, 64, 128)
COLUMN_TILES = (32, 64, 128)
EDGE_BUDGET = 384


class Encodings:
    """Block layouts, weights and float64 decodes through gguf-py or GGML's
    reference library."""

    def __init__(self, settings):
        sys.path.insert(0, str(LOOM_TESTS))
        import gguf_reference
        import ggml_reference

        self.scale_fields = gguf_reference.SCALE_FIELDS
        self.ggml_types = ggml_reference.TYPES
        self.code_bytes = ggml_reference.CODE_BYTES
        self._ggml_module = ggml_reference
        self._ggml_library = settings.ggml_reference
        self._ggml = None
        (
            self.quant_type,
            self.quants,
            self.quant_sizes,
        ) = gguf_reference.import_gguf(settings.gguf_py)

    def is_gguf(self, encoding):
        return encoding in self.scale_fields

    def ggml(self):
        if self._ggml is None:
            if not self._ggml_library:
                raise SystemExit("GGML-only encodings need ggml_reference (see --help)")
            self._ggml = self._ggml_module.GgmlReference(self._ggml_library)
        return self._ggml

    def layout(self, encoding):
        """(block elements, block bytes)."""
        if self.is_gguf(encoding):
            return self.quant_sizes[self.quant_type[encoding.upper()]]
        return self.ggml().layout(encoding)

    def type_id(self, encoding):
        if self.is_gguf(encoding):
            return int(self.quant_type[encoding.upper()])
        return self.ggml_types[encoding]

    def weights(self, encoding, n, k):
        elements, block_bytes = self.layout(encoding)
        if k % elements:
            raise SystemExit(f"{encoding}: K = {k} is not a multiple of {elements}")
        rng = np.random.default_rng(n * 7919 + k)
        if not self.is_gguf(encoding):
            return self._ggml_weights(encoding, n, k, rng)
        count = n * (k // elements)
        blocks = rng.integers(0, 256, size=(count, block_bytes), dtype=np.uint8)
        for offset, _ in self.scale_fields[encoding]:
            scale = rng.uniform(2.0**-11, 2.0**-8, size=count).astype(np.float16)
            blocks[:, offset : offset + 2] = scale.view(np.uint8).reshape(count, 2)
        if encoding == "iq1_m":
            scale = rng.uniform(2.0**-11, 2.0**-8, size=count).astype(np.float16)
            bits = scale.view(np.uint16)
            for word in range(4):
                nibble = ((bits >> (4 * word)) & 0xF).astype(np.uint8)
                high = 48 + 2 * word + 1
                blocks[:, high] = (blocks[:, high] & 0x0F) | (nibble << 4)
        if encoding == "mxfp4":
            blocks[:, 0] = rng.integers(118, 124, size=count)
        return blocks

    def _ggml_weights(self, encoding, n, k, rng):
        g = self.ggml()
        code = self.ggml_types[encoding]
        elements, block_bytes = g.layout(encoding)
        blocks = np.zeros(n * (k // elements) * block_bytes, dtype=np.uint8)
        f32p = ctypes.POINTER(ctypes.c_float)
        rows = max(1, (1 << 24) // k)  # quantize in row chunks of <= 16M values
        for start in range(0, n, rows):
            count = min(rows, n - start)
            values = rng.uniform(-1.0, 1.0, size=(count, k)).astype(np.float32) / 64
            part = np.zeros(count * (k // elements) * block_bytes, dtype=np.uint8)
            g._check(
                g.lib.loom_ggml_reference_quantize(
                    code,
                    values.ctypes.data_as(f32p),
                    ctypes.c_int64(count),
                    ctypes.c_int64(k),
                    part.ctypes.data_as(ctypes.c_void_p),
                    ctypes.c_size_t(part.size),
                )
            )
            blocks[start * (k // elements) * block_bytes :][: part.size] = part
        lo, hi = self.code_bytes[encoding]
        per_block = blocks.reshape(-1, block_bytes)
        per_block[::2, lo:hi] = rng.integers(
            0, 256, size=(per_block[::2].shape[0], hi - lo), dtype=np.uint8
        )
        return per_block

    def decode(self, encoding, rows_blocks, k):
        """float64 weights [rows, K] of the blocks [rows, B, bytes]."""
        rows = rows_blocks.shape[0]
        flat = np.ascontiguousarray(rows_blocks).reshape(-1)
        if self.is_gguf(encoding):
            w = self.quants.dequantize(flat, self.quant_type[encoding.upper()])
            return np.asarray(w, dtype=np.float64).reshape(rows, k)
        g = self.ggml()
        out = np.zeros((rows, k), dtype=np.float32)
        g._check(
            g.lib.loom_ggml_reference_decode(
                self.ggml_types[encoding],
                flat.ctypes.data_as(ctypes.c_void_p),
                ctypes.c_int64(rows),
                ctypes.c_int64(k),
                ctypes.c_size_t(flat.size),
                out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            )
        )
        return out.astype(np.float64)

    def reference(self, encoding, blocks, n, k, activation_path, idx):
        """(ref, bound) float64 arrays for the flat output indices |idx|."""
        elements, block_bytes = self.layout(encoding)
        per_row = k // elements
        rows_n = idx % n
        rows_m = idx // n
        un, inv_n = np.unique(rows_n, return_inverse=True)
        sel = blocks.reshape(n, per_row, block_bytes)[un]
        w = self.decode(encoding, sel, k)
        fields = self.scale_fields.get(encoding, [])
        if any(role == "min" for _, role in fields):
            terms = []
            for keep in ("d", "min"):
                part = sel.copy()
                for offset, role in fields:
                    if role != keep:
                        part[:, :, offset : offset + 2] = 0
                terms.append(np.abs(self.decode(encoding, part, k)))
            magnitude = terms[0] + terms[1]
        else:
            magnitude = np.abs(w)
        um, inv_m = np.unique(rows_m, return_inverse=True)
        a = read_rows(activation_path, k, um.tolist())
        ref = np.einsum("ij,ij->i", a[inv_m], w[inv_n])
        bound = (
            2.0**-10 * np.einsum("ij,ij->i", np.abs(a[inv_m]), magnitude[inv_n]) + 1e-6
        )
        return ref, bound


def write_activations(m, k, path):
    rng = np.random.default_rng(m * 104729 + k)
    with open(path, "wb") as out:
        for start in range(0, m, CHUNK_ROWS):
            rows = min(CHUNK_ROWS, m - start)
            values = rng.uniform(-1.0, 1.0, size=(rows, k))
            values.astype(np.float16).astype(np.float32).tofile(out)


def read_rows(path, k, rows):
    """Activation rows |rows| of a_<m>.f32 as float64."""
    data = np.memmap(path, dtype=np.float32, mode="r")
    return np.stack(
        [np.asarray(data[r * k : (r + 1) * k], dtype=np.float64) for r in rows]
    )


def _edges(extent, tiles, limit=64):
    """Edge rows or columns: 0, extent-2, extent-1, and whole groups
    {base-1, base, base+1} for multiples of the tile sizes. With too many
    groups, evenly spaced groups are kept, always including the first and the
    last (the tail), so each kept multiple keeps both neighbours."""
    bases = sorted({b for tile in tiles for b in range(tile, extent, tile)})
    groups = max(1, (limit - 3) // 3)
    if len(bases) > groups:
        bases = sorted(
            {bases[round(j * (len(bases) - 1) / (groups - 1))] for j in range(groups)}
        )
    values = {0, extent - 2, extent - 1}
    for base in bases:
        values.update((base - 1, base, base + 1))
    return sorted(v for v in values if 0 <= v < extent)


def indices(n, k, m):
    """Flat output indices (row * N + column) for the sampled oracle.

    Tile edges first: rows {0, M-1, multiples of 16/32/64/128 and +-1},
    columns {0, N-1, multiples of 32/64/128 and +-1}, at most 64 values each
    in whole groups; up to EDGE_BUDGET (row, column) pairs, the first
    max(R, C) of which cover every edge row and column. The rest are
    default_rng(N + K + M) draws, de-duplicated, until min(M * N, 512)
    indices; sorted."""
    total = m * n
    want = min(total, SAMPLES)
    rows = _edges(m, ROW_TILES)
    columns = _edges(n, COLUMN_TILES)
    kept = dict.fromkeys([0, total - 1])
    # The first max(R, C) pairs visit every edge row and every edge column;
    # later pairs shift the column by one per round to mix combinations.
    span = max(len(rows), len(columns))
    for i in range(min(EDGE_BUDGET, len(rows) * len(columns))):
        if len(kept) >= want:
            break
        kept.setdefault(
            rows[i % len(rows)] * n + columns[(i + i // span) % len(columns)]
        )
    rng = np.random.default_rng(n + k + m)
    while len(kept) < want:
        for value in rng.integers(0, total, size=want).tolist():
            kept.setdefault(value)
            if len(kept) == want:
                break
    return np.array(sorted(kept)[:want], dtype=np.int64)


def oracle_ratio(y, ref, bound, storage):
    """max |y - ref| / bound (F16 output: plus the output rounding); inf when
    any y is not finite."""
    y = np.asarray(y, dtype=np.float64)
    if y.shape != ref.shape or not np.all(np.isfinite(y)):
        return float("inf")
    if storage == "f16":
        bound = bound + np.ldexp(np.abs(ref), -10)
    return float(np.max(np.abs(y - ref) / bound))


def run(settings, encodings_filter=None, shapes_filter=None):
    plan = settings.plan()
    encodings = Encodings(settings)
    root = settings.work / "inputs"
    for encoding in encodings_filter or sorted(plan["runs"]):
        if encoding not in plan["runs"]:
            raise SystemExit(f"{encoding} is not in the plan")
        for shape in plan["shapes"]:
            n, k, ms = shape["n"], shape["k"], shape["m"]
            key = f"{n}x{k}"
            if shapes_filter and key not in shapes_filter:
                continue
            directory = root / encoding / key
            if (directory / ".done").exists():
                continue
            directory.mkdir(parents=True, exist_ok=True)
            blocks = encodings.weights(encoding, n, k)
            blocks.tofile(directory / "weights.bin")
            for m in ms:
                activations = root / "_activations" / key / f"a_{m}.f32"
                if not activations.exists():
                    activations.parent.mkdir(parents=True, exist_ok=True)
                    partial = activations.with_suffix(".tmp")
                    write_activations(m, k, partial)
                    partial.rename(activations)
                link = directory / f"a_{m}.f32"
                if not link.exists():
                    os.symlink(activations, link)
                idx = indices(n, k, m)
                idx.tofile(directory / f"idx_{m}.i64")
                ref, bound = encodings.reference(
                    encoding, blocks, n, k, activations, idx
                )
                np.savez(directory / f"ref_{m}.npz", idx=idx, ref=ref, bound=bound)
            (directory / ".done").touch()
            print(f"{encoding} {key} ready", flush=True)
