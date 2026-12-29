#!/usr/bin/env python3
#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""Lower measured packed projection schedules to Loom template providers.

The linker resolves N and K. Only M comparisons for that projection survive
in the host launch plan. A provider supplies preferences, never a kernel.
Providers are format-blind: they match N and K only and ignore the format
argument the recipes pass, so every encoding gets the same schedule.
"""

import argparse
from collections import defaultdict
from pathlib import Path
import hashlib

from schedule_table import (
    F32_POLICY,
    F32_TILES,
    POLICY,
    TILE_AXES,
    read_tables,
)

ROW_CHOICE = "@hip.packed.f16.row_preference"
ARGS = "(%format: index, %n: index, %k: index, %m: index)"
RESULTS = "(i1, i1, index)"
MATRIX_CHOICE = "@hip.packed.f16.matrix_choice"
MATRIX_TILE = "@hip.packed.f16.matrix_tile"
TILE_ARGS = "(%format: index, %n: index, %k: index, %slot: index)"


F32_CHOICE = "@hip.packed.f32.choice"
F32_HAS_LAYOUT = "@hip.packed.f32.has_layout"
LAYOUT_ARGS = "(%format: index, %n: index, %k: index, %layout: index)"

# Every table group (N, K) provides each family of its policy as a plain
# function, @hip_<f16|f32>_group_<family>_<N>_<K>, and an
# exact-shape provider that calls it. The bodies read the actual N and K, so
# the packed compiler can serve a shape the table does not list by
# forwarding that shape's providers to the nearest group's functions
# (PackedCompiler.cpp). A group provides only the families its entries use:
# rows for columns_per_wave, matrix_choice for matrix, matrix_tile for a
# matrix with a tile, and both F32 families.
F16_FAMILIES = (
    ("rows", ROW_CHOICE, ARGS, RESULTS),
    ("matrix_choice", MATRIX_CHOICE, ARGS, "(index, index)"),
    ("matrix_tile", MATRIX_TILE, TILE_ARGS, "(index, index, index)"),
)
F32_FAMILIES = (
    ("choice", F32_CHOICE, ARGS, "(index)"),
    ("has_layout", F32_HAS_LAYOUT, LAYOUT_ARGS, "(i1)"),
)


def _names(signature):
    return [part.split(":")[0].strip() for part in signature.strip("()").split(",")]


def _define(lines, function, args, results, body):
    """Emit a plain group function."""
    lines.append(f"func.def public pure inline {function}{args} -> {results} {{")
    lines.extend(body)
    lines.append("}")


def _provide(lines, tag, family, template, args, results, shape, body):
    """Emit a group function and the exact-shape provider that calls it."""
    n, k = shape
    function = f"@hip_{tag}_group_{family}_{n}_{k}"
    _define(lines, function, args, results, body)
    names = _names(args)
    outputs = [f"%r{i}" for i in range(len(_names(results)))]
    types = results.strip("()")
    lines.extend(
        [
            f"template.def<{template}> priority(2) {function}_exact{args} -> {results}",
            f"    where [eq(%n, {n}), eq(%k, {k})] {{",
            f"  {', '.join(outputs)} = func.call pure {function}({', '.join(names)})"
            f" : ({', '.join(['index'] * len(names))}) -> {results}",
            f"  template.return {', '.join(outputs)} : {types}",
            "}",
        ]
    )


def _in_range(lines, lo, hi):
    """Emit a test of the live M against [lo, hi]; return the i1 value."""
    if lo == hi:
        lines.extend(
            [
                f"  %m{lo} = index.constant {lo} : index",
                f"  %at{lo} = index.cmp eq, %m, %m{lo} : index",
            ]
        )
        return f"%at{lo}"
    tag = f"{lo}_{hi}"
    lines.extend(
        [
            f"  %lo{tag} = index.constant {lo} : index",
            f"  %hi{tag} = index.constant {hi} : index",
            f"  %ge{tag} = index.cmp uge, %m, %lo{tag} : index",
            f"  %le{tag} = index.cmp ule, %m, %hi{tag} : index",
            # ge AND le as a select: the host launch graph evaluates index
            # comparisons and selects, but no i1 constants or bitwise ops.
            f"  %at{tag} = scf.select %ge{tag}, %le{tag}, %ge{tag} : i1",
        ]
    )
    return f"%at{tag}"


def _ranges_by_policy(profile):
    """{(N, K): {(m_lo, m_hi): preference}} of one policy."""
    groups = {}
    for (n, k), ranges in profile.groups.items():
        if not ranges:  # measured; the built-in schedule needs no code
            continue
        groups[(n, k)] = {(r.m_lo, r.m_hi): r.preference for r in ranges}
    return groups


def _lower_f16(table, raw):
    lines = [
        f"// {POLICY} v1: {table.target}; table SHA-256 {hashlib.sha256(raw).hexdigest()}.",
        "func.decl pure @hip_f16_row_preference_fits(%m: index, %n: index, %columns: index) -> (i1)",
        "func.decl pure @hip_f16_matrix_preference_fits(%m: index, %n: index, %tile_m: index, %tile_n: index) -> (i1)",
    ]
    lines.extend(
        f"template.decl {template}{args} -> {results}"
        for _, template, args, results in F16_FAMILIES
    )
    for shape, ranges in sorted(_ranges_by_policy(table).items()):
        rows, matrices = {}, {}
        for extent, preference in ranges.items():
            if "columns_per_wave" in preference:
                rows[extent] = preference["columns_per_wave"]
            else:
                tile = preference["matrix"]
                geometry = tuple(tile[axis] for axis in TILE_AXES) if tile else ()
                matrices[extent] = geometry
        provided = {
            "rows": bool(rows),
            "matrix_choice": bool(matrices),
            "matrix_tile": any(matrices.values()),
        }
        for family, template, args, results in F16_FAMILIES:
            if not provided[family]:
                continue
            body = ["  %none = index.constant 0 : index"]
            if family == "rows":
                for cols in (1, 2):
                    present = cols in rows.values()
                    body.append(
                        f"  %has{cols} = scalar.constant {str(present).lower()} : i1"
                    )
                preference = _choice_by_rows(
                    body, rows, {cols: (cols,) for cols in rows.values()}, "row"
                )
                body.append(f"  func.return %has1, %has2, {preference} : i1, i1, index")
            elif family == "matrix_choice":
                body.extend(_matrix_choice(matrices))
            else:
                body.extend(_matrix_tile(matrices))
            _provide(lines, "f16", family, template, args, results, shape, body)
    return ("\n".join(lines) + "\n").encode()


# Static guards for a forwarded shape, by F32 tag: square64 needs N >= 64,
# and the matrix tiles need a complete K stage. Exact groups always pass.
_F32_GUARDS = {
    F32_TILES["square64"]: ("n_min", 64),
    F32_TILES["rectangle128x64"]: ("k_stage", 32),
    F32_TILES["wide128x128"]: ("k_stage", 64),
}


def _f32_guard(body, tag):
    if tag not in _F32_GUARDS:
        return None
    kind, size = _F32_GUARDS[tag]
    value = f"%guard{tag}"
    body.append(f"  %guard_size{tag} = index.constant {size} : index")
    if kind == "n_min":
        body.append(f"  {value} = index.cmp uge, %n, %guard_size{tag} : index")
    else:
        body.extend(
            [
                f"  %guard_rem{tag} = index.rem %k, %guard_size{tag} : index",
                f"  {value} = index.cmp eq, %guard_rem{tag}, %miss : index",
            ]
        )
    return value


def _f32_choice_body(tags):
    """Body of a group's F32 choice from {(m_lo, m_hi): layout tag}: the
    first legal range holding the live M, else 0 (the built-in schedule)."""
    body = ["  %miss = index.constant 0 : index"]
    guards = {tag: _f32_guard(body, tag) for tag in sorted(set(tags.values()))}
    previous = "%miss"
    for (lo, hi), tag in sorted(tags.items()):
        name = f"{lo}" if lo == hi else f"{lo}_{hi}"
        body.extend(
            [
                f"  %layout{name} = index.constant {tag} : index",
                f"  %hi_m{name} = index.constant {hi} : index",
                f"  %fits{name} = func.call pure @hip_f32_layout_fits(%hi_m{name}, %n, %layout{name}) : (index, index, index) -> (i1)",
            ]
        )
        if lo == hi:
            body.append(
                f"  %legal{name} = scf.select %fits{name}, %layout{name}, %miss : index"
            )
        else:
            # Only grid Y grows with M: check the range's largest M once,
            # or the live M when that exceeds the launch limits.
            body.extend(
                [
                    f"  %legal{name} = scf.if %fits{name} -> (index) {{",
                    f"    scf.yield %layout{name} : index",
                    "  } else {",
                    f"    %live{name} = func.call pure @hip_f32_layout_fits(%m, %n, %layout{name}) : (index, index, index) -> (i1)",
                    f"    %live_legal{name} = scf.select %live{name}, %layout{name}, %miss : index",
                    f"    scf.yield %live_legal{name} : index",
                    "  }",
                ]
            )
        legal = f"%legal{name}"
        if guards[tag]:
            body.append(
                f"  %guarded{name} = scf.select {guards[tag]}, {legal}, %miss : index"
            )
            legal = f"%guarded{name}"
        hit = _in_range(body, lo, hi)
        body.append(f"  %pick{name} = scf.select {hit}, {legal}, {previous} : index")
        previous = f"%pick{name}"
    body.append(f"  func.return {previous} : index")
    return body


def _f32_has_layout_body(tags):
    """Body of a group's F32 has_layout: whether any range uses %layout."""
    body = ["  %no = scalar.constant false : i1"]
    result = "%no"
    for tag in sorted(set(tags.values())):
        body.extend(
            [
                f"  %tag{tag} = index.constant {tag} : index",
                f"  %is{tag} = index.cmp eq, %layout, %tag{tag} : index",
                f"  %any{tag} = scalar.ori {result}, %is{tag} : i1",
            ]
        )
        result = f"%any{tag}"
    body.append(f"  func.return {result} : i1")
    return body


def _lower_f32(table):
    """Specialize by weight layout and static axes; only the row count is live."""
    lines = [
        "func.decl pure @hip_f32_layout_fits(%m: index, %n: index, %layout: index) -> (i1)"
    ]
    lines.extend(
        f"template.decl {template}{args} -> {results}"
        for _, template, args, results in F32_FAMILIES
    )
    for (n, k), ranges in sorted(table.groups.items()):
        if not ranges:  # measured; the built-in schedule needs no code
            continue
        tags = {(r.m_lo, r.m_hi): F32_TILES[r.preference["layout"]] for r in ranges}
        _provide(
            lines,
            "f32",
            "choice",
            F32_CHOICE,
            ARGS,
            "(index)",
            (n, k),
            _f32_choice_body(tags),
        )
        _provide(
            lines,
            "f32",
            "has_layout",
            F32_HAS_LAYOUT,
            LAYOUT_ARGS,
            "(i1)",
            (n, k),
            _f32_has_layout_body(tags),
        )
        if all(r.forward for r in ranges):
            continue
        # Ranges marked not forwarded serve only this group; a shape the table
        # does not list forwards to these functions (ScheduleForwarding.cpp).
        forward = {
            (r.m_lo, r.m_hi): F32_TILES[r.preference["layout"]]
            for r in ranges
            if r.forward
        }
        _define(
            lines,
            f"@hip_f32_group_forward_choice_{n}_{k}",
            ARGS,
            "(index)",
            _f32_choice_body(forward),
        )
        _define(
            lines,
            f"@hip_f32_group_forward_has_layout_{n}_{k}",
            LAYOUT_ARGS,
            "(i1)",
            _f32_has_layout_body(forward),
        )
    return ("\n".join(lines) + "\n").encode()


def _choice_by_rows(lines, choices, grid_parameters, strategy, guards=None):
    """Return a slot for a legal M in one of the ranges; zero means use the
    ordinary schedule. |choices| maps (m_lo, m_hi) to a choice; |guards|
    optionally maps a choice to a static i1 that must hold."""
    rows_by_choice = defaultdict(list)
    for extent, choice in choices.items():
        rows_by_choice[choice].append(extent)
    for choice, extents in sorted(rows_by_choice.items()):
        value = f"%choice{choice}"
        largest = f"%largest{choice}"
        allowed = f"%fits{choice}"
        lines.append(f"  {value} = index.constant {choice} : index")
        lines.append(
            f"  {largest} = index.constant {max(hi for _, hi in extents)} : index"
        )
        arguments = []
        for axis, size in enumerate(grid_parameters[choice]):
            arg = f"%grid{choice}_{axis}"
            lines.append(f"  {arg} = index.constant {size} : index")
            arguments.append(arg)

        def fits(m):
            args = ", ".join([m, "%n", *arguments])
            types = ", ".join(["index"] * (2 + len(arguments)))
            return f"func.call pure @hip_f16_{strategy}_preference_fits({args}) : ({types}) -> (i1)"

        # For fixed N and layout, only grid Y grows with M. Prove the
        # largest key once at link time. If it fails, smaller Ms can still
        # fit; use the same target check on the live M in that case.
        lines.append(f"  {allowed} = {fits(largest)}")
        slot = f"%legal{choice}"
        if len(extents) == 1 and extents[0][0] == extents[0][1]:
            lines.append(f"  {slot} = scf.select {allowed}, {value}, %none : index")
        else:
            lines.extend(
                [
                    f"  {slot} = scf.if {allowed} -> (index) {{",
                    f"    scf.yield {value} : index",
                    "  } else {",
                    f"    %live{choice} = {fits('%m')}",
                    f"    %guarded{choice} = scf.select %live{choice}, {value}, %none : index",
                    f"    scf.yield %guarded{choice} : index",
                    "  }",
                ]
            )
        if guards and choice in guards:
            lines.append(
                f"  %checked{choice} = scf.select {guards[choice]}, {slot}, %none : index"
            )
    previous = "%none"
    for (lo, hi), choice in sorted(choices.items()):
        hit = _in_range(lines, lo, hi)
        name = f"{lo}" if lo == hi else f"{lo}_{hi}"
        legal = (
            f"%checked{choice}" if guards and choice in guards else f"%legal{choice}"
        )
        lines.append(f"  %pick{name} = scf.select {hit}, {legal}, {previous} : index")
        previous = f"%pick{name}"
    return previous


def _matrix_choice(matrices):
    """Body of a group's matrix choice: (slot count, live choice)."""
    tiles = sorted({tile for tile in matrices.values() if tile})
    body = [f"  %count = index.constant {len(tiles)} : index"]
    # Choice 0 is a miss, 1 uses the regular matrix schedule, and 2+ is a
    # projection-local slot. The slot count and all tile sizes are static.
    choices = {tile: i + 2 for i, tile in enumerate(tiles)}
    choices[()] = 1
    # A forwarded shape may not fill a tile's K stage; that tile then misses.
    guards = {}
    for tile, slot in choices.items():
        if tile:
            body.extend(
                [
                    f"  %stage{slot} = index.constant {tile[2]} : index",
                    f"  %stage_rem{slot} = index.rem %k, %stage{slot} : index",
                    f"  %stage_ok{slot} = index.cmp eq, %stage_rem{slot}, %none : index",
                ]
            )
            guards[slot] = f"%stage_ok{slot}"
    previous = _choice_by_rows(
        body,
        {extent: choices[tile] for extent, tile in matrices.items()},
        {slot: tile[:2] or (0, 0) for tile, slot in choices.items()},
        "matrix",
        guards,
    )
    body.append(f"  func.return %count, {previous} : index, index")
    return body


def _matrix_tile(matrices):
    """Body of a group's matrix tiles. The caller unrolls exactly 'count'
    entries; no runtime tile value reaches a kernel."""
    tiles = sorted({tile for tile in matrices.values() if tile})
    body = []
    previous_values = []
    for slot, tile in enumerate(tiles):
        if slot:
            body.extend(
                [
                    f"  %slot{slot} = index.constant {slot} : index",
                    f"  %is{slot} = index.cmp eq, %slot, %slot{slot} : index",
                ]
            )
        values = []
        for axis, extent in zip(("tm", "tn", "tk"), tile):
            value = f"%{axis}{slot}"
            body.append(f"  {value} = index.constant {extent} : index")
            if slot:
                result = f"%chosen_{axis}{slot}"
                body.append(
                    f"  {result} = scf.select %is{slot}, {value}, {previous_values[len(values)]} : index"
                )
                value = result
            values.append(value)
        previous_values = values
    body.append(f"  func.return {', '.join(previous_values)} : index, index, index")
    return body


def library_names(processor):
    """{storage: file name} of a processor's preference libraries, one per
    output storage. Every encoding links the same library."""
    return {storage: f"{processor}_{storage}.loom" for storage in ("f16", "f32")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "table", type=Path, help="measured JSON table for one processor"
    )
    parser.add_argument("--processor", required=True)
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="directory for <processor>_<f16|f32>.loom",
    )
    args = parser.parse_args()
    raw = args.table.read_bytes()
    profiles = read_tables(raw, args.processor)
    # Lower every library before writing any.
    libraries = {}
    for storage, name in library_names(args.processor).items():
        if storage == "f16":
            libraries[name] = _lower_f16(profiles[POLICY], raw)
        else:
            libraries[name] = _lower_f32(profiles[F32_POLICY])
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, text in libraries.items():
        (args.output_dir / name).write_bytes(text)


if __name__ == "__main__":
    main()
