#!/usr/bin/env python3
#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""Each table rule rejects a table that breaks it.

usage: test_table_rules.py <option-gen> <lib/Options/data>

Every case takes a valid table, breaks one rule with a text replacement, and
expects option-gen to fail with a message containing the given fragments. The
fixture tables are independent of the real ones, which are only checked to be
accepted.
"""

import subprocess
import sys
import tempfile
from pathlib import Path

ENTRIES = """\
name: c
kind: capability
type: list[str]
narrowing: subset
consumer: uses-c
description: c
---
name: w
kind: capability
type: int
narrowing: fixed
consumer: uses-w
description: w
---
name: l
kind: capability
type: int
narrowing: lower
consumer: uses-l
description: l
---
name: k
kind: capability
type: bool
narrowing: to-false
consumer: uses-k
description: k
---
name: f
kind: capability
type: list[str]
narrowing: fixed
consumer: uses-f
description: f
---
name: s
kind: setting
type: int
default_value: 256
power_of_two: true
description: s
---
name: a
kind: option
description: a
---
name: b
kind: option
implies: [a]
requires: [k]
params:
  - name: n
    type: int
    default_value: 1
    range: [1, 8]
    description: n
description: b
"""

HARDWARE = """\
families:
  fam:
    chips: [gfx1, gfx2]
    is: c=x,y w=32 l=64 k=true f=p,q b.n=4 s=128
    level 0: +a
    level 1: +b b.n=2 s=512
chips:
  gfx1:
    is: l=128
  gfx2:
    is: c=y,z f=q,p
generic targets:
  gfx1-generic:
    family: fam
    is: k=false b.n=3
    level 1: ""
default:
  is: c= w=0 l=0 k=false f=
  level 0: +a
  level 1: ""
"""

PARAM_N = """    range: [1, 8]
    description: n
"""
SECOND_FAMILY = """  fam2:
    chips: [gfx3]
    is: c=x w=32 l=64 k=true f=p,q
    level 0: +a
chips:
"""


DEFAULT = """default:
  is: c= w=0 l=0 k=false f=
  level 0: +a
  level 1: ""
"""


def entries(old, new):
    return (ENTRIES.replace(old, new, 1), HARDWARE)


def hardware(old, new):
    return (ENTRIES, HARDWARE.replace(old, new, 1))


# (name, (entries, hardware), expected fragments)
CASES = [
    # --- shape of the files ---------------------------------------------------
    ("unknown key", entries("name: a\n", "name: a\ncolour: red\n"),
     ["unknown key 'colour' in option"]),
    ("conflicts before A2", entries("implies: [a]\n", "implies: [a]\nconflicts: [a]\n"),
     ["unknown key 'conflicts' in option"]),
    ("missing required key", entries("kind: option\ndescription: a\n", "kind: option\n"),
     ["'description' is required"]),
    ("unknown kind", entries("name: a\nkind: option", "name: a\nkind: flag"),
     ["unknown kind 'flag'"]),
    ("key twice", hardware("    level 0: +a\n", "    level 0: +a\n    level 0: +a\n"),
     ["'level 0' appears twice"]),
    ("YAML syntax error", hardware("level 0: +a", "level 0: [+a"), ["hardware.yaml:"]),
    ("two domains", entries(PARAM_N, PARAM_N + "    power_of_two: true\n"),
     ["at most one of allowed_values, range, power_of_two"]),
    ("malformed range", entries("range: [1, 8]", "range: [1]"), ["range is [<min>, <max>]"]),
    ("level missing in a family", hardware("level 1: +b", "level 2: +b"),
     ["family fam: level 1 is missing"]),
    ("chip in two families",
     (ENTRIES, HARDWARE.replace("chips:\n", SECOND_FAMILY, 1).replace("chips: [gfx3]", "chips: [gfx1]")),
     ["chip gfx1 is in two families"]),
    ("chip entry in no family", hardware("  gfx2:\n    is:", "  gfx9:\n    is:"),
     ["chip gfx9 is in no family"]),
    ("unknown family", hardware("family: fam", "family: nope"), ["unknown family 'nope'"]),
    ("level beyond the family", hardware('level 1: ""', 'level 5: ""'),
     ["level 5 is beyond its family's levels"]),

    # --- declarations -----------------------------------------------------------
    ("name not kebab-case", entries("name: a\n", "name: Bad_Name\n"), ["name is not kebab-case"]),
    ("duplicate name", (ENTRIES + "---\nname: a\nkind: option\ndescription: again\n", HARDWARE),
     ["clashes with"]),
    ("setting name clashes with an option", entries("name: s\n", "name: a\n"), ["clashes with"]),
    ("declared name names a chip", entries("name: a\n", "name: is-gfx1151\n"),
     ["names a chip or family"]),
    ("param name names a chip", entries("  - name: n\n", "  - name: rdna\n"),
     ["names a chip or family"]),
    ("param declared twice",
     entries(PARAM_N, PARAM_N + "  - name: n\n    type: int\n    default_value: 1\n"
                                "    description: again\n"),
     ["declared twice"]),
    ("unknown type", entries("type: int\ndefault_value: 256", "type: float\ndefault_value: 256"),
     ["unknown type 'float'"]),
    ("default of the wrong type", entries("default_value: 256", "default_value: big"),
     ["'big' is not of type int"]),
    ("default outside its domain", entries("default_value: 256", "default_value: 100"),
     ["100 is not a power of two"]),
    ("domain that does not fit the type", entries("power_of_two: true", "allowed_values: [a]"),
     ["allowed_values applies to str, not int"]),
    ("allowed value names a chip",
     entries(PARAM_N, PARAM_N + "  - name: t\n    type: str\n    default_value: a\n"
                                "    allowed_values: [a, gfx942]\n    description: t\n"),
     ["allowed value: 'gfx942' names a chip or family"]),
    ("unknown narrowing", entries("narrowing: lower", "narrowing: upper"),
     ["unknown narrowing 'upper'"]),
    ("narrowing that does not fit the type",
     entries("type: int\nnarrowing: fixed", "type: int\nnarrowing: subset"),
     ["narrowing subset does not apply to int"]),
    ("capability without a consumer", entries("consumer: uses-l", 'consumer: " "'),
     ["no consumer"]),
    ("requires a non-bool capability", entries("requires: [k]", "requires: [l]"),
     ["is not a bool capability"]),
    ("requires an unknown capability", entries("requires: [k]", "requires: [zz]"),
     ["requires unknown capability 'zz'"]),
    ("implies an unknown option", entries("implies: [a]", "implies: [zz]"),
     ["implies unknown option 'zz'"]),
    ("an option implies itself", entries("kind: option\ndescription: a",
                                         "kind: option\nimplies: [a]\ndescription: a"),
     ["entries.yaml:", "error: implies cycle: a -> a"]),
    ("two options imply each other", entries("kind: option\ndescription: a",
                                             "kind: option\nimplies: [b]\ndescription: a"),
     ["implies cycle:"]),
    ("two keys with the same C++ name",
     (ENTRIES + "---\nname: b-n\nkind: option\ndescription: bn\n", HARDWARE),
     ["key BN is also the key of option b, param n"]),

    # --- hardware ---------------------------------------------------------------
    ("hardware name not a gfx target", (ENTRIES, HARDWARE.replace("gfx2", "navi")),
     ["hardware navi: not a gfx target name"]),
    ("'is' turns an option on", hardware("is: c=x,y", "is: +a c=x,y"),
     ["'is' describes the hardware and never turns an option on"]),
    ("a table turns an option off", hardware("level 0: +a", "level 0: -a"),
     ["a table only turns options on"]),
    ("malformed entry", hardware("level 0: +a", "level 0: a"),
     ["'a' is not +option, option.param=value, setting=value or capability=value"]),
    ("unknown option in a level", hardware("level 0: +a", "level 0: +zz"),
     ["unknown option 'zz'"]),
    ("unknown setting or capability", hardware("level 0: +a", "level 0: +a zz=1"),
     ["unknown setting or capability 'zz'"]),
    ("unknown parameter", hardware("b.n=2", "b.m=2"), ["option b has no param 'm'"]),
    ("capability in a level", hardware("level 0: +a", "level 0: +a c=x"),
     ["capabilities belong in 'is', not in a level"]),
    ("capability not stated", hardware("is: c=x,y ", "is: "),
     ["hardware gfx1: capability c is not stated"]),
    ("value of the wrong type", hardware("b.n=2", "b.n=lots"), ["'lots' is not of type int"]),
    ("setting value of the wrong type", hardware("s=512", "s=wide"),
     ["'wide' is not of type int"]),
    ("value outside its domain", hardware("b.n=2", "b.n=9"), ["9 is not in 1..8"]),
    ("duplicate list entries", hardware("c=x,y", "c=x,x"), ["duplicate entries in 'x,x'"]),
    ("capability value names a chip", hardware("c=y,z", "c=y,gfx11"),
     ["names a chip or family"]),
    ("setting value names a chip",
     (ENTRIES.replace("type: int\ndefault_value: 256\npower_of_two: true",
                      "type: str\ndefault_value: any"),
      HARDWARE.replace("s=128", "s=gfx1151").replace("s=512", "s=x")),
     ["names a chip or family"]),
    ("duplicate entry in a row", hardware("level 0: +a", "level 0: +a +a"),
     ["+a appears twice"]),
    ("different number of levels",
     (ENTRIES, HARDWARE.replace("chips:\n", SECOND_FAMILY, 1)), ["1 levels, but gfx1 has 2"]),
    ("no optimisation levels",
     (ENTRIES, HARDWARE.replace("    level 0: +a\n    level 1: +b b.n=2 s=512\n", "")
                       .replace('    level 1: ""\n', "")),
     ["no optimisation levels"]),
    ("a level turns on an option whose capability is missing",
     hardware('level 1: ""', "level 1: +b"),
     ["b requires k, which this hardware target does not have", "hardware.yaml:"]),
    ("... also through implies",
     (ENTRIES + "---\nname: c2\nkind: option\nimplies: [b]\ndescription: c2\n",
      HARDWARE.replace('level 1: ""', "level 1: +c2")),
     ["b requires k, which this hardware target does not have"]),
    ("generic target widens what its members share", hardware("is: k=false", "is: c=x,y,z k=false"),
     ["widens what the members share"]),
    ("generic target changes a fixed capability", hardware("is: k=false", "is: w=64 k=false"),
     ["w=64 changes a fixed capability (32)"]),
    ("generic members disagree on a fixed capability", hardware("c=y,z f=q,p", "c=y,z w=64"),
     ["members disagree on fixed capability w"]),
    ("generic target as a member",
     hardware('    level 1: ""\n', '    level 1: ""\n  gfx2-generic:\n    family: fam\n'
                                    '    members: [gfx1-generic]\n    is: k=false\n'
                                    '    level 1: ""\n'),
     ["member gfx1-generic is not a chip"]),

    # --- the default hardware target -------------------------------------------
    ("no default hardware target", hardware(DEFAULT, ""),
     ["error: no 'default' hardware target declared"]),
    ("default with a family", hardware("default:\n", "default:\n  family: fam\n"),
     ["unknown key 'family' in the default hardware target"]),
    ("default skips a level", hardware('f=\n  level 0: +a\n  level 1: ""\n', 'f=\n  level 0: +a\n  level 2: ""\n'),
     ["default: level 1 is missing"]),
    ("default does not state a capability", hardware("k=false f=\n", "k=false\n"),
     ["hardware default: capability f is not stated"]),
    ("default has another number of levels", hardware('f=\n  level 0: +a\n  level 1: ""\n', 'f=\n  level 0: +a\n'),
     ["hardware default: 1 levels, but gfx1 has 2"]),
    ("default turns on an option whose capability is missing",
     hardware('  level 0: +a\n  level 1: ""\n', "  level 0: +a\n  level 1: +b\n"),
     ["hardware default, level 1: b requires k, which this hardware target does not have"]),
    ("default 'is' turns an option on", hardware("is: c= w=0", "is: +a c= w=0"),
     ["'is' describes the hardware and never turns an option on"]),
    ("a chip named default", hardware("chips: [gfx1, gfx2]", "chips: [gfx1, gfx2, default]"),
     ["hardware default: 'default' is reserved for the default hardware target"]),
    ("a generic target named default", hardware("  gfx1-generic:", "  default:"),
     ["hardware default: 'default' is reserved for the default hardware target"]),
    ("default as a generic member",
     hardware("family: fam\n    is: k=false", "family: fam\n    members: [default]\n    is: k=false"),
     ["member default is not a chip"]),
]


def run(gen, files):
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        (d / "entries.yaml").write_text(files[0])
        (d / "hardware.yaml").write_text(files[1])
        tables, keys = d / "TablesData.inc", d / "Keys.h"
        r = subprocess.run([gen, str(tables), str(keys), str(d / "hardware.yaml"),
                            str(d / "entries.yaml")], capture_output=True, text=True)
        r.tables = tables.read_text() if tables.exists() else ""
        r.keys = keys.read_text() if keys.exists() else ""
        return r


def check_valid(gen):
    r = run(gen, (ENTRIES, HARDWARE))
    if r.returncode != 0:
        return f"valid table rejected:\n{r.stderr}"
    # The generic target: intersection, agreement on a fixed list in any
    # order, minimum, its own narrowing, and its own parameter default
    # replacing the family's.
    head = 'HardwareDecl h{"gfx1-generic", true, {"gfx1", "gfx2"}'
    if head not in r.tables:
        return "generic target missing or wrong members"
    gen_row = r.tables[r.tables.index(head):]
    gen_row = gen_row[:gen_row.find("t.hardware.push_back")]
    expect = ['Cell::makeCap("c", Value(StringList{"y"}))',
              'Cell::makeCap("w", Value(int64_t(32)))',
              'Cell::makeCap("l", Value(int64_t(64)))',
              'Cell::makeCap("f", Value(StringList{"p", "q"}))',
              'Cell::makeCap("k", Value(false))',
              'Cell::makeParam("b", "n", Value(int64_t(3)))']
    missing = [e for e in expect if e not in gen_row]
    if 'Cell::makeParam("b", "n", Value(int64_t(4)))' in gen_row:
        missing.append("the family's b.n=4 should be replaced by the target's b.n=3")
    default = 'HardwareDecl h{"default", false, {}, {}, {}, true}'
    if default not in r.tables:
        missing.append("the default hardware target is missing from the tables")
    elif 'Cell::makeCap("c", Value(StringList{}))' not in r.tables:
        missing.append("the default hardware target lost its empty list capability")
    return "; ".join(missing)


def check_real_tables(gen, data):
    options = sorted(str(p) for p in (Path(data) / "options").glob("*.yaml"))
    with tempfile.TemporaryDirectory() as d:
        r = subprocess.run([gen, str(Path(d) / "TablesData.inc"), str(Path(d) / "Keys.h"),
                            str(Path(data) / "hardware.yaml"), *options],
                           capture_output=True, text=True)
        return "" if r.returncode == 0 else f"real tables rejected:\n{r.stderr}"


def check_emitted(gen):
    # Emitted C++ stays valid for awkward input: a description ending in a
    # backslash or spanning lines must not break the next line of Keys.h, and
    # INT64_MIN needs its own spelling.
    odd = ENTRIES.replace("kind: option\ndescription: a",
                          'kind: option\ndescription: "first line\\nends with \\\\"')
    odd = odd.replace(PARAM_N, PARAM_N + "  - name: m\n    type: int\n"
                                         "    default_value: -9223372036854775808\n"
                                         "    description: m\n")
    r = run(gen, (odd, HARDWARE))
    if r.returncode:
        return "rejected: " + r.stderr
    lines = r.keys.splitlines()
    comment = [l for l in lines if l.startswith("/// first line")]
    problems = []
    if not comment or comment[0].endswith("\\") or 'inline const OptionKey A{"a"};' not in lines:
        problems.append("description breaks Keys.h")
    if "(-9223372036854775807 - 1)" not in r.tables:
        problems.append("INT64_MIN not spelled as (-9223372036854775807 - 1)")
    return "; ".join(problems)


def main():
    gen, data = sys.argv[1], sys.argv[2]
    failures = 0
    for name, check in [("valid table and generic derivation", check_valid),
                        ("emitted C++", check_emitted),
                        ("real tables", lambda g: check_real_tables(g, data))]:
        problem = check(gen)
        print(f"FAIL {name}: {problem}" if problem else f"ok   {name}")
        failures += bool(problem)
    for name, files, expected in CASES:
        r = run(gen, files)
        missing = [e for e in expected if e not in r.stderr]
        if r.returncode == 0 or missing:
            print(f"FAIL {name}: expected {missing or expected}, got rc={r.returncode}\n{r.stderr}")
            failures += 1
        else:
            print(f"ok   {name}: {r.stderr.strip().split('error: ', 1)[-1].splitlines()[0]}")
    print(f"{len(CASES) + 3} checks: " + ("PASSED" if not failures else f"FAILED ({failures})"))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
