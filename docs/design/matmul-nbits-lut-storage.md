<!--
Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
Licensed under the MIT License.
-->
# MatMulNBits LUT storage

**Date:** 2026-12-03
**Document Type:** Design
**Status:** Draft
**Related:** [Kernel design](custom_kernel_design.md), [Contribution rules](../../CONTRIBUTING.md)

## Overview

Measured MatMulNBits points repeat numeric shapes and categorical keys while
already sharing a geometry pool. Version 6 stores the repeated coordinates once
and keeps every category's independent measured config and point order.
The initiating user design request authorizes synchronized storage and reader
changes; this document records the design before implementation.

On the frozen qualified gfx1151 table, 5,266 points share 1,919 numeric shapes
across 24 categories. A real FlatBuffers prototype reduced 87,312 bytes to
40,044 bytes (54.14%). The other five tables reduced binary size by 43.14–44.26%.
These are prototype measurements; final sizes must include the latest qualified
data. Among 84 completed common GS32/64/128 keys in a partial sample, only 15
shared all three selections and 46 GS64 selections differed from both others.
Group sizes therefore retain independent assignments.

## Design

```mermaid
flowchart LR
    A[Measured logical points] --> B[Version 6 writer]
    B --> C[Numeric shape pool]
    B --> D[Ordered choices per full category]
    C --> E[Reader load]
    D --> E
    F[Version 4 or 5 points] --> E
    E --> G[Existing runtime point cache]
    G --> H[Interval then exact / nearest then fallback]
```

Shapes use M:uint16, K:uint16, N:uint32 in an 8-byte struct. Canonical numeric
ordering assigns IDs; at most 65,536 shapes are representable. Each full category
(phase, bits, group size, zero point, row stride) stores ordered 4-byte choices
(shape:uint16, config:ubyte). Missing categories remain missing. Config pool
indices, extended variants, provenance, metric weights, fallbacks and intervals
retain their values and order. Only independent categories may be reordered;
within-category order determines nearest ties and must survive conversion.

New root fields are appended, the MNAL identifier and enum values stay fixed,
and the schema-version default remains 4 for old omitted fields. New writers
explicitly emit 6. The reader accepts 4/5 legacy storage and 6 compact storage,
rejects mixed or structurally missing storage, and drops malformed point records
safely. Old readers reject version 6; readers and tables ship together.

The reader materializes each choice directly into the existing point cache once.
No extra persistent expanded array or query indirection is added. Interval
precedence, metric calculations, nearest tie handling and runtime validators
remain unchanged. Kernel arithmetic, dispatch and timing are outside this change.

Python tooling shares logical normalization and canonical packing. Unknown or
unrepresentable metadata fails explicitly rather than disappearing. Canonical
JSON compiles and decodes directly with the existing FlatBuffers compiler;
pack/unpack/repack and binary round trips preserve reproducible bytes.

## Testing

Owning host/runtime suites cover legacy 4/5, compact 6, malformed references and
categories, empty/mixed storage, zero dimensions, config indices 0/255 and shape
capacity. An independent frozen old-reader oracle is compared with the new C++
reader on original points, saved query inventories, interval endpoints/interiors,
nearest ties, validator rejection, fallbacks, misses and deterministic held-out
queries for all six actual tables. Metadata and each category's point sequence
are compared separately. Native ordinary-lookup tests follow the active GS64
job's terminal/resource reconciliation, with actual source/build/runtime/input
bindings. Storage reorganization requires no new ranking sweep.

## Related Documents

- [Kernel design](custom_kernel_design.md) describes kernel/runtime ownership.
- [Contribution rules](../../CONTRIBUTING.md) describe validation and AI attribution.
