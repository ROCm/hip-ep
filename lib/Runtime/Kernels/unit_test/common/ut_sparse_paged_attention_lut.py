# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
"""SparsePagedAttention table adapter; the common native ranker owns timing."""
import math
import re

LEAF = 'dynamic_sparse_attention/paged/Xfp16_Wfp16_Yfp16'
OP = 'dynamic_sparse_attention'
INT_MAX = (1 << 31) - 1
PATTERN = re.compile(
    r'B(\d+)_H(\d+)_G(\d+)_D(\d+)_P(\d+)_S(\d+)_M(\d+)'
    r'_q([0-9+]+)_past([0-9+]+)_k(\d+)'
    r'_counts(full|half|one|zero|ragged|causal|-?\d+(?:\+-?\d+)*)'
    r'_indices(ordered|random|duplicates|invalid|shuffled)_map(identity|permuted|unmapped)'
    r'_alias([01])_scale([^_]+)_seed(\d+)_errornone_syncoff')


def shape(text):
    match = PATTERN.fullmatch(text)
    if not match:
        raise ValueError('malformed Sparse Page normal shape')
    b, h, g, d, p, s, m, q, past, k, counts, indices, page_map, alias, scale, seed = match.groups()
    values = list(map(int, (b, h, g, d, p, s, m, k, alias, seed)))
    b, h, g, d, p, s, m, k, alias, seed = values
    q, past = [int(x) for x in q.split('+')], [int(x) for x in past.split('+')]
    scale = float(scale)
    if (min(b, h, g, p, s, m) <= 0 or d not in (128, 256) or
            max(values[:-1] + q + past) > INT_MAX or seed > (1 << 32) - 1 or
            h % g or h // g > 16 or len(q) != b or len(past) != b or
            not 0 < sum(q) <= INT_MAX or (not math.isfinite(scale) or scale < 0)):
        raise ValueError('unsupported Sparse Page dimensions')
    if (h * d > INT_MAX or m * s > INT_MAX or p * s > INT_MAX or
            p * s * g * d * 2 > (1 << 32) - 1 or
            any(x + y > INT_MAX or (x + y + s - 1) // s > m for x, y in zip(q, past)) or
            sum((x + y + s - 1) // s for x, y in zip(q, past)) > p):
        raise ValueError('Sparse Page cache/table capacity overflow')
    if counts not in ('full', 'half', 'one', 'zero', 'ragged', 'causal'):
        explicit = [int(x) for x in counts.split('+')]
        if len(explicit) != sum(q) or any(x < -(1 << 31) or x > INT_MAX for x in explicit):
            raise ValueError('Sparse Page selected_counts must have T int32 entries')
    return dict(B=b, H=h, G=g, D=d, P=p, S=s, M=m, q=q, past=past, K=k,
                counts=counts, indices=indices, map=page_map, alias=alias, scale=scale,
                seed=seed, phase='Decode' if max(q) <= 1 else 'Prefill')


def split_capacity(d):
    rows, heads, selected = sum(d['q']), d['G'], d['K']
    if rows <= 0 or heads <= 0 or selected <= 32 or heads >= 256 or rows >= (256 + heads - 1) // heads:
        return 1
    blocks = rows * heads
    return min(128, (256 + blocks - 1) // blocks, (selected + 31) // 32)


def runtime_key(text):
    dimensions = shape(text)
    # K remains the indices row stride. This alias never reads GPU counts.
    capacity = dimensions['S'] * dimensions['M']
    return (f"b{dimensions['B']}_t{sum(dimensions['q'])}_h{dimensions['H']}"
            f"_g{dimensions['G']}_d{dimensions['D']}_s{dimensions['S']}"
            f"_k{dimensions['K']}_z{int(dimensions['scale'] == 0)}_c{capacity}")


def config(text, value):
    d = shape(text)
    if not isinstance(value, dict) or set(value) != {'waves', 'splits'}:
        raise ValueError('Sparse Page config must contain waves and splits')
    if any(type(x) is not int for x in value.values()):
        raise ValueError('Sparse Page config fields must be integers')
    if (value['waves'] not in ((4,) if d['D'] == 256 else (2,)) or
            not 0 <= value['splits'] <= split_capacity(d)):
        raise ValueError('Sparse Page config is uncompiled or exceeds workspace capacity')
    return dict(value)


def config_text(text, value):
    c = config(text, value)
    return f"waves={c['waves']};splits={c['splits'] or split_capacity(shape(text))}"


def parse_config(text, value):
    fields = value.split(';')
    try:
        pairs = [field.split('=') for field in fields]
        result = {key: int(v) for key, v in pairs}
    except (ValueError, TypeError):
        raise ValueError('malformed Sparse Page config') from None
    if len(result) != len(pairs):
        raise ValueError('duplicate Sparse Page config field')
    return config(text, result)


def header(doc):
    expected = dict(schema_version=1, kernel_abi='sparse_paged_fp16_pshd_v1',
                    op='sparse_paged_attention', layout='PSHD', dtype='Fp16')
    if any(doc.get(key) != value for key, value in expected.items()):
        raise ValueError('incompatible Sparse Page table header')
    if not re.fullmatch(r'gfx[0-9a-f]+|unmeasured', doc.get('gpu_arch', '')):
        raise ValueError('invalid Sparse Page GPU architecture')
    if not isinstance(doc.get('configs'), list) or not isinstance(doc.get('points'), list):
        raise ValueError('Sparse Page table needs config/point arrays')


def native_config(doc, point):
    index = point.get('config')
    if type(index) is not int or not 0 <= index < len(doc['configs']):
        raise ValueError('invalid Sparse Page config index')
    return config_text(point['shape'], doc['configs'][index])


def point_input(doc, point):
    d = shape(point['shape'])
    if point.get('phase') != d['phase'] or point.get('runtime_shape') != runtime_key(point['shape']):
        raise ValueError('Sparse Page phase/runtime alias does not match native shape')
    return dict(key='["' + point['shape'] + '"]', leaf=LEAF, shape=point['shape'],
                old_config=native_config(doc, point), point=point)


def inventory(doc):
    header(doc)
    out, seen, aliases = [], set(), {}
    for point in doc['points']:
        item = point_input(doc, point)
        if point['shape'] in seen:
            raise ValueError('ambiguous duplicate Sparse Page shape')
        seen.add(point['shape'])
        alias = point['runtime_shape']
        cfg = tuple(doc['configs'][point['config']][key] for key in ('waves', 'splits'))
        if alias in aliases and aliases[alias] != cfg:
            raise ValueError('conflicting Sparse Page winners share one capacity alias')
        aliases[alias] = cfg
        out.append(item)
    return out, []


def record_point(record):
    if record['leaf'] != LEAF:
        raise ValueError('Sparse Page leaf mismatch')
    text = record['shape']
    return dict(phase=shape(text)['phase'], shape=text, runtime_shape=runtime_key(text))


def update_points(doc, records):
    inventory(doc)
    by_shape = {p['shape']: p for p in doc['points']}
    seen, skipped = set(), []
    for record in records:
        try:
            point = record_point(record)
        except ValueError as error:
            skipped.append(dict(leaf=record['leaf'], shape=record['shape'], reason=str(error)))
            continue
        text = point['shape']
        if text in seen:
            raise ValueError('ambiguous duplicate Sparse Page rank key')
        seen.add(text)
        chosen = record['winner'] if record['insert_nondefault'] else 0
        selected = parse_config(text, record['candidates'][chosen]['config'])
        old = by_shape.get(text)
        if old is not None and config_text(text, selected) == native_config(doc, old):
            continue
        if selected not in doc['configs']:
            doc['configs'].append(selected)
        point['config'] = doc['configs'].index(selected)
        if old is None:
            doc['points'].append(point)
            by_shape[text] = point
        else:
            old.update(point)
    inventory(doc)  # Different input distributions must not silently overwrite an alias.
    return dict(updated=len(seen), skipped=skipped)
