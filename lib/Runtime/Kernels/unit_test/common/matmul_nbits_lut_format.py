# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
"""Lossless MatMulNBits logical points <-> versioned FlatBuffers JSON storage.

No ranking, pruning, config renumbering or nearest-neighbour policy lives here.
Independent category order is canonical; each category's point order is sacred.
"""
import copy
import json
import math
from pathlib import Path

VERSION = 6
CATEGORY = ('phase', 'bits', 'group_size', 'zero_point', 'row_stride')
ENUMS = {
    'phase': ('Any', 'Prefill', 'Decode', 'DecodeDp4a'),
    'bits': ('Any', 'B4', 'B8', 'B3', 'B2'),
    'group_size': ('Any', 'G16', 'G32', 'G64', 'G128', 'G256', 'G512'),
    'zero_point': ('Any', 'Symmetric', 'Asymmetric'),
    'row_stride': ('Any', 'Arrival', 'Padded'),
}
CONFIG = ('kind', 'bm16', 'bn16', 'swizzle', 'wt_m', 'wt_n', 'bk', 'fused', 'threads', 'tile_n')
POINT = CATEGORY + ('config', 'm', 'n', 'k')
FALLBACK = ('phase', 'bits', 'config')
EXTENDED = ('config', 'variant')
INTERVAL = CATEGORY + ('config', 'm_lo', 'm_hi', 'k', 'n')
ROOT = ('schema_version', 'gpu_arch', 'rocm_version', 'kernel_abi', 'model_key',
        'weight_m', 'weight_n', 'weight_k', 'configs', 'points', 'fallbacks',
        'extended_configs', 'm_intervals', 'shape_pool', 'point_groups')
DEFAULTS = dict(rocm_version=0, model_key='', weight_m=1.0, weight_n=1.0, weight_k=1.0)


def fields(value, allowed, label, required=()):
    if not isinstance(value, dict):
        raise ValueError(label + ' must be an object')
    unknown = set(value) - set(allowed)
    missing = set(required) - set(value)
    if unknown or missing:
        raise ValueError(f'{label}: unknown fields {sorted(unknown)}, missing fields {sorted(missing)}')


def array(doc, key):
    value = doc.get(key, [])
    if not isinstance(value, list):
        raise ValueError(key + ' must be an array')
    return value


def integer(value, maximum, label, minimum=0):
    if type(value) is not int or not minimum <= value <= maximum:
        raise ValueError(f'{label}: integer outside [{minimum}, {maximum}]: {value!r}')


def category(value):
    for key in CATEGORY:
        if value.get(key) not in ENUMS[key]:
            raise ValueError(f'unknown {key}: {value.get(key)!r}')
    if any(value[k] == 'Any' for k in CATEGORY[:-1]):
        raise ValueError('unclassified category')
    if (value['phase'] == 'Prefill') != (value['row_stride'] != 'Any'):
        raise ValueError('phase/row_stride mismatch')
    return tuple(value[k] for k in CATEGORY)


def shape(value):
    for key, maximum in (('m', 65535), ('k', 65535), ('n', 0xffffffff)):
        integer(value[key], maximum, key, 1)
    return value['m'], value['k'], value['n']


def normalize(document, strict_metadata=False):
    """Return a private logical flat document; accept legacy 4/5 or exclusive 6."""
    fields(document, ROOT, 'root')
    doc = copy.deepcopy(document)
    version = doc.get('schema_version', 4)
    if type(version) is not int or version not in (4, 5, VERSION):
        raise ValueError(f'unsupported schema_version {version!r}')
    for key in ('gpu_arch', 'kernel_abi', 'model_key'):
        if key in doc and not isinstance(doc[key], str):
            raise ValueError(key + ' must be a string')
    integer(doc.get('rocm_version', 0), 2**31 - 1, 'rocm_version', -2**31)
    for key in ('weight_m', 'weight_n', 'weight_k'):
        value = doc.get(key, 1.0)
        if type(value) not in (int, float) or not math.isfinite(value) or not 1.401298464324817e-45 <= value <= 3.4028234663852886e38:
            raise ValueError(key + ' must be a positive representable float32')
    for key in ('configs', 'fallbacks', 'extended_configs', 'm_intervals'):
        array(doc, key)
    configs = doc.get('configs', [])
    if len(configs) > 256:
        raise ValueError('config pool exceeds 256 entries')
    for c in configs:
        fields(c, CONFIG, 'config')
        if c.get('kind', 'None') not in ('None', 'Wmma', 'Gemv'):
            raise ValueError('unknown config kind')
        for k in CONFIG[1:]:
            integer(c.get(k, 0), 65535 if k == 'threads' else 255, 'config.' + k)
    for name, keys in (('fallbacks', FALLBACK), ('extended_configs', EXTENDED), ('m_intervals', INTERVAL)):
        for record in doc.get(name, []):
            fields(record, keys, name, keys)
            integer(record['config'], len(configs) - 1, name + '.config')
            if name == 'extended_configs':
                integer(record['variant'], 255, 'variant')
                continue
            for key in ('phase', 'bits'):
                if record[key] not in ENUMS[key][1:]:
                    raise ValueError(name + ': invalid ' + key)
            if name == 'm_intervals':
                category(record)
                integer(record['m_lo'], 65535, 'm_lo')
                integer(record['m_hi'], 65535, 'm_hi', record['m_lo'] + 1)
                integer(record['k'], 65535, 'interval.k', 1)
                integer(record['n'], 0xffffffff, 'interval.n', 1)
    if version == 4 and doc.get('m_intervals'):
        raise ValueError('m_intervals require explicit schema_version 5 or 6')
    if version in (4, 5):
        if 'shape_pool' in doc or 'point_groups' in doc or 'points' not in doc:
            raise ValueError('legacy storage requires points and forbids compact fields')
        points = array(doc, 'points')
    else:
        if 'points' in doc or 'shape_pool' not in doc or 'point_groups' not in doc:
            raise ValueError('version 6 requires exclusive shape_pool/point_groups storage')
        shapes = array(doc, 'shape_pool')
        if len(shapes) > 65536:
            raise ValueError('shape pool exceeds 65536 entries')
        for s in shapes:
            fields(s, ('m', 'k', 'n'), 'shape', ('m', 'k', 'n'))
            shape(s)
        points, seen = [], set()
        for g in array(doc, 'point_groups'):
            fields(g, CATEGORY + ('choices',), 'point group', CATEGORY + ('choices',))
            key = category(g)
            if key in seen:
                raise ValueError('duplicate point group ' + repr(key))
            seen.add(key)
            for c in array(g, 'choices'):
                fields(c, ('shape', 'config'), 'choice', ('shape', 'config'))
                integer(c['shape'], len(shapes) - 1, 'choice.shape')
                points.append({**dict(zip(CATEGORY, key)), 'config': c['config'], **shapes[c['shape']]})
        del doc['shape_pool'], doc['point_groups']
        doc['points'] = points
        # Internal flat tools use the legacy logical layout; 6 is storage-only.
        doc['schema_version'] = 5
    for p in points:
        # Existing native tools preserve logical-only annotations. The writer
        # refuses them explicitly because the FlatBuffers schema cannot store them.
        fields(p, POINT if strict_metadata else tuple(p), 'point', POINT)
        category(p)
        shape(p)
        integer(p['config'], len(configs) - 1, 'point.config')
    return doc


def pack(document):
    """Canonical v6 storage, preserving pool IDs and per-category sequences."""
    doc = normalize(document, strict_metadata=True)
    points = doc.pop('points')
    shapes = sorted({shape(p) for p in points})
    if len(shapes) > 65536:
        raise ValueError('shape pool exceeds 65536 entries')
    ids = {s: i for i, s in enumerate(shapes)}
    groups = {}
    for p in points:
        groups.setdefault(category(p), []).append(dict(shape=ids[shape(p)], config=p['config']))
    doc['schema_version'] = VERSION
    doc['shape_pool'] = [dict(zip(('m', 'k', 'n'), s)) for s in shapes]
    doc['point_groups'] = [dict(**dict(zip(CATEGORY, key)), choices=groups[key])
                           for key in sorted(groups, key=lambda ks: tuple(ENUMS[k].index(v) for k, v in zip(CATEGORY, ks)))]
    # Explicit scalar defaults and key order make flatc decode/recompile stable.
    for key, value in DEFAULTS.items():
        doc.setdefault(key, value)
    for name, keys in (('configs', CONFIG), ('fallbacks', FALLBACK),
                       ('extended_configs', EXTENDED), ('m_intervals', INTERVAL)):
        if name in doc:
            doc[name] = [{k: r.get(k, 'None' if k == 'kind' else 0) for k in keys} for r in doc[name]]
            if not doc[name] and name in ('extended_configs', 'm_intervals'):
                del doc[name]
    return {key: doc[key] for key in ROOT if key in doc}


def read(path):
    return normalize(json.loads(Path(path).read_text(encoding='utf-8')))


def write(path, document):
    # Preserve the existing table convention: one struct per readable line.
    # Expanding each scalar onto a separate line hides the actual assignments
    # in mechanical diffs and spends bytes on whitespace rather than data.
    doc = pack(document)
    def encode(value):
        return json.dumps(value, allow_nan=False)
    lines = ['{']
    for i, (key, value) in enumerate(doc.items()):
        suffix = ',' if i + 1 < len(doc) else ''
        if not isinstance(value, list):
            lines.append(' "' + key + '": ' + encode(value) + suffix)
            continue
        lines.append(' "' + key + '": [')
        for j, record in enumerate(value):
            comma = ',' if j + 1 < len(value) else ''
            if key != 'point_groups':
                lines.append('  ' + encode(record) + comma)
                continue
            metadata = {k: record[k] for k in CATEGORY}
            lines.append('  ' + encode(metadata)[:-1] + ', "choices": [')
            for c, choice in enumerate(record['choices']):
                lines.append('   ' + encode(choice) + (',' if c + 1 < len(record['choices']) else ''))
            lines.append('  ]}' + comma)
        lines.append(' ]' + suffix)
    lines.append('}')
    Path(path).write_text('\n'.join(lines) + '\n', encoding='utf-8')
