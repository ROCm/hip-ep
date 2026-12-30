# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
"""Host-only JSON/CSV/native-input/import/report contract checks."""
import copy
import csv
import errno
import json
import os
from pathlib import Path
import subprocess
import shutil
import tempfile
import time
import unittest

import ut_lut_from_table as table
import ut_rank_tools as rank
import matmul_nbits_lut_format as nbits_format

HERE = Path(__file__).resolve().parent
AUTOTUNE = HERE.parents[1] / 'hip/autotune'


def synthetic(point, singleton=False):
    old = point['old_config']
    values = table.config_values(old)
    field = 'waves' if 'waves' in values else 'swizzle' if 'route' in values else 'bkv'
    values[field] += 1
    default = old if singleton else table.config_text(values)
    configs = [default] if singleton else [default, old]
    winner = 0 if singleton else 1
    means = [[1.] * 5] if singleton else [[1.] * 5, [.9] * 5]
    measurements = [dict(candidate=i, group_means_ms=v, group_gpu_ms=v, group_calls=[1] * 5,
                         versus_default=dict(groups=v, median=v[0])) for i, v in enumerate(means)]
    return dict(version='ut-rank-v3', policy='ut-adaptive-v3', leaf=point['leaf'], shape=point['shape'], default=0,
                candidates=[dict(config=c, cpu_correct=True, rel_l2=0.) for c in configs],
                phases=[dict(name='standard', measurements=measurements, excluded=[])],
                winner=winner, selected=winner, insert_nondefault=bool(winner), uncertain=False,
                decision_status='resolved', versus_default=measurements[winner]['versus_default'], wall_ms=10.)


def empty_page_table():
    """Private empty Page schema-2 document; production ships measured tables only."""
    return dict(schema_version=2, kernel_abi='paged_fp16_pshd_v2', gpu_arch='unmeasured', op='paged_attention',
                layout='PSHD', dtype='Fp16', model_key='representative-only', weight_m=1, weight_n=1, weight_k=1,
                fallbacks=[], configs=[], points=[], configs_v2=[], fallbacks_v2=[])


class TableTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self):
        # NFS can briefly retain an exited test executable as a .nfs file.
        # Retry only owned temporary cleanup; assertion failures still fail.
        for attempt in range(10):
            try:
                self.temp.cleanup()
                return
            except OSError as error:
                if error.errno not in (errno.ENOTEMPTY, errno.EBUSY) or attempt==9:
                    raise
                time.sleep(.1)


    def cli(self, op, *args, success=True):
        result = subprocess.run([os.environ.get('PYTHON', 'python3'), str(AUTOTUNE / op / 'scripts/update_lut.py'), *map(str, args)],
                                capture_output=True, text=True)
        if success:
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        else:
            self.assertNotEqual(result.returncode, 0)
        return result

    def test_sparse_page_capacity_alias_roundtrip_and_guards(self):
        import ut_sparse_paged_attention_lut as sparse
        shape = ('B1_H16_G2_D256_P36_S256_M32_q1_past8191_k2051_countsfull'
                 '_indicesrandom_mappermuted_alias1_scale0.0625_seed1223_errornone_syncoff')
        doc = dict(schema_version=1, kernel_abi='sparse_paged_fp16_pshd_v1',
                   gpu_arch='gfx1151', op='sparse_paged_attention', layout='PSHD',
                   dtype='Fp16', configs=[dict(waves=4, splits=0)], points=[])
        point = dict(shape=shape, phase='Decode', runtime_shape=sparse.runtime_key(shape), config=0)
        doc['points'].append(point)
        parsed, skipped = table.inventory(sparse.OP, doc)
        self.assertFalse(skipped)
        self.assertEqual(parsed[0]['old_config'], 'waves=4;splits=65')
        self.assertEqual(point['runtime_shape'], 'b1_t1_h16_g2_d256_s256_k2051_z0_c8192')
        self.assertEqual(sparse.runtime_key(shape.replace('countsfull', 'countshalf')), point['runtime_shape'])
        original = copy.deepcopy(doc)
        record = synthetic(parsed[0], singleton=True)
        table.update_points(sparse.OP, doc, [record])
        self.assertEqual(doc, original)
        for bad in ('waves=3;splits=1', 'waves=4;splits=66', 'waves=4;waves=4;splits=1'):
            with self.assertRaises(ValueError):
                sparse.parse_config(shape, bad)
        conflicting = copy.deepcopy(point)
        conflicting['shape'] = shape.replace('countsfull', 'countshalf')
        conflicting['config'] = 1
        doc['configs'].append(dict(waves=4, splits=32))
        doc['points'].append(conflicting)
        with self.assertRaisesRegex(ValueError, 'capacity alias'):
            table.inventory(sparse.OP, doc)

    def test_sparse_page_rank_import_uses_native_decision(self):
        import ut_sparse_paged_attention_lut as sparse
        shape = ('B1_H16_G2_D256_P36_S256_M32_q1_past8191_k2051_countsfull'
                 '_indicesrandom_mappermuted_alias1_scale0.0625_seed1223_errornone_syncoff')
        doc = dict(schema_version=1, kernel_abi='sparse_paged_fp16_pshd_v1', gpu_arch='gfx1151',
                   op='sparse_paged_attention', layout='PSHD', dtype='Fp16',
                   configs=[dict(waves=4, splits=65)], points=[])
        record = dict(leaf=sparse.LEAF, shape=shape, winner=1, insert_nondefault=False,
                      candidates=[dict(config='waves=4;splits=65'), dict(config='waves=4;splits=32')])
        table.update_points(sparse.OP, doc, [record])
        self.assertEqual(doc['points'][0]['config'], 0)
        record['insert_nondefault'] = True
        table.update_points(sparse.OP, doc, [record])
        self.assertEqual(doc['points'][0]['config'], 1)
        self.assertEqual(len(doc['configs']), 2)
        self.assertEqual(table.record_point(sparse.OP, record)['runtime_shape'], sparse.runtime_key(shape))
        with self.assertRaises(ValueError):
            sparse.shape(shape.replace('_q1_', '_q1+1_'))
        with self.assertRaises(ValueError):
            sparse.shape(shape.replace('countsfull', 'counts1+2'))

    def test_gqa_versioned_stream_preserves_legacy_and_window_keys(self):
        doc = dict(schema_version=9, configs=[dict(kind='Decode', use_wmma=0,
                   bkv=16, hb=0, qw=0, mt=0, nd=0)], points=[dict(phase='Decode',
                   head_dim='D256', kv_dtype='Fp16', num_heads=24, kv_num_heads=4,
                   batch=1, seq_q=1, seq_kv=2008, splits=32, config=0)])
        original = copy.deepcopy(doc)
        point = table.inventory('gqa', doc)[0][0]
        records = []
        for window in [0, 4096]:
            record = synthetic(point)
            record['shape'] += f'_win{window}' if window else ''
            record['candidates'][0]['config'] = point['old_config']
            record['candidates'][1]['config'] = 'route=stream;wmma=0;splits=5;bkv=0;hb=6;qw=0;mt=0;nd=0'
            records.append(record)
        table.update_points('gqa', doc, records, versioned=True)
        self.assertEqual(doc['points'], original['points'])
        self.assertEqual(doc['configs'][:1], original['configs'])
        self.assertEqual(doc['schema_version'], 10)
        self.assertEqual([p['local_window'] for p in doc['v2_points']], [0, 4096])
        points, skipped = table.inventory('gqa', doc, versioned=True)
        self.assertFalse(skipped)
        self.assertEqual(len(points), 2)
        self.assertNotEqual(points[0]['key'], points[1]['key'])
        self.assertTrue(points[1]['shape'].endswith('_win4096'))
        with self.assertRaisesRegex(ValueError, 'versioned'):
            table.update_points('gqa', original, records[:1])

    def test_gqa_versioned_slice_roundtrip_and_rejection(self):
        doc = dict(schema_version=9, configs=[dict(kind='Prefill', use_wmma=0,
                   bkv=32, hb=3, qw=0, mt=0, nd=2)], points=[dict(phase='PrefillV8x',
                   head_dim='D256', kv_dtype='Fp16', num_heads=24, kv_num_heads=4,
                   batch=1, seq_q=512, seq_kv=16384, splits=0, config=0)])
        point = table.inventory('gqa', doc)[0][0]
        record = synthetic(point)
        record['candidates'][0]['config'] = point['old_config']
        expected = 'slice=1;wmma=0;splits=0;bkv=32;hb=6;qw=0;mt=0;nd=2'
        record['candidates'][1]['config'] = expected
        table.update_points('gqa', doc, [record], versioned=True)
        points, skipped = table.inventory('gqa', doc, versioned=True)
        self.assertFalse(skipped)
        self.assertEqual(points[0]['old_config'], expected)
        self.assertEqual(points[0]['point']['splits'], 1)
        bad = copy.deepcopy(doc); bad['v2_points'][0]['local_window'] = 1024
        points, skipped = table.inventory('gqa', bad, versioned=True)
        self.assertFalse(points)
        self.assertIn('unsupported sliced', skipped[0]['reason'])

    def test_gqa_versioned_measured_default_preserves_legacy(self):
        # Native default and an installed legacy LUT answer can differ. A
        # measured default winner must be representable in the additive vector.
        doc = dict(schema_version=9, configs=[dict(kind='Prefill', use_wmma=0,
                   bkv=32, hb=2, qw=0, mt=0, nd=2)], points=[dict(phase='PrefillV8x',
                   head_dim='D256', kv_dtype='Fp16', num_heads=16, kv_num_heads=8,
                   batch=1, seq_q=392, seq_kv=392, splits=0, config=0)])
        original = copy.deepcopy(doc)
        point = table.inventory('gqa', doc)[0][0]
        record = synthetic(point, singleton=True)
        record['shape'] += '_win1024'
        expected = 'wmma=0;splits=0;bkv=16;hb=2;qw=0;mt=0;nd=2'
        record['candidates'][0]['config'] = expected
        table.update_points('gqa', doc, [record], versioned=True)
        self.assertEqual(doc['points'], original['points'])
        self.assertEqual(doc['configs'][:1], original['configs'])
        points, skipped = table.inventory('gqa', doc, versioned=True)
        self.assertFalse(skipped)
        self.assertEqual(len(points), 1)
        self.assertEqual(points[0]['old_config'], expected)
        self.assertEqual(points[0]['point']['local_window'], 1024)

    def test_paged_mrope_leaf_and_roundtrip(self):
        doc=empty_page_table()
        doc['gpu_arch']='gfx1151'
        doc['configs_v2']=[dict(splits=16,bkv=0,hb=0,qw=0,mt=0,nd=0),
                           dict(splits=0,bkv=32,hb=1,qw=2,mt=1,nd=0)]
        doc['points']=[]
        shapes=[]
        for phase,q,config in [('decode','1+0+1',0),('prefill','3+0+17',1)]:
            for layout in [0,1]:
                shape=(f'{phase}_B3_H6_G1_D128_P64_S17_M8_q{q}_past16+17+18'
                       f'_rope0_rD64_inter0_pos4096_scale0_win37_cap0_mappermuted_shared0_seed1119_errnone'
                       f'_mr{layout}_sec11+11+10_rs0.5_idsout-of-cache')
                shapes.append(shape)
                doc['points'].append(dict(phase=phase,shape=shape,config=config))
        points,skipped=table.inventory('paged_attention',doc)
        self.assertFalse(skipped)
        self.assertEqual(len(points),4)
        for point in points:
            parsed=table.paged_shape(point['shape'])
            self.assertTrue(parsed['mrope'])
            self.assertEqual(parsed['mrope_sections'],[11,11,10])
            self.assertEqual(parsed['mrope_scale'],0.5)
            self.assertEqual(parsed['position_mode'],'out-of-cache')
            self.assertEqual(point['leaf'],f"paged_attention/{parsed['phase']}/Xfp32_Wfp16_Yfp16_mrope")
        source=self.root/'mrope.json';source.write_text(json.dumps(doc))
        seed=self.root/'mrope.csv'
        self.cli('paged_attention','rank-seed','--from-lut',source,'--out',seed)
        with seed.open(newline='')as stream:
            self.assertEqual({r['leaf']for r in csv.DictReader(stream)},
                             {p['leaf']for p in points})
        records=[synthetic(p,singleton=True)for p in points]
        log=self.root/'mrope.log';log.write_text(''.join('UT_RANK '+json.dumps(r)+'\n'for r in records))
        output=self.root/'mrope-rebuilt.json'
        self.cli('paged_attention','rank-build','--base',source,'--rank-log',log,'--out',output)
        self.assertEqual(json.loads(output.read_text()),doc)
        self.cli('paged_attention','rank-report','--from-lut',output,'--rank-log',log,'--out',self.root/'mrope-report.csv')
        for old,new in [('_sec11+11+10','_sec11+11+11'),('_mr0_','_mr2_'),
                        ('_rs0.5_','_rsnan_'),('_rD64_','_rD256_'),
                        ('_rope0_','_rope1_'),('_idsout-of-cache','_idsunknown')]:
            with self.assertRaises(ValueError):table.paged_shape(shapes[0].replace(old,new))

    def test_paged_grouped_decode_import_and_runtime_aliases(self):
        shape=('decode_B1_H24_G4_D256_P515_S16_M512_q1_past8191'
               '_rope0_rD0_inter0_pos4096_scale0_win-1_cap0_mappermuted_shared0_seed1119_errnone')
        old='splits=16;bkv=0;hb=0;qw=0;mt=0;nd=0'
        for hb in (1,2,3):
            for splits in (0,1,16,64):
                text=f'splits={splits};bkv=0;hb={hb};qw=0;mt=0;nd=0'
                self.assertEqual(table.paged_config(shape,text)['hb'],hb)
        for invalid_shape,text in [
            (shape.replace('_D256_','_D128_'),'splits=4;bkv=0;hb=1;qw=0;mt=0;nd=0'),
            (shape.replace('_H24_','_H20_'),'splits=4;bkv=0;hb=2;qw=0;mt=0;nd=0'),
            (shape,'splits=4;bkv=0;hb=4;qw=0;mt=0;nd=0'),
            (shape,'splits=4;bkv=32;hb=2;qw=0;mt=0;nd=0'),
            (shape,'splits=4;bkv=0;hb=2;qw=1;mt=0;nd=0'),
            (shape,'splits=4;bkv=0;hb=2;qw=0;mt=1;nd=0'),
            (shape,'splits=4;bkv=0;hb=2;qw=0;mt=0;nd=2'),
        ]:
            with self.assertRaises(ValueError):table.paged_config(invalid_shape,text)
        self.assertEqual(table.paged_config(shape,'splits=16;bkv=0'),dict(splits=16,bkv=0))

        doc=empty_page_table()
        doc['gpu_arch']='gfx1151'
        doc['configs_v2']=[table.config_values(old)]
        doc['fallbacks_v2']=[table.config_values(old)]
        mrope=shape.replace('_rD0_','_rD256_')+'_mr1_sec43+43+42_rs1_idsdistinct'
        doc['points']=[dict(phase='decode',shape=s,config=0) for s in (shape,mrope)]
        points,skipped=table.inventory('paged_attention',doc)
        self.assertFalse(skipped)
        records=[]
        for point,hb in zip(points,(2,3)):
            winner=dict(point,old_config=f'splits=4;bkv=0;hb={hb};qw=0;mt=0;nd=0')
            record=synthetic(winner)
            record['candidates'][0]['config']=old
            records.append(record)
        source=self.root/'grouped-base.json';source.write_text(json.dumps(doc))
        log=self.root/'grouped.log';log.write_text(''.join('UT_RANK '+json.dumps(r)+'\n'for r in records))
        output=self.root/'grouped.json'
        self.cli('paged_attention','rank-build','--base',source,'--rank-log',log,
                 '--runtime-aliases','--out',output)
        deployed=json.loads(output.read_text())
        self.assertEqual(deployed['configs_v2'][0],doc['configs_v2'][0])
        self.assertEqual(deployed['fallbacks_v2'],doc['fallbacks_v2'])
        self.assertEqual(deployed['configs'],doc['configs'])
        self.assertEqual(deployed['fallbacks'],doc['fallbacks'])
        self.assertEqual([deployed['configs_v2'][p['config']]['hb']for p in deployed['points']],[2,3])
        self.assertEqual(len(table.validate_paged_runtime_aliases(deployed)),2)
        seed=self.root/'grouped.csv'
        self.cli('paged_attention','rank-seed','--from-lut',output,'--out',seed)
        self.cli('paged_attention','rank-report','--from-lut',output,'--rank-log',log,
                 '--out',self.root/'grouped-report.csv')
        points,skipped=table.inventory('paged_attention',deployed)
        self.assertFalse(skipped)
        log.write_text(''.join('UT_RANK '+json.dumps(synthetic(p,singleton=True))+'\n'for p in points))
        again=self.root/'grouped-again.json'
        self.cli('paged_attention','rank-build','--base',output,'--rank-log',log,'--out',again)
        self.assertEqual(json.loads(again.read_text()),deployed)

    def test_paged_deployable_runtime_aliases(self):
        doc=empty_page_table()
        doc['gpu_arch']='gfx1151'
        doc['configs_v2']=[dict(splits=0,bkv=32,hb=1,qw=2,mt=1,nd=0),
                           dict(splits=0,bkv=32,hb=2,qw=2,mt=1,nd=0)]
        base=('prefill_B3_H6_G1_D128_P64_S17_M8_q3+0+17_past16+17+18'
              '_rope0_rD0_inter0_pos4096_scale0_win-1_cap0_mappermuted_shared0_seed1119_errnone')
        mrope=base.replace('_rD0_','_rD64_')+'_mr1_sec11+11+10_rs0.5_idsout-of-cache'
        doc['points']=[dict(phase='prefill',shape=base,config=0),dict(phase='prefill',shape=mrope,config=0)]
        points,skipped=table.inventory('paged_attention',doc);self.assertFalse(skipped)
        records=[synthetic(p,singleton=True)for p in points]
        source=self.root/'alias-base.json';source.write_text(json.dumps(doc))
        log=self.root/'alias.log';log.write_text(''.join('UT_RANK '+json.dumps(r)+'\n'for r in records))
        output=self.root/'aliases.json'
        self.cli('paged_attention','rank-build','--base',source,'--rank-log',log,'--out',output,'--runtime-aliases')
        deployed=json.loads(output.read_text())
        expected=('prefill_model_b3_t20_h6_g1_d128_p64_s17_cols8_qbound0_kvbound0_lower0'
                  '_maxq17_maxkv35_window-1_rotary0_scale0.0883883_maxpos0_modelookup')
        self.assertEqual(deployed['points'][0]['runtime_shape'],expected)
        self.assertEqual(deployed['points'][1]['runtime_shape'],expected+'_mrope_r64_t11_h11_w10_layout1_scale0.5_rows4096')
        self.assertEqual([p['shape']for p in deployed['points']],[base,mrope])
        self.assertEqual(table.validate_paged_runtime_aliases(deployed).__len__(),2)
        again=self.root/'alias-preserved.json'
        self.cli('paged_attention','rank-build','--base',output,'--rank-log',log,'--out',again)
        self.assertEqual(json.loads(again.read_text()),deployed)
        with self.assertRaises(ValueError):
            table.record_point('paged_attention',dict(shape=mrope,leaf='paged_attention/prefill/Xfp16_Wfp16_Yfp16'))
        collision=copy.deepcopy(deployed)
        other=dict(collision['points'][0],shape=base.replace('_seed1119_','_seed1120_'),config=1)
        collision['points'].append(other)
        with self.assertRaises(ValueError):table.inventory('paged_attention',collision)
        collision['points'][-1]['config']=0
        self.assertEqual(len(table.inventory('paged_attention',collision)[0]),3)
        bad=copy.deepcopy(deployed);bad['points'][0]['runtime_shape']='prefill_model_stale'
        with self.assertRaises(ValueError):table.inventory('paged_attention',bad)
        capacity=copy.deepcopy(deployed)
        bound=expected.replace('_maxq17_maxkv35','_qupper20_kvlimit136')
        capacity['points'][0]['runtime_shape']=bound
        capacity['points'][1]['runtime_shape']=bound+'_mrope_r64_t11_h11_w10_layout1_scale0.5_rows4096'
        self.assertEqual(len(table.validate_paged_runtime_aliases(capacity)),2)
        bad=copy.deepcopy(capacity);bad['points'][0]['runtime_shape']=bound.replace('_kvlimit136','_kvlimit135')
        with self.assertRaises(ValueError):table.inventory('paged_attention',bad)
        collision=copy.deepcopy(capacity)
        collision['points'].append(dict(collision['points'][0],shape=base.replace('_seed1119_','_seed1120_'),config=1))
        with self.assertRaises(ValueError):table.inventory('paged_attention',collision)
        phase=copy.deepcopy(doc)
        phase['points'][0]['shape']=base.replace('_q3+0+17_','_q1+0+0_')
        recipe=table.point_input('paged_attention',phase,phase['points'][0])
        receipt=table.add_paged_runtime_aliases(phase,[dict(shape=recipe['shape'],leaf=recipe['leaf'])])
        self.assertEqual(len(receipt['skipped']),1)

    def test_paged_native_candidate_alignment(self):
        # Mirrors gqa_kernel.hip pagedConfigs: D256 window prefill, the
        # six-head v8x layout, sliced prefill and streaming decode tuples.
        def shape(phase, h=24, g=4, d=256, p=85, q=512, past=17408, win=-1):
            return (f'{phase}_B1_H{h}_G{g}_D{d}_P{p}_S256_M{p}_q{q}_past{past}_rope0_rD0_inter0_pos4096'
                    f'_scale0.0625_win{win}_cap0_mappermuted_shared0_seed1218_errnone')
        long_prefill, short_prefill = shape('prefill'), shape('prefill', p=20, past=1024)
        window_prefill = shape('prefill', h=16, g=8, p=27, q=2283, past=0, win=1024)
        self.assertEqual(table.paged_shape(window_prefill)['window'], 1024)
        self.assertEqual(table.paged_prefill_slices(table.paged_shape(long_prefill)), 3)
        self.assertEqual(table.paged_prefill_slices(table.paged_shape(short_prefill)), 1)
        self.assertEqual(table.paged_prefill_slices(table.paged_shape(window_prefill)), 1)
        for text in ['splits=0;bkv=32;hb=2;qw=0;mt=1;nd=2', 'splits=1;bkv=32;hb=3;qw=0;mt=1;nd=2',
                     'splits=0;bkv=16;hb=6;qw=0;mt=1;nd=2', 'splits=1;bkv=32;hb=6;qw=0;mt=1;nd=2',
                     'splits=1;bkv=16;hb=2;qw=0;mt=1;nd=4']:
            self.assertEqual(table.paged_config(long_prefill, text)['mt'], 1)
        for text in ['splits=0;bkv=32;hb=2;qw=0;mt=1;nd=2', 'splits=0;bkv=32;hb=2;qw=0;mt=1;nd=4']:
            self.assertEqual(table.paged_config(window_prefill, text)['nd'], int(text[-1]))
        for subject, text in [(short_prefill, 'splits=1;bkv=32;hb=2;qw=0;mt=1;nd=2'),
                              (window_prefill, 'splits=1;bkv=32;hb=2;qw=0;mt=1;nd=2'),
                              (window_prefill, 'splits=0;bkv=32;hb=6;qw=0;mt=1;nd=2'),
                              (long_prefill, 'splits=0;bkv=32;hb=6;qw=0;mt=1;nd=4'),
                              (long_prefill, 'splits=0;bkv=64;hb=2;qw=0;mt=1;nd=2'),
                              (long_prefill, 'splits=2;bkv=32;hb=2;qw=0;mt=1;nd=2')]:
            with self.assertRaises(ValueError): table.paged_config(subject, text)
        d128 = long_prefill.replace('_D256_', '_D128_')
        self.assertEqual(table.paged_config(d128, 'splits=1;bkv=32;hb=2;qw=0;mt=1;nd=2')['splits'], 1)
        with self.assertRaises(ValueError): table.paged_config(d128, 'splits=0;bkv=32;hb=6;qw=0;mt=1;nd=2')
        with self.assertRaises(ValueError):
            table.paged_config(d128.replace('_win-1_', '_win64_'), 'splits=0;bkv=32;hb=2;qw=0;mt=1;nd=2')
        decode = shape('decode', q=1, past=18460)
        for text in ['splits=5;bkv=8;hb=6;qw=0;mt=1;nd=0', 'splits=1;bkv=8;hb=6;qw=0;mt=1;nd=0',
                     'splits=64;bkv=0;hb=3;qw=0;mt=0;nd=0', 'splits=0;bkv=0;hb=0;qw=0;mt=0;nd=0']:
            self.assertIn('hb', table.paged_config(decode, text))
        gemma = shape('decode', h=16, g=8, q=1, past=455, p=20, win=1024)
        self.assertEqual(table.paged_config(gemma, 'splits=3;bkv=8;hb=2;qw=0;mt=1;nd=0')['hb'], 2)
        d128_decode = decode.replace('_D256_', '_D128_')
        self.assertEqual(table.paged_config(d128_decode, 'splits=20;bkv=16;hb=6;qw=0;mt=1;nd=0')['bkv'], 16)
        for subject, text in [(decode, 'splits=5;bkv=8;hb=2;qw=0;mt=1;nd=0'),
                              (decode, 'splits=5;bkv=16;hb=6;qw=0;mt=1;nd=0'),
                              (decode, 'splits=0;bkv=8;hb=6;qw=0;mt=1;nd=0'),
                              (decode, 'splits=3;bkv=0;hb=2;qw=0;mt=0;nd=0'),
                              (decode, 'splits=5;bkv=0'),
                              (decode.replace('_D256_', '_D96_'), 'splits=5;bkv=8;hb=6;qw=0;mt=1;nd=0'),
                              (decode.replace('_P85_S256_M85_', '_P2_S16_M2_').replace('past18460', 'past30'),
                               'splits=3;bkv=8;hb=6;qw=0;mt=1;nd=0')]:
            with self.assertRaises(ValueError): table.paged_config(subject, text)
        tiny = decode.replace('_P85_S256_M85_', '_P2_S16_M2_').replace('past18460', 'past30')
        self.assertEqual(table.paged_config(tiny, 'splits=2;bkv=8;hb=6;qw=0;mt=1;nd=0')['splits'], 2)
        with self.assertRaises(ValueError): table.paged_shape(decode.replace('_D256_', '_D512_'))

    def test_paged_capacity_alias_family(self):
        doc = empty_page_table()
        doc['gpu_arch'] = 'gfx1151'
        doc['configs_v2'] = [dict(splits=0, bkv=0, hb=3, qw=0, mt=0, nd=0)]
        base = ('decode_B1_H24_G4_D256_P20_S256_M20_q1_past{}_rope0_rD0_inter0_pos4096'
                '_scale0.0625_win-1_cap0_mappermuted_shared0_seed1218_errnone')
        shapes = [base.format(past) for past in (2007, 2070, 2133)]
        doc['points'] = [dict(phase='decode', shape=s, config=0) for s in shapes]
        points, skipped = table.inventory('paged_attention', doc)
        self.assertFalse(skipped)
        winners = ['splits=5;bkv=8;hb=6;qw=0;mt=1;nd=0'] * 3
        def build(name, winners, capacity):
            records = []
            for point, winner in zip(points, winners):
                record = synthetic(dict(point, old_config=winner))
                record['candidates'][0]['config'] = 'splits=0;bkv=0;hb=3;qw=0;mt=0;nd=0'
                records.append(record)
            source = self.root / (name + '-base.json'); source.write_text(json.dumps(doc))
            log = self.root / (name + '.log'); log.write_text(''.join('UT_RANK ' + json.dumps(r) + '\n' for r in records))
            listed = self.root / (name + '.txt'); listed.write_text('\n'.join(capacity) + '\n')
            output = self.root / (name + '.json')
            return output, self.cli('paged_attention', 'rank-build', '--base', source, '--rank-log', log, '--out', output,
                                    '--runtime-aliases', '--capacity-aliases', listed, success=bool(capacity is not None and name != 'conflict'))
        output, _ = build('family', winners, [shapes[0]])
        deployed = json.loads(output.read_text())
        capacity = ('decode_model_b1_t1_h24_g4_d256_p20_s256_cols20_qbound0_kvbound0_lower0_qupper1_kvlimit5120'
                    '_window-1_rotary0_scale0.0625_maxpos0_modelookup')
        self.assertEqual(deployed['points'][0]['runtime_shape'], capacity)
        self.assertEqual(deployed['points'][1]['runtime_shape'], table.paged_runtime_key(shapes[1]))
        self.assertEqual(len(table.validate_paged_runtime_aliases(deployed)), 3)
        build('conflict', [winners[0], winners[0], 'splits=8;bkv=0;hb=3;qw=0;mt=0;nd=0'], [shapes[0]])
        unmeasured = self.root / 'unmeasured.txt'; unmeasured.write_text(shapes[0].replace('past2007', 'past9') + '\n')
        self.cli('paged_attention', 'rank-build', '--base', self.root / 'family-base.json', '--rank-log',
                 self.root / 'family.log', '--out', self.root / 'x.json', '--runtime-aliases',
                 '--capacity-aliases', unmeasured, success=False)
        self.cli('paged_attention', 'rank-build', '--base', self.root / 'family-base.json', '--rank-log',
                 self.root / 'family.log', '--out', self.root / 'y.json', '--capacity-aliases', unmeasured, success=False)

    def test_paged_exact_ragged_roundtrip(self):
        doc=empty_page_table()
        doc.update(schema_version=1,kernel_abi='paged_fp16_pshd_v1');doc.pop('configs_v2',None);doc.pop('fallbacks_v2',None)
        shapes=[
          'decode_B3_H8_G2_D128_P64_S17_M8_q1+0+1_past16+17+18_rope0_rD0_inter0_pos4096_scale0_win-1_cap0_mappermuted_shared0_seed1119_errnone',
          'prefill_B3_H8_G2_D128_P64_S17_M8_q3+0+17_past16+17+18_rope0_rD0_inter0_pos4096_scale0_win-1_cap0_mappermuted_shared0_seed1119_errnone']
        doc['gpu_arch']='gfx1150';doc['configs']=[dict(splits=16,bkv=0),dict(splits=0,bkv=32),dict(splits=16,bkv=0)]
        doc['points']=[dict(phase='decode',shape=shapes[0],config=2),dict(phase='prefill',shape=shapes[1],config=1)]
        doc['model_key']='preserve-existing-order-and-duplicate-index';doc['weight_m']=2.25
        doc['fallbacks']=[dict(splits=16,bkv=0)]
        source=self.root/'paged-base.json';source.write_text(json.dumps(doc))
        seed=self.root/'paged.csv';self.cli('paged_attention','rank-seed','--from-lut',source,'--out',seed)
        points,skipped=table.inventory('paged_attention',doc);self.assertFalse(skipped)
        records=[synthetic(p,singleton=True) for p in points]
        log=self.root/'paged.log';log.write_text(''.join('UT_RANK '+json.dumps(r)+'\n' for r in records))
        output=self.root/'paged-rebuilt.json';self.cli('paged_attention','rank-build','--base',source,'--rank-log',log,'--out',output)
        self.assertEqual(json.loads(output.read_text()),doc)
        self.cli('paged_attention','rank-report','--from-lut',source,'--rank-log',log,'--out',self.root/'paged-report.csv')
        self.assertEqual(table.paged_shape(shapes[0])['q'],[1,0,1])
        self.assertEqual(table.paged_shape(shapes[1])['past'],[16,17,18])
        for invalid in ['splits=65;bkv=0','splits=16;bkv=32','splits=1;bkv=0;extra=1']:
            with self.assertRaises(ValueError):table.paged_config(shapes[0],invalid)
        for key,value in [('op','gqa'),('layout','BNSD'),('kernel_abi','stale'),('schema_version',99)]:
            bad=copy.deepcopy(doc);bad[key]=value
            with self.assertRaises(ValueError):table.inventory('paged_attention',bad)
        bad=copy.deepcopy(doc);bad['points'].append(dict(bad['points'][0]))
        with self.assertRaises(ValueError):table.inventory('paged_attention',bad)
        bad=copy.deepcopy(doc);bad['points'][0]['shape']=shapes[0].replace('_q1+0+1','_q2+0+1')
        points,skipped=table.inventory('paged_attention',bad);self.assertEqual(len(skipped),1)

        migrated,receipt=table.migrate_paged_v1(doc)
        self.assertEqual(migrated['configs'],doc['configs'])
        self.assertEqual(migrated['points'],doc['points'])
        self.assertFalse(receipt['remapped'])
        self.assertEqual(migrated['configs_v2'][0],dict(splits=16,bkv=0,hb=0,qw=0,mt=0,nd=0))
        points,skipped=table.inventory('paged_attention',migrated);self.assertFalse(skipped)
        source2=self.root/'paged-v2.json';source2.write_text(json.dumps(migrated))
        records=[synthetic(p,singleton=True) for p in points]
        log2=self.root/'paged-v2.log';log2.write_text(''.join('UT_RANK '+json.dumps(r)+'\n' for r in records))
        output2=self.root/'paged-v2-rebuilt.json';self.cli('paged_attention','rank-build','--base',source2,'--rank-log',log2,'--out',output2)
        self.assertEqual(json.loads(output2.read_text()),migrated)
        for text in ['splits=0;bkv=64;hb=4;qw=1;mt=2;nd=0','splits=0;bkv=32;hb=3;qw=1;mt=1;nd=0']:
            with self.assertRaises(ValueError):table.paged_config(shapes[1],text)
        self.assertEqual(table.paged_config(shapes[1],'splits=0;bkv=64;hb=4;qw=2;mt=1;nd=0')['qw'],2)
        # A previously absent v2 winner must enter the versioned pool once,
        # for both an existing point and a new exact key. Legacy fields survive.
        inserted=copy.deepcopy(migrated)
        new_point=copy.deepcopy(points[0])
        new_point['old_config']='splits=1;bkv=0;hb=0;qw=0;mt=0;nd=0'
        extra_point=copy.deepcopy(new_point)
        extra_point['shape']=extra_point['shape'].replace('_seed1119_', '_seed1120_')
        new_log=self.root/'paged-v2-new-winner.log'
        new_log.write_text(''.join('UT_RANK '+json.dumps(synthetic(p,singleton=True))+'\n'
                                   for p in [new_point,extra_point]))
        new_output=self.root/'paged-v2-new-winner.json'
        self.cli('paged_attention','rank-build','--base',source2,'--rank-log',new_log,'--out',new_output)
        inserted=json.loads(new_output.read_text())
        self.assertEqual(inserted['configs'],migrated['configs'])
        self.assertEqual(inserted['fallbacks'],migrated['fallbacks'])
        self.assertEqual(inserted['configs_v2'][:-1],migrated['configs_v2'])
        self.assertEqual(inserted['configs_v2'][-1],dict(splits=1,bkv=0,hb=0,qw=0,mt=0,nd=0))
        self.assertEqual(inserted['points'][1],migrated['points'][1])
        index=len(migrated['configs_v2'])
        self.assertEqual(inserted['points'][0]['config'],index)
        self.assertEqual(inserted['points'][-1]['config'],index)
        self.assertEqual(inserted['model_key'],migrated['model_key'])
        self.assertEqual(inserted['weight_m'],migrated['weight_m'])
        self.assertFalse(table.inventory('paged_attention',inserted)[1])
        again=self.root/'paged-v2-repeat-winner.json'
        self.cli('paged_attention','rank-build','--base',new_output,'--rank-log',new_log,'--out',again)
        self.assertEqual(json.loads(again.read_text()),inserted)
        print('ROUNDTRIP paged_attention: exact ragged keys, duplicate indices, fields/order preserved PASS')

    def test_full_existing_tables_roundtrip(self):
        for op in ('matmul_nbits', 'gqa', 'gemm', 'paged_attention'):
            source = AUTOTUNE / op / 'lut/gfx1151.json'
            doc = table.read_table(source)
            csv_path = self.root / (op + '.csv')
            self.cli(op, 'rank-seed', '--from-lut', source, '--out', csv_path)
            rows = rank.read_csv(csv_path)
            seed = json.loads(csv_path.with_suffix('.seed.json').read_text())
            points = seed['selected']
            self.assertEqual(len(points) + len(seed['skipped']), len(doc['points']))
            self.assertEqual({(r['leaf'], r['shape']) for r in rows}, {(p['leaf'], p['shape']) for p in points})
            by_id = {}
            for row in rows:
                by_id.setdefault((row['leaf'], row['shape']), []).append(row['config'])
            evidence_points = []
            for point in points:
                requests = by_id[point['leaf'], point['shape']]
                self.assertEqual(requests, ['default', point['old_config']])
                evidence_points.append(dict(point, old_config=requests[1]))
            log = self.root / (op + '.log')
            log.write_text(''.join('UT_RANK ' + json.dumps(synthetic(p, i % 7 == 0)) + '\n' for i, p in enumerate(evidence_points)))
            self.assertEqual(len(rank.evidence([log])), len(points))
            output = self.root / (op + '-rebuilt.json')
            self.cli(op, 'rank-build', '--base', source, '--rank-log', log, '--out', output)
            self.assertEqual(json.loads(output.read_text()), nbits_format.pack(doc) if op == 'matmul_nbits' else doc)
            print(f'ROUNDTRIP {op}: {len(points)} representable, {len(seed["skipped"])} skipped, full JSON equality PASS')

    def test_compact_real_tables_and_flatc_roundtrip(self):
        flatc = os.environ.get('FLATC') or shutil.which('flatc')
        for source in sorted((AUTOTUNE / 'matmul_nbits/lut').glob('*.json')):
            logical = table.read_table(source)
            packed = nbits_format.pack(logical)
            restored = nbits_format.normalize(packed)
            def sequences(doc):
                groups = {}
                for p in doc['points']:
                    groups.setdefault(tuple(p[k] for k in nbits_format.CATEGORY), []).append(p)
                return groups
            self.assertEqual(sequences(restored), sequences(logical))
            for key in ('configs', 'fallbacks', 'extended_configs', 'm_intervals',
                        'kernel_abi', 'model_key', 'gpu_arch', 'rocm_version',
                        'weight_m', 'weight_n', 'weight_k'):
                self.assertEqual(restored.get(key), logical.get(key))
            self.assertEqual(nbits_format.pack(restored), packed)
            output = self.root / source.name
            nbits_format.write(output, logical)
            self.assertEqual(json.loads(output.read_text()), packed)
            self.cli('matmul_nbits', 'validate', '--from-lut', output)
            if not flatc:
                continue
            binary = output.with_suffix('.fb')
            self.cli('matmul_nbits', 'compile', '--out', output, '--flatc', flatc)
            if json.loads(source.read_text()).get('schema_version', 4) == 6:
                self.assertEqual(binary.read_bytes(), source.with_suffix('.fb').read_bytes())
            decoded = self.root / (source.stem + '-decoded')
            decoded.mkdir()
            schema = AUTOTUNE / 'matmul_nbits/matmul_nbits_autotune.fbs'
            result = subprocess.run([flatc, '--json', '--strict-json', '--defaults-json',
                                     '-o', str(decoded), str(schema), '--', str(binary)],
                                    capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            decoded_json = decoded / source.name
            self.assertEqual(nbits_format.pack(json.loads(decoded_json.read_text())), packed)
            self.cli('matmul_nbits', 'compact', '--from-lut', decoded_json, '--out', decoded_json)
            self.cli('matmul_nbits', 'compile', '--out', decoded_json, '--flatc', flatc)
            self.assertEqual(binary.read_bytes(), decoded_json.with_suffix('.fb').read_bytes())
        if not flatc:
            print('flatc wire roundtrip not run: set FLATC to the maintained compiler')

    def test_compact_rejects_malformed_and_unrepresentable(self):
        doc = table.read_table(AUTOTUNE / 'matmul_nbits/lut/gfx1151.json')
        doc['points'] = doc['points'][:2]
        packed = nbits_format.pack(doc)
        for mutate in (
            lambda d: d.update(points=[]),
            lambda d: d.update(schema_version=5),
            lambda d: d.update(shape_pool=None),
            lambda d: d.update(point_groups=None),
            lambda d: d['point_groups'][0].update(choices=None),
            lambda d: d['point_groups'][0].update(bits='Unknown'),
            lambda d: d['point_groups'][0]['choices'][0].update(shape=65536),
            lambda d: d['point_groups'][0]['choices'][0].update(config=256),
            lambda d: d['shape_pool'][0].update(m=0),
            lambda d: d['shape_pool'][0].update(k=65536),
            lambda d: d['shape_pool'][0].update(n=2**32),
            lambda d: d['point_groups'].append(copy.deepcopy(d['point_groups'][0])),
            lambda d: d.update(unknown_metadata='must not disappear'),
            lambda d: d.update(weight_m=0),
            lambda d: d.update(weight_n=float('nan')),
            lambda d: d.update(rocm_version=2**31),
            lambda d: d['fallbacks'][0].update(config=256),
            lambda d: d['fallbacks'][0].update(bits='Any'),
            lambda d: d['extended_configs'][0].update(variant=256),
            lambda d: d['m_intervals'][0].update(m_hi=65536),
        ):
            bad = copy.deepcopy(packed)
            mutate(bad)
            with self.assertRaises(ValueError):
                nbits_format.pack(bad)
        annotated = copy.deepcopy(doc)
        annotated['points'][0]['extra_annotation'] = 'retain in logical tooling'
        self.assertEqual(nbits_format.normalize(annotated), annotated)
        with self.assertRaisesRegex(ValueError, 'extra_annotation'):
            nbits_format.pack(annotated)
        empty = copy.deepcopy(packed)
        empty.update(shape_pool=[], point_groups=[])
        self.assertEqual(nbits_format.normalize(empty)['points'], [])
        doc['configs'] = [copy.deepcopy(doc['configs'][0]) for _ in range(256)]
        doc['points'][0]['config'] = 255
        self.assertEqual(nbits_format.normalize(nbits_format.pack(doc))['points'][0]['config'], 255)
        doc['points'][0]['config'] = 0
        self.assertEqual(nbits_format.normalize(nbits_format.pack(doc))['points'][0]['config'], 0)
        point = dict(doc['points'][0], m=1, k=1)
        doc['points'] = [dict(point, n=i + 1) for i in range(65536)]
        full = nbits_format.pack(doc)
        self.assertEqual(full['point_groups'][0]['choices'][-1]['shape'], 65535)
        self.assertEqual(len(nbits_format.normalize(full)['points']), 65536)
        doc['points'].append(dict(point, n=65537))
        with self.assertRaisesRegex(ValueError, '65536'):
            nbits_format.pack(doc)

    def test_sampling_filters_and_keys(self):
        for op in ('matmul_nbits', 'gqa', 'gemm'):
            source = AUTOTUNE / op / 'lut/gfx1151.json'
            outputs = [self.root / (op + str(i) + '.csv') for i in range(2)]
            for out in outputs:
                self.cli(op, 'rank-seed', '--from-lut', source, '--sample', 20, '--seed', 111313, '--priority', '--out', out)
            self.assertEqual(outputs[0].read_bytes(), outputs[1].read_bytes())
            rows = rank.read_csv(outputs[0])
            self.assertEqual(len({(r['leaf'], r['shape']) for r in rows}), 20)
            self.assertTrue(all(r['priority'] == '1' for r in rows))
            points = json.loads(outputs[0].with_suffix('.seed.json').read_text())['selected']
            keys = self.root / 'keys.txt'
            keys.write_text(points[0]['key'] + '\n')
            out = self.root / 'filtered.csv'
            self.cli(op, 'rank-seed', '--from-lut', source, '--keys', keys, '--leaf', points[0]['leaf'], '--out', out)
            self.assertEqual({r['shape'] for r in rank.read_csv(out)}, {points[0]['shape']})
            self.cli(op, 'rank-seed', '--from-lut', source, '--rank-phase', 'decode', '--dtype', 'fp16', '--sample', 4, '--out', out)
            selected = json.loads(out.with_suffix('.seed.json').read_text())['selected']
            self.assertTrue(all(p['point']['phase'] in ('GemvNt', 'GemvNn') if op == 'gemm' else p['point']['phase'] == 'Decode' for p in selected))

    def test_catalog_default_dedup_and_append(self):
        source = AUTOTUNE / 'gqa/lut/gfx1151.json'
        p = table.inventory('gqa', table.read_table(source))[0][0]
        keys = self.root / 'keys.txt'
        keys.write_text(p['key'] + '\n')
        log = self.root / 'catalog.log'
        log.write_text('UT_CANDIDATES ' + json.dumps(dict(leaf=p['leaf'], shape=p['shape'], default=p['old_config'],
            configs=[dict(request='id=1', final=p['old_config']), dict(request='id=2', final='other'), dict(request='id=3', final='other')])) + '\n')
        out = self.root / 'candidates.csv'
        self.cli('gqa', 'rank-seed', '--from-lut', source, '--keys', keys, '--with-catalog', '--catalog', log, '--out', out)
        self.assertEqual([r['config'] for r in rank.read_csv(out)], ['default', 'id=2'])

    def test_gemm_catalog_and_reference_aliases(self):
        source = AUTOTUNE / 'gemm/lut/gfx1151.json'
        point = table.inventory('gemm', table.read_table(source))[0][0]
        keys = self.root / 'keys.txt'
        keys.write_text(point['key'] + '\n')
        log = self.root / 'catalog.log'
        catalog = dict(leaf=point['leaf'], shape=point['shape'], default='canonical',
                       configs=[dict(request='id=0', final='canonical', geometry=point['old_config']),
                                dict(request='id=1', final='other', geometry='other')])
        log.write_text('UT_CANDIDATES ' + json.dumps(catalog) + '\n')
        output = self.root / 'seed.csv'
        self.cli('gemm', 'rank-seed', '--from-lut', source, '--keys', keys, '--with-catalog', '--catalog', log, '--out', output)
        self.assertEqual([r['config'] for r in rank.read_csv(output)], ['default', 'id=1'])
        evidence = self.root / 'rank.log'
        evidence.write_text('UT_RANK ' + json.dumps(synthetic(point)) + '\n')
        reference = self.root / 'reference.csv'
        self.cli('gemm', 'rank-reference-candidates', '--catalog', log, '--rank-log', evidence, '--out', reference)
        self.assertEqual([r['config'] for r in rank.read_csv(reference)], ['default', 'id=0'])

    def test_invalid_and_unsupported_inputs(self):
        source = AUTOTUNE / 'matmul_nbits/lut/gfx1151.json'
        self.cli('matmul_nbits', 'rank-seed', '--from-lut', source.with_suffix('.fb'), '--out', self.root / 'bad.csv', success=False)
        self.cli('matmul_nbits', 'rank-seed', '--from-lut', source, '--sample', 99999, '--out', self.root / 'bad.csv', success=False)
        doc = table.read_table(source)
        points, skipped = table.inventory('matmul_nbits', doc)
        self.assertEqual(len(skipped), 163)
        self.assertEqual({s['reason'] for s in skipped}, {'DecodeDp4a activation/entry is not covered by these leaves'})
        bad = copy.deepcopy(doc)
        bad['points'].append(copy.deepcopy(bad['points'][0]))
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            table.inventory('matmul_nbits', bad)
        record = synthetic(points[0])
        record['phases'][0]['measurements'][1]['versus_default']['median'] = .8
        log = self.root / 'bad.log'
        log.write_text('UT_RANK ' + json.dumps(record) + '\n')
        with self.assertRaisesRegex(ValueError, 'paired ratios'):
            rank.evidence([log])

    def test_padded_entry_keeps_its_key(self):
        doc = table.read_table(AUTOTUNE / 'matmul_nbits/lut/gfx1151.json')
        point = next(p for p in doc['points'] if p['row_stride'] == 'Padded')
        native = table.point_input('matmul_nbits', doc, point)
        self.assertTrue(native['shape'].endswith(f"_padrow_p{point['k'] // 2 + 128}"))
        imported = table.record_point('matmul_nbits', synthetic(native))
        self.assertEqual(table.table_key('matmul_nbits', imported), table.table_key('matmul_nbits', point))
        with self.assertRaisesRegex(ValueError, 'FP16/W4'):
            table.point_input('matmul_nbits', doc, point, activation='fp32')
        partial = dict(point, k=point['k'] + 1)
        with self.assertRaisesRegex(ValueError, 'complete quantization groups'):
            table.point_input('matmul_nbits', doc, partial)

    def test_preserves_duplicate_config_index_and_fields(self):
        for op in ('matmul_nbits', 'gqa', 'gemm'):
            doc = table.read_table(AUTOTUNE / op / 'lut/gfx1151.json')
            p = copy.deepcopy(table.inventory(op, doc)[0][0]['point'])
            doc['configs'].append(copy.deepcopy(doc['configs'][p['config']]))
            p.update(config=len(doc['configs']) - 1, extra_annotation='retain')
            doc['points'] = [p]
            before = copy.deepcopy(doc)
            point = table.inventory(op, doc)[0][0]
            table.update_points(op, doc, [synthetic(point)])
            self.assertEqual(doc, before)

    def test_reports_native_decision_and_same_phase_ratios(self):
        source = AUTOTUNE / 'gqa/lut/gfx1151.json'
        point = table.inventory('gqa', table.read_table(source))[0][0]
        r = synthetic(point)
        r.update(uncertain=True, decision_status='winner_unresolved')
        log = self.root / 'rank.log'
        log.write_text('UT_RANK ' + json.dumps(r) + '\n')
        out = self.root / 'report.csv'
        self.cli('gqa', 'rank-report', '--from-lut', source, '--rank-log', log, '--out', out, '--md', self.root / 'report.md')
        with out.open() as f:
            row = next(csv.DictReader(f))
        self.assertEqual(float(row['winner_over_old']), 1.)
        self.assertEqual(float(row['old_over_default']), .9)
        self.assertEqual(row['decision_status'], 'winner_unresolved')
        self.assertEqual(row['changed'], 'False')
        # The old config is excluded before standard. Report screen comparisons
        # with an explicit phase instead of dividing unrelated stage medians.
        r['phases'].insert(0, dict(name='screen', measurements=copy.deepcopy(r['phases'][0]['measurements']), excluded=[]))
        r['phases'][-1].update(measurements=[r['phases'][-1]['measurements'][0]], excluded=[1])
        r.update(winner=0, selected=0, insert_nondefault=False, uncertain=False, decision_status='resolved', versus_default=dict(groups=[1.] * 5, median=1.))
        log.write_text('UT_RANK ' + json.dumps(r) + '\n')
        self.cli('gqa', 'rank-report', '--from-lut', source, '--rank-log', log, '--out', out)
        with out.open() as f:
            row = next(csv.DictReader(f))
        self.assertEqual(row['old_ratio_phase'], 'screen')
        self.assertEqual(row['old_status'], 'excluded')
        self.assertAlmostEqual(float(row['winner_over_old']), 1. / .9)

    def test_reports_new_exact_keys_without_old_ratios(self):
        for op in ('matmul_nbits', 'gqa', 'gemm'):
            original = table.read_table(AUTOTUNE / op / 'lut/gfx1151.json')
            point = table.inventory(op, original)[0][0]
            record = synthetic(point)
            source = self.root / (op + '-empty.json')
            empty = copy.deepcopy(original)
            empty['points'] = []
            source.write_text(json.dumps(empty))
            log = self.root / (op + '-addition.log')
            log.write_text('UT_RANK ' + json.dumps(record) + '\n')
            out = self.root / (op + '-addition.csv')
            self.cli(op, 'rank-report', '--from-lut', source, '--rank-log', log, '--out', out)
            with out.open() as stream:
                row = next(csv.DictReader(stream))
            self.assertEqual(row['key'], point['key'])
            self.assertEqual(row['added'], 'True')
            self.assertEqual(row['old_status'], 'absent_input_table')
            for field in ('old_config', 'old_index', 'winner_over_old', 'old_over_default', 'old_ratio_phase'):
                self.assertEqual(row[field], '')
            self.assertEqual(float(row['winner_over_default']), .9)
            summary = json.loads(out.with_suffix('.summary.json').read_text())
            self.assertEqual(summary['added'], 1)
            self.assertEqual(summary['unmeasured'], 0)
            self.assertEqual(summary['distribution']['unavailable'], 1)
            self.assertEqual(table.read_table(source), empty)

    def test_native_geometry_resolution_and_default_dedup(self):
        source = self.root / 'inputs.cpp'
        source.write_text(r'''
#define HIPDNN_UT_RANK_GEMM_ADAPTER
#define HIPDNN_UT_RANK_NBITS_ADAPTER
#define HIPDNN_UT_RANK_GQA_ADAPTER
#include "ut_gemm_rank_input.h"
#include "ut_matmul_nbits_rank_input.h"
#include "ut_gqa_rank_input.h"
#include <cassert>
using namespace hipdnn_ep_test::timing;
extern "C" int hipdnn_ut_nbits_config_count(const UtNbitsShape*) { return 2; }
extern "C" int hipdnn_ut_nbits_config(const UtNbitsShape*, int id, UtNbitsConfig* c) {
  if (id > 1) return -1;
  *c = UtNbitsConfig{}; c->route=1; c->bm=16; c->bn=32; c->wt_m=2; c->wt_n=2; c->bk=8;
  c->id=id < 0 ? 0 : id; c->swizzle=c->id; return 0;
}
extern "C" int hipdnn_ut_nbits_select(const UtNbitsShape*, const UtNbitsConfig*) { return 0; }
extern "C" int hipdnn_ut_gqa_config_count(const UtGqaShape*) { return 2; }
extern "C" int hipdnn_ut_gqa_config(const UtGqaShape*, int id, UtGqaConfig* c) {
  if (id < 0 || id > 1) return -1;
  *c=UtGqaConfig{}; c->bkv=16; c->splits=id ? 8 : 10; return 0;
}
extern "C" int hipdnn_ut_gemm_config_count(const UtGemmShape*) { return 3; }
extern "C" int hipdnn_ut_gemm_config(const UtGemmShape*, int id, UtGemmConfig* c) {
  if (id > 2) return -1;
  const int selected = id < 0 ? 0 : id;
  *c = {selected, "geometry" + std::to_string(selected), selected == 2 ? "different" : "same"};
  return 0;
}
extern "C" int hipdnn_ut_gemm_select(const UtGemmShape*, const UtGemmConfig*) { return 0; }
int main() {
  const auto shape = gemmRankShape("M16_N32_K64_ta0_tb1_bias_crows16_ccols1", 3);
  assert(shape.m == 16 && shape.dtype == 3 && shape.beta == 1 && shape.crows == 16 && shape.ccols == 1);
  const auto grouped = gemmRankShape("M19_N128_K256_ta0_tb1_B8_ag1_bg4_sa8192_sb33792_sy2560", 0, 1);
  assert(grouped.output == 1 && grouped.batches == 8 && grouped.b_group == 4 &&
         grouped.stride_a == 8192 && grouped.stride_b == 33792 && grouped.stride_y == 2560);
  const auto zero_stride = gemmRankShape("M2_N256_K4096_ta0_tb0_B4_ag2_bg1_sa0", 3, 1);
  assert(zero_stride.a_group == 2 && zero_stride.stride_a == 0);
  for (const auto& bad_shape : {"M0_N32_K64_ta0_tb1", "M16_N32_K64_ta2_tb1", "M16_N32_K64_ta0_tb1_extra1",
      "M16_N32_K64_ta0_tb1_bias2", "M16_N32_K64_ta0_tb1_crows16", "M16_N32_K64_ta0_tb1_bias_crows2_ccols1"}) {
    bool bad = false; try { gemmRankShape(bad_shape, 0); } catch(const std::invalid_argument&) { bad = true; }
    assert(bad);
  }
  for (const auto& bad_shape : {"M19_N128_K256_ta0_tb1_B0", "M19_N128_K256_ta0_tb1_B8_bg3",
      "M19_N128_K256_ta0_tb1_B8_sy0", "M19_N128_K256_ta0_tb1_B65536"}) {
    bool bad=false; try {gemmRankShape(bad_shape,0,1);}catch(const std::invalid_argument&){bad=true;}
    assert(bad);
  }
  auto gemm = gemmRankOptions(shape, RankRow{"", {"default", "id=1", "id=2", "geometry2"}, false}, [] {return 0.;});
  assert(gemm.configs.size() == 2 && gemm.configs[0] == "geometry0" && gemm.configs[1] == "geometry2");
  assert(gemm.requests[0] == (std::vector<std::string>{"geometry0", "geometry1", "id=1"}));
  assert(gemm.requests[1] == (std::vector<std::string>{"geometry2", "id=2"}));
  assert(gemm.final_launches == (std::vector<std::string>{"same", "different"}));
  gemm.select(1); assert(gemm.validate(0) == 0.);
  bool gemm_bad = false; try { gemmRankOptions(shape, RankRow{"", {"id=1"}, false}, [] {return 0.;}); }
  catch(const std::invalid_argument&) {gemm_bad = true;} assert(gemm_bad);
  UtNbitsShape ns{16,32,256,4,128,0,2}; UtNbitsConfig nc;
  hipdnn_ut_nbits_config(&ns,-1,&nc);
  auto no=nbitsRankOptions(ns,RankRow{"",{"default",nbitsConfigString(nc)},false}, [] {return 0.;});
  assert(no.configs.size()==1); // old == runtime default
  nc.swizzle=1;
  assert(nbitsRequestedConfig(ns,nbitsConfigString(nc)).id==1);
  bool bad=false; try { nbitsRequestedConfig(ns,"route=wmma;bogus=1"); } catch(const std::invalid_argument&) {bad=true;} assert(bad);
  UtGqaShape gs{1,8,2,128,1,160,0,0,64}; UtGqaConfig gc;
  hipdnn_ut_gqa_config(&gs,0,&gc);
  auto go=gqaRankOptions(gs,RankRow{"",{"default",gqaConfigString(gc)},false}, [](const UtGqaConfig&) {}, [] {return 0.;});
  assert(go.configs.size()==1);
  gc.splits=17; assert(gqaRequestedConfig(gs,gqaConfigString(gc)).splits==17);
  gc.splits=65; bad=false; try {gqaRequestedConfig(gs,gqaConfigString(gc));} catch(const std::invalid_argument&) {bad=true;} assert(bad);
}
''')
        binary = self.root / 'inputs'
        subprocess.run([os.environ.get('CXX', 'c++'), '-std=c++17', '-Wall', '-Wextra', '-Werror', '-I', str(HERE), str(source), '-o', str(binary)], check=True)
        subprocess.run([str(binary)], check=True)

    def test_gemm_alias_report_and_preservation(self):
        source = AUTOTUNE / 'gemm/lut/gfx1151.json'
        doc = table.read_table(source)
        point = table.inventory('gemm', doc)[0][0]
        record = synthetic(point)
        record['candidates'][1].update(config=record['candidates'][0]['config'] + ';alias=1',
                                       requests=[point['old_config']], final_launch='actual old')
        record['candidates'][0]['final_launch'] = 'actual default'
        log = self.root / 'aliases.log'
        log.write_text('UT_RANK ' + json.dumps(record) + '\n')
        self.assertEqual(len(rank.evidence([log])), 1)
        output = self.root / 'alias-built.json'
        self.cli('gemm', 'rank-build', '--base', source, '--rank-log', log, '--out', output)
        self.assertEqual(table.read_table(output), doc)
        report = self.root / 'alias-report.csv'
        self.cli('gemm', 'rank-report', '--from-lut', source, '--rank-log', log, '--out', report)
        with report.open() as f:
            row = next(csv.DictReader(f))
        self.assertEqual(row['changed'], 'False')
        self.assertEqual(row['old_status'], 'measured_final')
        self.assertEqual(float(row['winner_over_old']), 1.)
        self.assertEqual(float(row['old_over_default']), .9)
        record['candidates'][0]['requests'] = [point['old_config']]
        log.write_text('UT_RANK ' + json.dumps(record) + '\n')
        with self.assertRaisesRegex(ValueError, 'ambiguous'):
            rank.evidence([log])

    def test_gemm_skipped_and_bf16_filter(self):
        source = AUTOTUNE / 'gemm/lut/gfx1151.json'
        doc = table.read_table(source)
        rows, skipped = table.inventory('gemm', doc)
        self.assertEqual((len(rows), len(skipped)), (len(doc['points']), 0))
        # The 1254 refreshed-table points stay first; ranked exact keys append.
        self.assertGreaterEqual(len(doc['points']), 1254)
        for change, reason in ((dict(wts_dtype='F32'), 'mixed'), (dict(act_dtype='F64'), 'dtype'),
                               (dict(phase='Any'), 'phase'), (dict(m=2), 'phase')):
            modified = copy.deepcopy(doc)
            modified['points'] = [{**doc['points'][0], **change}]
            points, skipped = table.inventory('gemm', modified)
            self.assertFalse(points)
            self.assertIn(reason, skipped[0]['reason'])
        output = self.root / 'bf16.csv'
        self.cli('gemm', 'rank-seed', '--from-lut', source, '--dtype', 'bf16', '--sample', 20, '--seed', 111616, '--out', output)
        self.assertEqual(len({r['shape'] for r in rank.read_csv(output)}), 20)
        self.assertTrue(all('_Wbf16_' in r['leaf'] for r in rank.read_csv(output)))
        record = synthetic(rows[0])
        record['candidates'][record['selected']]['config'] = 'route=default'
        table.update_points('gemm', doc, [record])
        self.assertEqual(doc, table.read_table(source))
        self.cli('gemm', 'rank-seed', '--from-lut', source.with_suffix('.fb'), '--out', output, success=False)
        self.cli('gemm', 'rank-seed', '--from-lut', source, '--out', source, success=False)

    def test_gemm_general_family_new_key_roundtrip(self):
        source = AUTOTUNE / 'gemm/lut/gfx1151.json'
        doc = table.read_table(source)
        point = dict(phase='Wmma', act_dtype='F16', wts_dtype='F16', out_dtype='F16', trans_b='NN',
                     batch_count=1, a_group=1, b_group=1, m=777, n=4096, k=1152)
        self.assertNotIn(table.table_key('gemm', point), {table.table_key('gemm', p) for p in doc['points']})
        general = 'route=gen_wmma;bm=128;bn=96;swizzle=0;wt_m=4;wt_n=3;bk=64;split_k=1;threads=128;tile_n=0;family=1'
        legacy = 'route=wmma;bm=128;bn=128;swizzle=8;wt_m=4;wt_n=2;bk=64;split_k=1;threads=0;tile_n=0'
        record = synthetic(dict(old_config=legacy, leaf='gemm/Xfp16_Wfp16_Yfp16', shape='M777_N4096_K1152_ta0_tb0'))
        record['candidates'][1]['config'] = general
        log = self.root / 'general.log'
        log.write_text('UT_RANK ' + json.dumps(record) + '\n')
        output = self.root / 'general.json'
        self.cli('gemm', 'rank-build', '--base', source, '--rank-log', log, '--out', output)
        built = table.read_table(output)
        # Legacy points and configs are untouched; the new exact point uses a family-1 config.
        self.assertEqual(built['points'][:len(doc['points'])], doc['points'])
        self.assertEqual(built['configs'][:len(doc['configs'])], doc['configs'])
        added = built['points'][-1]
        self.assertEqual(table.table_key('gemm', added), table.table_key('gemm', point))
        config = built['configs'][added['config']]
        self.assertEqual((config['kind'], config['family']), ('Wmma', 1))
        self.assertEqual(table.native_config('gemm', built, added), general)
        rows, skipped = table.inventory('gemm', built)
        self.assertFalse(skipped)
        self.assertIn(('gemm/Xfp16_Wfp16_Yfp16', 'M777_N4096_K1152_ta0_tb0'), {(r['leaf'], r['shape']) for r in rows})
        # Rebuilding with the same evidence keeps the exact table.
        again = self.root / 'general-again.json'
        self.cli('gemm', 'rank-build', '--base', output, '--rank-log', log, '--out', again)
        self.assertEqual(table.read_table(again), built)

    def test_gemm_output_batch_group_partitions_roundtrip(self):
        doc = table.read_table(AUTOTUNE / 'gemm/lut/gfx1151.json')
        template = next(p for p in doc['points'] if p['phase'] == 'Wmma' and p['act_dtype'] == 'F16')
        template = dict(template, trans_b='NT')
        points = [dict(template, m=19, n=128, k=256, out_dtype=out,
                       batch_count=batch, a_group=1, b_group=group)
                  for out, batch, group in [('F16', 1, 1), ('F32', 1, 1), ('F32', 8, 4), ('F32', 8, 2)]]
        # uint16 indices survive the same importer with no renumbering.
        doc['configs'] += [copy.deepcopy(doc['configs'][template['config']]) for _ in range(258)]
        points[-1]['config'] = len(doc['configs']) - 1
        self.assertGreater(points[-1]['config'], 255)
        doc['points'] = points
        before = copy.deepcopy(doc)
        mapped, skipped = table.inventory('gemm', doc)
        self.assertFalse(skipped)
        self.assertEqual(len({p['key'] for p in mapped}), 4)
        self.assertEqual(len({(p['leaf'], p['shape']) for p in mapped}), 4)
        self.assertIn('_B8_ag1_bg4', mapped[2]['shape'])
        table.update_points('gemm', doc, [synthetic(p) for p in mapped])
        self.assertEqual(doc, before)

    def test_gpu_admission_boundary(self):
        source = self.root / 'phase.cpp'
        source.write_text(r'''
#include "ut_gpu_execution_scope.h"
int main() {
  { hipdnn_ep_test::GpuExecutionScope scope([] {}); }
}
''')
        binary = self.root / 'phase'
        subprocess.run([os.environ.get('CXX', 'c++'), '-std=c++17', '-Wall', '-Wextra', '-Werror', '-I', str(HERE), str(source), '-o', str(binary)], check=True)
        prefix = self.root / 'phase'
        worker = subprocess.Popen([str(binary)], env=dict(os.environ, HIPDNN_UT_GPU_ADMISSION=str(prefix)))
        def wait(suffix):
            deadline = time.monotonic() + 10
            while not Path(str(prefix) + '.0' + suffix).exists():
                self.assertIsNone(worker.poll())
                self.assertLess(time.monotonic(), deadline)
                time.sleep(.02)
        try:
            wait('.request')
            self.assertFalse(Path(str(prefix) + '.0.done').exists())
            Path(str(prefix) + '.0.grant').write_text('go')
            wait('.done')
            self.assertIsNone(worker.poll())
            Path(str(prefix) + '.0.released').write_text('released')
            self.assertEqual(worker.wait(timeout=10), 0)
        finally:
            if worker.poll() is None:
                worker.terminate()
                worker.wait()

    def test_b2_append_preserves_b4(self):
        doc = table.read_table(AUTOTUNE / 'matmul_nbits/lut/gfx1151.json')
        before = copy.deepcopy(doc)
        config = next(i for i, c in enumerate(doc['configs']) if c['kind'] == 'Gemv')
        for m in (1, 8):
            p = dict(phase='Decode', bits='B2', group_size='G32', zero_point='Asymmetric',
                     row_stride='Any', m=m, n=9872, k=43008, config=config)
            source = dict(doc, points=[p])
            point = table.inventory('matmul_nbits', source)[0][0]
            result = table.update_points('matmul_nbits', doc, [synthetic(point, singleton=True)])
            self.assertEqual(result['skipped'], [])
        for key, value in before.items():
            self.assertEqual(doc[key][:len(value)] if key in ('points', 'configs') else doc[key], value)
        self.assertEqual(len(doc['points']), len(before['points']) + 2)
        self.assertEqual([p['bits'] for p in doc['points'][-2:]], ['B2', 'B2'])

    def test_actual_u2_lut_catalog_validation(self):
        # Compile the production catalog/bridge itself with the resolver seam
        # stubbed; no HIP kernel or GPU is needed to check geometry legality.
        kernel = (HERE.parents[1] / 'hip/matmul_nbits_kernel.hip').read_text()
        catalog = kernel[kernel.index('struct WmmaConfigU2 {'):kernel.index('template <typename ZPT = unsigned char>\nstatic void launchWmmaConfigU2(')]
        context = kernel[kernel.index('struct MatmulNbitsWmmaLutCtx {'):kernel.index('static int wmmaConfigFromGeometry(')]
        source = self.root / 'u2_bridge.cpp'
        source.write_text('''
#include "matmul_nbits_autotune.h"
#include <cassert>
#include <initializer_list>
namespace matmul_lut = hipdnn_ep::matmul_nbits_autotune;
constexpr int kBlockDim = 16;
static int dequantMaxGridY() { return 65536; }
static bool enabled = true;
static bool matmulNbitsLutLookupEnabled() { return enabled; }
#define MATMUL_NBITS_AUTOTUNE_LOG(...) ((void)0)
static matmul_lut::Request last;
namespace hipdnn_ep { namespace matmul_nbits_autotune {
Result resolve(const Request& req, WmmaValidator validate, GemvValidator, void* ctx) {
  last = req;
  Result r; r.wmma = {128,128,2,2,2,8,true,false,0};
  if (validate(ctx, r.wmma)) r.source = Source::Exact;
  return r;
}
}}
''' + context + catalog + '''
int main() {
  for (int id=0; id<kNumWmmaU2Configs; ++id) {
    const auto& c=kWmmaU2Configs[id];
    matmul_lut::WmmaAnswer g{c.bm,c.bn,c.swizzle_n,c.wt_m,c.wt_n,c.wt_m==4?6:8,c.fused,false,0};
    MatmulNbitsWmmaLutCtx ctx{128,5120,17920,32,0};
    assert(wmmaU2ConfigFromGeometry(g,ctx)==id);
    g.ext=true; assert(wmmaU2ConfigFromGeometry(g,ctx)<0); g.ext=false;
    g.variant=1; assert(wmmaU2ConfigFromGeometry(g,ctx)<0); g.variant=0;
    ++g.bk; assert(wmmaU2ConfigFromGeometry(g,ctx)<0); --g.bk;
    ctx.b_row_bytes=128; assert(wmmaU2ConfigFromGeometry(g,ctx)<0); ctx.b_row_bytes=0;
    ctx.n=128256; assert((wmmaU2ConfigFromGeometry(g,ctx)>=0)==c.fused);
    for (int small_n : {1,16,31}) {
      ctx.n=small_n; assert((wmmaU2ConfigFromGeometry(g,ctx)>=0)==(id==12));
    }
  }
  assert(matmulNbitsLutWmmaConfigU2(128,5120,17920,32,true)==12);
  assert(last.bits==2 && last.phase==matmul_lut::Phase::Prefill && last.b_row_bytes==0 && last.has_zp);
  assert(matmulNbitsLutWmmaConfigU2(8,5120,17920,32,false)<0);
  enabled=false; assert(matmulNbitsLutWmmaConfigU2(128,5120,17920,32,true)<0);
}
''')
        binary = self.root / 'u2_bridge'
        subprocess.run([os.environ.get('CXX', 'c++'), '-std=c++17', '-Wall', '-Wextra', '-Werror',
                        '-I', str(AUTOTUNE / 'matmul_nbits'), str(source), '-o', str(binary)], check=True)
        subprocess.run([str(binary)], check=True)


class GemmUint16SchemaTests(unittest.TestCase):
    """GEMM LUT schema v5: every GemmTuneConfig knob is uint16 (GEM3)."""
    setUp, tearDown, cli = TableTests.setUp, TableTests.tearDown, TableTests.cli
    KNOBS = ('bm16', 'bn16', 'swizzle', 'wt_m', 'wt_n', 'bk', 'split_k', 'threads', 'tile_n', 'family')

    @staticmethod
    def tool():
        import importlib.util
        spec = importlib.util.spec_from_file_location('gemm_update_lut', AUTOTUNE / 'gemm/scripts/update_lut.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    @staticmethod
    def config(**values):
        c = dict(kind='Gemv', bm16=0, bn16=0, swizzle=0, wt_m=0, wt_n=0, bk=0, split_k=0, threads=256, tile_n=256)
        c.update(values)
        return c

    def synthetic(self):
        doc = table.read_table(AUTOTUNE / 'gemm/lut/gfx1151.json')
        doc['configs'] = [self.config(), dict(self.config(kind='Wmma'), **{k: 65535 for k in self.KNOBS})]
        doc['points'] = [dict(phase=phase, act_dtype='F16', wts_dtype='F16', out_dtype='F16', trans_b='NN',
                              batch_count=1, a_group=1, b_group=1, config=i, m=1, n=4096, k=1024)
                         for i, phase in enumerate(('GemvNn', 'Wmma'))]
        doc['fallbacks'] = []
        return doc

    def test_config_knobs_are_uint16(self):
        tool = self.tool()
        for knob in self.KNOBS:
            for value in (0, 255, 256, 65535):
                tool.check_config(self.config(**{knob: value}))
            for value in (-1, 65536, 1.5, 256.0, True, '1', None):
                with self.assertRaises(ValueError, msg=(knob, value)):
                    tool.check_config(self.config(**{knob: value}))
        tool.check_config({k: v for k, v in self.config().items()})  # family may be omitted
        for broken in ({k: v for k, v in self.config().items() if k != 'tile_n'}, self.config(tile_m=1),
                       self.config(kind='Any')):
            with self.assertRaises(ValueError):
                tool.check_config(broken)

    def test_tracked_table_is_v5(self):
        tool = self.tool()
        doc = table.read_table(AUTOTUNE / 'gemm/lut/gfx1151.json')
        self.assertEqual((doc['schema_version'], tool.SCHEMA_VERSION), (5, 5))
        tool.check_rank_table(doc)
        self.assertEqual((AUTOTUNE / 'gemm/lut/gfx1151.fb').read_bytes()[4:8], b'GEM3')

    def test_compile_roundtrip_and_old_schema(self):
        source = self.root / 'u16.json'
        source.write_text(json.dumps(self.synthetic()))
        old = self.synthetic()
        old['schema_version'] = 4
        (self.root / 'v4.json').write_text(json.dumps(old))
        self.cli('gemm', 'compile', '--out', self.root / 'v4.json', '--flatc', 'unused', success=False)
        for knob, value in (('tile_n', 65536), ('bk', -1), ('threads', 256.0), ('split_k', True)):
            doc = self.synthetic()
            doc['configs'][0][knob] = value
            bad = self.root / ('bad_' + knob + '.json')
            bad.write_text(json.dumps(doc))
            self.cli('gemm', 'compile', '--out', bad, '--flatc', 'unused', success=False)
            self.assertFalse(bad.with_suffix('.fb').exists())
        migrated = self.root / 'migrated.json'
        self.cli('gemm', 'compact', '--input', self.root / 'v4.json', '--out', migrated)
        self.assertEqual(json.loads(migrated.read_text())['schema_version'], 5)
        flatc = os.environ.get('FLATC') or shutil.which('flatc')
        if not flatc:
            print('GEMM flatc wire roundtrip not run: set FLATC to the maintained compiler')
            return
        self.cli('gemm', 'compile', '--out', source, '--flatc', flatc)
        binary = source.with_suffix('.fb')
        self.assertEqual(binary.read_bytes()[4:8], b'GEM3')
        decoded = self.root / 'decoded'
        decoded.mkdir()
        result = subprocess.run([flatc, '--json', '--strict-json', '--defaults-json', '-o', str(decoded),
                                 str(AUTOTUNE / 'gemm/gemm_autotune.fbs'), '--', str(binary)],
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        back = json.loads((decoded / 'u16.json').read_text())
        self.assertEqual(back['schema_version'], 5)
        expected = [dict(c, family=c.get('family', 0)) for c in self.synthetic()['configs']]
        self.assertEqual(back['configs'], expected)
        tracked = self.root / 'gfx1151.json'
        shutil.copy(AUTOTUNE / 'gemm/lut/gfx1151.json', tracked)
        self.cli('gemm', 'compile', '--out', tracked, '--flatc', flatc)
        self.assertEqual(tracked.with_suffix('.fb').read_bytes(), (AUTOTUNE / 'gemm/lut/gfx1151.fb').read_bytes())


if __name__ == '__main__':
    unittest.main()
