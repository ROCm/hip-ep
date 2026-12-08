# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
"""Host-only JSON/CSV/native-input/import/report contract checks."""
import copy
import csv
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
    field = 'swizzle' if 'route' in values else 'bkv'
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


class TableTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def cli(self, op, *args, success=True):
        result = subprocess.run([os.environ.get('PYTHON', 'python3'), str(AUTOTUNE / op / 'scripts/update_lut.py'), *map(str, args)],
                                capture_output=True, text=True)
        if success:
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        else:
            self.assertNotEqual(result.returncode, 0)
        return result

    def test_full_existing_tables_roundtrip(self):
        for op in ('matmul_nbits', 'gqa'):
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
        for op in ('matmul_nbits', 'gqa'):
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
            self.assertTrue(all(p['point']['phase'] == 'Decode' for p in selected))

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

    def test_invalid_and_unsupported_inputs(self):
        source = AUTOTUNE / 'matmul_nbits/lut/gfx1151.json'
        self.cli('matmul_nbits', 'rank-seed', '--from-lut', source.with_suffix('.fb'), '--out', self.root / 'bad.csv', success=False)
        self.cli('matmul_nbits', 'rank-seed', '--from-lut', source, '--sample', 99999, '--out', self.root / 'bad.csv', success=False)
        doc = table.read_table(source)
        points, skipped = table.inventory('matmul_nbits', doc)
        self.assertEqual(len(skipped), 157)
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
        for op in ('matmul_nbits', 'gqa'):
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

    def test_native_geometry_resolution_and_default_dedup(self):
        source = self.root / 'inputs.cpp'
        source.write_text(r'''
#define HIPDNN_UT_RANK_NBITS_ADAPTER
#define HIPDNN_UT_RANK_GQA_ADAPTER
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
int main() {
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
            # NFS may defer removal of an executed file after waitpid returns.
            # Unlink it before TemporaryDirectory cleanup and allow the pending
            # silly-rename deletion to settle; ordinary cleanup still fails if
            # the directory remains busy after this bounded wait.
            binary.unlink()
            deadline = time.monotonic() + 2
            while list(self.root.glob('.nfs*')) and time.monotonic() < deadline:
                time.sleep(.02)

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


if __name__ == '__main__':
    unittest.main()
