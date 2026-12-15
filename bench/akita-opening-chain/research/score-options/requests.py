"""Rebuild public Q10 requests with optional tree, shift and vocabulary protocols."""
import csv
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

runner, events, compare, root, keys, work, results, plain, folded = map(lambda p: Path(p).resolve(), sys.argv[1:10])
variants = {
    'direct': dict(AKITA_TREE_EDGE='direct'),
    'reduced': dict(AKITA_TREE_EDGE='reduced'),
    'suffix': dict(AKITA_TREE_SUFFIX='16'),
    'combo': dict(AKITA_TREE_SUFFIX='16', AKITA_TREE_EDGE='reduced'),
    'joint116': dict(AKITA_SHIFT_WORK='joint-116'),
    'joint120': dict(AKITA_SHIFT_WORK='joint-120'),
    'joint124': dict(AKITA_SHIFT_WORK='joint-124'),
    'split120': dict(AKITA_SHIFT_WORK='split-120'),
    'folded120': dict(AKITA_COVER='folded', AKITA_TREE_EDGE='reduced', AKITA_SHIFT_WORK='joint-120'),
    'all120': dict(AKITA_TREE_EDGE='reduced', AKITA_SHIFT_WORK='joint-120'),
}
baseenv = {k: v for k, v in os.environ.items() if not k.startswith('AKITA_')}
baseenv.update(AKITA_HOLD='full', RAYON_NUM_THREADS='4', RUST_MIN_STACK='67108864')


def prove(label, env, cases):
    dst, tab = work/label, results/label
    done = dst/'checked'
    if not done.exists():
        (dst/'keys').mkdir(parents=True, exist_ok=True)
        for path in keys.glob('window-*.akita'):
            shutil.copyfile(path, dst/'keys'/path.name)
        if not (tab/'compare.csv').exists():
            with (dst/'run.log').open('x') as f:
                p = subprocess.run([sys.executable, compare, runner, root, dst, tab, 'scoresall', *cases],
                                   env=env, stdout=f, stderr=subprocess.STDOUT)
                assert p.returncode == 0, (label, (dst/'run.log').read_text()[-2100:])
    rows = list(csv.DictReader((tab/'compare.csv').open()))
    assert [r['case'] for r in rows] == list(cases), label
    for row in rows:
        case = row['case']
        public = dst/case/'public'
        ref = (folded if 'AKITA_COVER' in env else plain)/case/'public'
        assert len(list(public.iterdir())) == 13
        for name in ['model', 'registered', 'request', 'joint.akita', *[p.name for p in public.glob('state-*.akita')],
                     'hints', 'bits']:
            assert (public/name).read_bytes() == (ref/name).read_bytes(), (case, label, name)
        if not done.exists() and not label.startswith('rotation'):
            config = dict(env, AKITA_STATE='1', AKITA_QA='scoresall', AKITA_PANELS=row['panel'], AKITA_ATTN='host',
                          AKITA_BASIS='shared', AKITA_PUBLIC_SETUP='prefix', AKITA_PHASES='1',
                          AKITA_DIGIT_READER='compare', AKITA_QA_READER='heads')
            with (dst/(case+'.events')).open('w') as f:
                p = subprocess.run([events, 'verify', 'six', 'request'], env=config, cwd=public, stdout=f, stderr=subprocess.STDOUT)
            ev = (dst/(case+'.events')).read_text()
            assert p.returncode == 0 and f"accepted {row['R']} greedy" in ev, (label, ev[-1400:])
    done.touch()
    return rows


def rotate():
    data = []
    modes = ['full', 'dense', 'folded']
    for b in range(3):
        for k, name in enumerate(modes[b:]+modes[:b]):
            case = 'p1001' if name == 'full' else 'pmax'
            label = 'rotation/'+str(b+1)+'/'+name
            env = dict(baseenv)
            if name == 'folded':
                env['AKITA_COVER']='folded'
            print(label, flush=True)
            row, = prove(label, env, [case])
            src = work/label/case
            ref = (folded if name == 'folded' else plain)/case/'public'
            for p in (src/'public').iterdir():
                assert p.read_bytes() == (ref/p.name).read_bytes(), (label, p.name)
            extra = dict(re.findall(r'^phase,(\w+),0,(\d+)$', (src/'infer.log').read_text(), re.M))
            data.append(dict(block=b+1, order=k+1, policy=name, **row, **{q+'_ns':extra.get(q,'')
                                                                      for q in ('trace_head','head_selection','head_gaps')}))
            print(label, row['online_ns'], row['prover_peak_B'], flush=True)
    with (results/'matched.csv').open('x') as stream:
        w = csv.DictWriter(stream, fieldnames=list(data[0]), lineterminator='\n')
        w.writeheader()
        w.writerows(data)


failures = []
for variant in sys.argv[10:] or [*variants, 'rotation']:
    print('start', variant, flush=True)
    try:
        if variant == 'rotation':
            rotate()
        else:
            cases = ['pmax'] if variant == 'folded120' else ['p1001']
            if variant in ('reduced', 'joint120'):
                cases = ['p54', 'p216', 'p1001']
            for r in prove(variant, dict(baseenv, **variants[variant]), cases):
                print(variant, r['case'], r['packet_B'], r['online_ns'], flush=True)
    except Exception as err:
        print('failed', variant, repr(err), flush=True)
        failures.append(variant)
assert not failures, failures
