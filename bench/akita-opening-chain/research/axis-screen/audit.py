"""Independent count and mixing checks on the I0333 output."""
from collections import defaultdict
from pathlib import Path
import csv

root=Path(__file__).resolve().parents[2]/'results'
def read(name):
    with (root/(name+'.csv')).open() as handle:
        for row in csv.DictReader(handle):
            yield {k:int(v) if v.lstrip('-').isdigit() else v for k,v in row.items()}

assert __debug__
original={(r['case'],r['layer'],r['head']):r for r in read('attention/quotient')}
methods=['native','rotary','choice','square']
heads=defaultdict(dict)
for row in read('axis-screen/heads'):
    key=row['case'],row['layer'],row['head']
    src=original[key]
    assert row['T']==src['T'] and row['pairs']==src['pairs']
    assert row['zeros']==src['pairs']-src['nonzero']
    assert 0<=row['bin16']<=row['bin1']<=row['skip']<=row['zeros']
    assert max(row['keys'],row['rows'])<=row['skip']<=row['keys']*row['rows']
    assert max(row['keys'],row['rows'])<=row['T'] and row['axis_max']<2**58
    for unit in (1,2):
        assert row['net'+str(8*unit)]==unit*row['skip']-6*(row['keys']+row['rows'])
    assert 0<=row['switch']<=64
    assert row['method'] not in heads[key]
    heads[key][row['method']]=row
assert heads.keys()==original.keys() and len(heads)==4032
for group in heads.values():
    assert list(group)==methods and len({r['budget'] for r in group.values()})==1
    assert group['choice']['charge']<=min(group[m]['charge'] for m in ('native','rotary'))
    assert group['native']['charge']<=group['square']['charge']

def chosen(group,method):
    if method in methods:
        return group[method]
    goal={'bestSkip':'skip','best8':'net8','best16':'net16'}[method]
    return max([{'method':'off',goal:0},*group.values()],key=lambda r:r[goal])

totals=defaultdict(list)
seen=set()
for s in read('axis-screen/summary'):
    name=s['case']
    method=s['method']
    assert (name,method) not in seen
    seen.add((name,method))
    group=[g for (case,l,h),g in heads.items() if case==name]
    chosen_rows=[chosen(g,method) for g in group]
    assert len(chosen_rows)==448
    for k in ('pairs','zeros'):
        assert s[k]==sum(g['native'][k] for g in group)
    for k in ('skip','bin1','bin16','rows','keys','net8','net16'):
        assert s[k]==sum(r.get(k,0) for r in chosen_rows)
    for k in methods+['off']:
        assert s[k]==sum(r['method']==k for r in chosen_rows)
    ranks=sorted((r.get('skip',0) for r in chosen_rows),reverse=True)
    assert s['top16']==sum(ranks[:16]) and s['top64']==sum(ranks[:64])
    assert s['hits']==sum(x>0 for x in ranks)
    totals[method].append(s)
assert len(seen)==63 and len(totals)==7
for method,items in totals.items():
    sums={k:sum(s[k] for s in items) for k in
          ('pairs','zeros','skip','bin1','bin16','rows','keys','net8','net16','hits')}
    assert sums['pairs']==1656937408
    print(method,sums)
print('ok',len(heads),len(seen))
