"""Check paired B300 profile logs against their original packet bytes."""
import csv,hashlib,re,sys,tarfile,statistics
from pathlib import Path
src,out=map(Path,sys.argv[1:])
assert (src/'revision').read_text().strip()=='3a68ad68d5ad9e42ca9f9f49a36fbdbd864db302'
def sha(x):return hashlib.sha256(x).hexdigest()
t=tarfile.open(src/'results.tar.gz')
def get(n):return t.extractfile('out/'+n).read()
assert b'NVIDIA B300' in get('session.log')
def nums(r):return {k:float(x) for k,x in re.findall(r'(\w+)=([\d.]+)',r)}
rows=[]
for arm in ['dense','onehot']:
    for trial in range(1,4):
        stem=f'{arm}-{trial}-'
        raw=get(stem+'baseline.bin')
        assert raw==get(stem+'profile.bin')
        logs=[get(stem+v+'.log').decode() for v in ('baseline','profile')]
        base,prof=[float(re.search(r'opening ([\d.]+) ms',s)[1]) for s in logs]
        assert all('2^29 coefficients' in s for s in logs)
        folds=[nums(s) for s in logs[1].splitlines() if s.startswith('profile_fold=')]
        final,=[nums(s) for s in logs[1].splitlines() if s.startswith('profile_terminal ')]
        assert len(folds)==(7 if arm=='dense' else 6)
        attempts=[[int(k) for k in re.findall(r'trials=(\d+)',s)] for s in logs]
        assert attempts[0]==attempts[1] and len(attempts[0])==len(folds)
        totals={k:sum(d[k] for d in folds) for k in folds[0] if k.endswith('_ms')}
        assert abs(sum(totals.values())+sum(final.values())-2*final['traced_opening_ms'])<0.01
        rows.append(dict(arm=arm,trial=trial,baseline_ms=base,profile_ms=prof,folds=len(folds),
            tries=sum(attempts[0]),root_tries=attempts[0][0],root_search_ms=folds[0]['response_search_ms'],
            **{k:round(v,6) for k,v in totals.items()},**{'last_'+k:v for k,v in final.items()},
            packet_sha256=sha(raw),archive_sha256=sha((src/'results.tar.gz').read_bytes())))
    a=rows[-3:]
    print(arm,{k:statistics.median(r[k] for r in a) for k in a[0] if k.endswith('ms') or 'tries' in k})
with (out/'b300.csv').open('w') as f:
    w=csv.DictWriter(f,rows[0],lineterminator='\n');w.writeheader();w.writerows(rows)
