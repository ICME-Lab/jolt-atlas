"""Compare the archived calibration and restart under the same public inputs."""
import json,statistics,sys
from pathlib import Path

if not __debug__:raise RuntimeError("checks require assertions")
root=Path(sys.argv[1])
runs=[root/'h100',root/'restart']
def read(i,key):return json.loads((runs[i]/(key+'.json')).read_text())
def manifest(d):return {n:h for h,n in map(str.split,(d/'inputs.sha256').read_text().splitlines())}
a,b=map(manifest,runs)
print("worker differences",sorted(k for k in set(a)|set(b) if a.get(k)!=b.get(k)))
assert all(a[n]==b[n] for n in a if n!='h100.py')
assert all((runs[0]/n).read_bytes()==(runs[1]/n).read_bytes()
           for n in ['registered.bin','pin.txt','reuse.json','boundaries.bin','rounds.json'])
print("identical registration, receipt, trusted boundaries, round messages and model values")
for k,keys in [('trace',['route_sha256','tokens','outputs','product_calls','compressed_bytes']),
               ('source-audit',['shards','compressed','runs']),('machine',['gpu','memory','torch','cuda'])]:
    assert all(read(0,k)[n]==read(1,k)[n] for n in keys)
assert not read(0,'registration')['reused'] and read(1,'registration')['reused']
assert read(0,'source-audit')['wsums']==read(1,'source-audit')['exponents_from']
print("identical source, predictions and route digest")
for key in ['proof.bin']:
    print(key,"identical",(runs[0]/key).read_bytes()==(runs[1]/key).read_bytes())
print("response shifts identical",[s['shifts'] for s in read(0,'opening')['scans']]==
                                 [s['shifts'] for s in read(1,'opening')['scans']])
for i,folder in enumerate(runs):
    print(folder.name)
    for k,keys in [('volume',['read_s','hash_s','GB_s']),('source-audit',['prepared_s']),
                   ('registration',['complete_s']),('trace',['total_s']),('opening',['elapsed_s']),
                   ('completed',['online_s','worker_s'])]:
        print(k,*(f"{n}={read(i,k)[n]:.6f}" for n in keys))
    pairs=read(i,'copies')['pairs']
    assert len(pairs)==12 and sorted(set(p['first'] for p in pairs))==['direct','staged']
    print("paired transfers",sum(p['staged']<p['direct'] for p in pairs),"faster out of",len(pairs),
          "median direct/staged",round(statistics.median(p['direct']/p['staged'] for p in pairs),4))
start=[read(i,'source-audit')['prepared_s']+read(i,'registration')['complete_s'] for i in [0,1]]
print("preparation plus registration",*[round(t,6) for t in start],"ratio",round(start[0]/start[1],4))
