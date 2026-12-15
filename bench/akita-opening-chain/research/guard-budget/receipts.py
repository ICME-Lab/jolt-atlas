"""Reconcile the priced p1001 reader with every original context and public byte."""
from collections import Counter
import csv
import hashlib
import lzma
from pathlib import Path
import re
import sys

work, folder = map(Path, sys.argv[1:])
q = (2**64-59)**2
def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))

def guard(loss, target):
    g = 0
    while loss << target > q << g:
        g += 1
    return g

def calls(data):
    m = re.findall(r'^(?:shift work (\w+)|extra work (\d+) (\d+)) (\d+) (\d+) (\d+)$',data,re.M)
    return [(a or f'{s}.{r}',int(d),int(w),int(ns)) for a,s,r,d,w,ns in m]

sites=read(folder/'application.csv')
rates=read(folder/'rates.csv')
with lzma.open(folder.parent/'score-options/contexts.csv.xz','rt') as src:
    original=[x for x in csv.DictReader(src) if x['policy']=='all120' and x['case']=='p1001']
base=read(folder.parent/'score-options/all120/compare.csv')[0]
receipts=[]
summary=[]
profile=[]
for target in [116,120,124,128]:
    sample = work/f'p{target}'
    packet = sample/'p1001/public'
    row, = read(folder/str(target)/'compare.csv')
    scenario, = [x for x in rates if (x['profile'],x['target'],x['reserve'],x['policy'])==('joint',str(target),'32','priced')]
    data=(sample/'events').read_text()
    assert 'accepted 1001 greedy' in data
    checked=calls(data)
    proved=calls((sample/'p1001/infer.log').read_text())
    assert [x[:3] for x in checked]==[x[:3] for x in proved]
    blobs={p:(packet/p).read_bytes() for p in ('reduction','qa-products','products')}
    for p,b in blobs.items():
        assert hashlib.sha256(b).hexdigest()==row[p+'_sha256']
    used=Counter()
    off=Counter()
    pending=None
    at = n = i = 0
    total=tried=mean=0
    dist=Counter()
    for line in data.splitlines():
        if line.startswith('guard,'):
            _,part,start,g,size=line.split(',')
            start,g,size=map(int,(start,g,size))
            assert pending is None and off[part]==start and 0<g<=57
            raw=blobs[part][start:start+size]
            assert len(raw)==size and raw[-1]<128 and (size==1 or raw[-1]) and all(x>=128 for x in raw[:-1])
            val=sum((x&127)<<(7*k) for k,x in enumerate(raw))
            assert val<1<<(g+7) and size<=(g+13)//7
            pending=(part,start,g,size,val)
            off[part]+=size
            used[part]+=size
        if not line.startswith('context,'):
            continue
        e=original[at]
        at+=1
        assert line.split(',')[1:]==[e[k] for k in 'file stage round kind atoms encoded_B squeezed_B ext'.split()]
        part=e['file']
        if e['kind']=='3':
            off[part]+=int(e['encoded_B'])
        if e['kind']!='4':
            assert pending is None
            continue
        s=sites[i]
        i+=1
        assert (s['part'],s['stage'],s['round'],s['elements'])==(part,e['stage'],e['round'],e['ext'])
        d=int(s['loss'])+int(s['extra'])
        bits=guard(d,target)
        assert (pending is not None)==(bits>0)
        if not bits:
            continue
        assert pending[0]==part and pending[2]==bits
        _,start,g,size,val=pending
        pending=None
        label={'early':'early','late':'lookup'}.get(s['category'],s['stage']+'.'+s['round'])
        assert (label,d,g)==checked[n][:3]
        receipts.append([target,'p1001',n,part,label,start,size,g,d,val,proved[n][-1],checked[n][-1],i-1])
        n+=1
        dist[g]+=1
        tried+=val+1
        total+=size
        mean+=1<<g
    assert pending is None and at==len(original) and i==len(sites)==4530
    assert n==len(checked)==int(scenario['application_guards'])
    assert mean==int(scenario['comparison_trials'])+int(scenario['other_trials'])
    assert total<=int(scenario['application_cap_B'])
    for part,b in blobs.items():
        assert off[part]==len(b) and off[part]-used[part]==int(base[part+'_B'])-(6 if part=='qa-products' else 0)
    delta=int(row['state-opening_B'])-int(base['state-opening_B'])
    assert int(row['packet_B'])==int(base['packet_B'])-6+total+delta
    summary.append([target,'p1001',n,total,row['packet_B'],row['state-opening_B'],mean,tried,
                    sum(a[-1] for a in proved),sum(a[-1] for a in checked)])
    profile.extend([target,g,c] for g,c in sorted(dist.items()))
    print(*summary[-1],flush=True)
for name,fields,items in [
    ('nonces','policy case index file stage offset length work_bits loss nonce prover_ns reader_ns site',receipts),
    ('receipts','policy case guards guard_B proof_B opening_B mean_trials through_nonce prover_ns reader_ns',summary),
    ('distribution','policy bits count',profile)]:
    with (folder/(name+'.csv')).open('x') as f:
        out=csv.writer(f,lineterminator='\n')
        out.writerow(fields.split())
        out.writerows(items)
