"""Reconcile wire bytes, search lengths and every counted message in the real options."""
import csv
import hashlib
import lzma
from pathlib import Path
import re
import sys

work, tab, one, base = map(Path, sys.argv[1:5])
rows, guards, events, diagnostic = [], [], [], []
def cols(d):
    with (d/'compare.csv').open() as f:
        return {r['case']:r for r in csv.DictReader(f)}
controls = cols(base)
for label in 'direct reduced suffix combo joint116 joint120 joint124 split120 all120 folded120'.split():
    for name,row in cols(tab/label).items():
        folder = work/label
        here = folder/name
        public = here/'public'
        before = cols(one)[name] if label=='folded120' else controls[name]
        events_log = (folder/(name+'.events')).read_text().splitlines()
        proof_log = (here/'infer.log').read_text()
        times = re.findall(r'^shift work (\w+) (\d+) (\d+) (\d+)$',proof_log,re.M)
        checked = re.findall(r'^shift work (\w+) (\d+) (\d+) (\d+)$','\n'.join(events_log),re.M)
        assert any(s.startswith('accepted ') for s in events_log)
        assert [v[:3] for v in times]==[v[:3] for v in checked]
        index=work_bytes=search_trials=mean=read_calls=coins=0
        offsets = {f:0 for f in ['reduction','qa-products','products']}
        for line in events_log:
            if line.startswith('guard,'):
                _,part,start,bits,n = line.split(',')
                start,bits,n = map(int,(start,bits,n))
                assert start==offsets[part] and 0<bits<=57
                data = (public/part).read_bytes()[start:start+n]
                assert data[-1]<128 and (n==1 or data[-1]) and all(u>=128 for u in data[:-1])
                value = sum((byte&127)<<(7*j) for j,byte in enumerate(data))
                assert value<1<<(bits+7)
                stage,degree,g,ns = times[index]
                assert bits==int(g)
                target = int(label[-3:])
                assert (int(degree)<<target) <= ((2**64-59)**2<<bits) < (2*int(degree)<<target)
                guards.append([label,name,index,part,stage,start,n,bits,degree,value,ns,checked[index][-1]])
                mean+=1<<bits
                search_trials+=value+1
                index+=1
                offsets[part]+=n
                work_bytes+=n
            if line.startswith('context,'):
                _,part,stage,rnd,kind,atoms,size,draw,ext=line.split(',')
                events.append([label,name,part,stage,rnd,kind,atoms,size,draw,ext,offsets[part]])
                if kind=='3':
                    offsets[part]+=int(size)
                if kind=='4':
                    read_calls+=1
                    coins+=int(ext)
        for part,size in offsets.items():
            data=(public/part).read_bytes()
            assert len(data)==size and hashlib.sha256(data).hexdigest()==row[part+'_sha256']
        assert index==len(times)
        extra = int(row['state-opening_B'])-int(before['state-opening_B'])
        fixed = sum(size-int(before[part+'_B']) for part,size in offsets.items())-work_bytes
        full = int(row['packet_B'])
        assert full==int(before['packet_B'])+work_bytes+fixed+extra
        if int(row['T'])==1024:
            saving={'suffix':14848,'combo':18160,'reduced':3856,'all120':3856,'folded120':3856}
            assert fixed==-saving.get(label,0)
        rows.append([label,name,row['T'],row['R'],full,fixed,work_bytes,extra,read_calls,coins,mean,search_trials,
                     sum(int(v[-1]) for v in times)])
        print(label,name,full,fixed,work_bytes,extra,read_calls,coins)
        for rec in re.findall(r'^pooled (\d+) jobs (\d+) suffix (\d+) fields (\d+) time (\d+)$',proof_log,re.M):
            diagnostic.append([label,name,*rec])

for name,fields,values in [
    ('options','policy case rows predictions proof_B arithmetic_delta_B work_B opening_delta_B field_messages ext mean_trials through_nonce search_ns',rows),
    ('nonces','policy case index file stage offset length work_bits loss nonce prover_ns reader_ns',guards),
    ('contexts','policy case file stage round kind atoms encoded_B squeezed_B ext offset',events),
    ('tails','policy case stage jobs suffix fields elapsed_ns',diagnostic)]:
    with lzma.open(tab/(name+'.csv.xz'),'xt',preset=3) if name=='contexts' else (tab/(name+'.csv')).open('x') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(fields.split())
        w.writerows(values)
