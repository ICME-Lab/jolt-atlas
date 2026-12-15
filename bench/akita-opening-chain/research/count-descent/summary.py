"""Independent Rust verification plus paired, per-sample device comparisons."""
from pathlib import Path
from statistics import median, mean
import csv, hashlib, json, sys, shutil
from corpus import cases, label, run

root,trial,out=map(lambda x:Path(x).resolve(),sys.argv[1:])
out.mkdir(exist_ok=True,parents=True)
for name in ['samples.csv','resources.csv','device.json','checks.csv']:
    shutil.copyfile(trial/name,out/name)

def parse(f):
    return list(csv.DictReader((out/(f+'.csv')).open()))

def save(f,rows):
    with (out/(f+'.csv')).open('w') as g:
        w=csv.DictWriter(g,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)

def digest(b): return hashlib.sha256(b).hexdigest()
info=json.loads((out/'device.json').read_text())
assert info['sha256']==digest((root/'device/grid.ptx').read_bytes())
received={r['case']:r for r in parse('checks')}
assert list(received)==[label(*c) for c in cases()]
samples=parse('samples')
assert len(samples)==len(received)*len(info['variants'])*info['repeats']==504
audit,measure,ratios=[],[],[]
for case in cases():
    key=label(*case)
    row=received[key]
    w,qa,twin,zero=case
    panels=w*(4 if qa else 1)
    k=panels.bit_length()+4
    n=k+16
    assert int(row['n'])==n
    plane=32*panels*(1+twin)
    assert plane==int(row['planes'])
    rounds=16*k+120+15*twin
    expected=16*(plane+2*rounds+1+15*zero)
    proof=bytes.fromhex(row['proof'])
    receipt=bytes.fromhex(row['receipt'])
    assert int(row['wire_B'])==len(proof)==expected
    assert len(receipt)==(n+4)*16
    path=root/key
    (path/'cuda').write_bytes(proof)
    (path/'device').write_bytes(receipt)
    assert proof==(path/'ordinary').read_bytes(),(key,'first different field',next(i//16 for i,(a,b) in enumerate(zip(proof,(path/'ordinary').read_bytes())) if a!=b))
    assert receipt==(path/'reader').read_bytes()
    run(root,'check',case)
    audit.append(dict(case=key,planes=plane,quadratics=rounds,root_bits=k+twin,
        final_bits=n,proof_B=len(proof),matched_bytes=len(proof)+len(receipt),roots_sha256=digest(proof[:16*plane]),
        proof_sha256=digest(proof),terminal_sha256=digest(receipt),length_checks=2))
    devices={}
    for mode in info['variants']:
        data=[r for r in samples if r['case']==key and r['variant']==mode]
        assert sorted(int(r['order']) for r in data)==[i for i in range(3) for _ in range(4)]
        assert [int(r['sample']) for r in data]==list(range(1,13))
        def times(name):return [float(r[name]) for r in data]
        def fixed(name):
            v,={int(r[name]) for r in data}
            return v
        def mid(name):return round(median(times(name)),3)
        retained=fixed('retained_B')
        assert retained==16*(2*(panels<<21)*(1+twin)//int(mode[-1])-plane)
        assert fixed('scratch_B')==32*(3<<(n-3))
        d=times('device_us')
        devices[mode]=d
        measure.append(dict(case=key,variant=mode,samples=len(data),nodes=fixed('launches'),
            hist_B=fixed('hist_B'),short_B=fixed('short_B'),retained_B=retained,scratch_B=fixed('scratch_B'),
            main_B=retained+sum(fixed(f) for f in ['short_B','hist_B','scratch_B']),
            setup_us=mid('setup_us'),median_us=mid('device_us'),mean_us=round(mean(d),3),
            min_us=min(d),max_us=max(d),sync_us=mid('sync_us'),return_us=mid('return_us')))
    for name in ['Direct4','Direct8']:
        d=[b-a for a,b in zip(devices[name],devices['Short4'])]
        ratios.append(dict(case=key,candidate=name,reference='Short4',faster=sum(t>0 for t in d),
            samples=len(d),median_saved_us=round(median(d),3),median_ratio=round(median(
                b/a for a,b in zip(devices[name],devices['Short4'])),4)))
    print(key,len(proof),*[round(median(x),2) for x in devices.values()],flush=True)
save('verified',audit)
save('cost',measure)
save('paired',ratios)
print('matched',sum(x['matched_bytes'] for x in audit),'bytes, roots',sum(x['planes'] for x in audit),
      'quadratics',sum(x['quadratics'] for x in audit))
