"""I0635. Merge the two alphabets and predict the packet delta before native openings."""
import csv, hashlib, lzma
from pathlib import Path
from collections import defaultdict
if not __debug__: raise RuntimeError("enable assertions")
root=Path(__file__).resolve().parents[2]/"results"
here=root/"qwen35-transfer"
def read(p):
    with (root/p).open() as f:return list(csv.DictReader(f))
old={a['case']:a for a in read('qwen3-row-cost/run80/cover-layout.csv') if a['arm']=='cover'}
w={(a['case'],int(a['h']),a['arm']):a for a in read('qwen35-transfer/wide-device.csv')}
rows=defaultdict(list)
with lzma.open(here/'wide-steps.csv.xz','rt') as f:
    for a in csv.DictReader(f):rows[a['case'],int(a['h']),a['arm']].append(a)
assert len(rows)==150 and len(w)==180 and len(old)==18
out=[]
for case,a in old.items():
    n=int(a['padded']); k=int(a['lanes'])
    src=case if (case,16,'static') in rows else 'basefresh'
    h=18 if n>=256 else 16
    word=w[case,h,'extended' if h==18 else 'static']
    for b in [16,17,18,19,20]:
        for mode in ['static','extended']:
            price=w[case,b,mode]
            r=sorted(rows[src,b,mode],key=lambda x:int(x['t']))
            assert [int(x['t']) for x in r]==list(range(int(price['targets'])))
            j=bytes(int(x['j'])-1 for x in r)
            assert hashlib.sha256(j).hexdigest()==price['hash']
            assert sum(int(x['bytes']) for x in r)==int(price['list_B'])==5*int(price['positive'])+13*int(price['edges'])-8*len(r)*int(price['k'])
            if b==h and price==word:
                for x in r:
                    m=int(x['m']); s=8192*int(x['j']); e=int(x['e'])
                    assert m<=min(8175 if h==18 else 1024,(2**32-1-514068800)//s) and e<=16
                    # For h=18 the winning j remains admissible with the stricter registration radius.
                    assert h==16 or m+e<=8175-16
    assert int(word['max_count'])<2**24
    H=(int(word['zero'])+int(word['padding']))>>24 if h==18 else 0
    assert 0<=H<=9
    N=1024*n*(960 if n==1024 else 1024)
    D=65536*(2**32-1)+(2**18*(2**24-1)+H*2**24 if h==18 else 0)
    if h==18:assert D>=N and D**2*2**159<(2**64-59)**4
    c=96*65536//(1024*n) if h==18 else 0
    width=470+min(32,2048//n)+c
    assert width<=512
    delta=(4608+32*c) if h==18 else 0
    fixed=36 if h==18 else 0
    save=int(w[case,16,'static']['list_B'])-int(word['list_B'])
    out.append(dict(case=case,padded=n,lanes=k,h=h,width=width,extra_planes=c,
        zero_upper=H,shared_B=fixed,app_per_lane_B=delta,list_saving_B=save,cover_B=int(a['new']),
        predicted_B=int(a['new'])+fixed+k*delta-save,hash=word['hash']))
with (here/'wide-merge.csv').open('w') as f:
    writer=csv.DictWriter(f,out[0],lineterminator='\n')
    writer.writeheader();writer.writerows(out)
