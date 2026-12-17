"""Inspect registered run 69 frames. Byte counts, never validation of untrusted input."""
from pathlib import Path
import csv,hashlib,json,struct,sys,subprocess
import numpy as np
base=Path(__file__).resolve().parents[2]
out=base/'results/qwen3-packet'
out.mkdir(parents=True,exist_ok=True)
def save(stem,rows):
    with (out/(stem+'.csv')).open('w') as f:
        w=csv.DictWriter(f,rows[0].keys(),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
def read(path):return list(csv.DictReader(path.open()))
def sha(b):return hashlib.sha256(b).hexdigest()

B=65536
def head_cells(s):
    # floor(sqrt(32s+4295)) corrected with integer comparisons
    a=32*s+4295
    r=np.sqrt(a).astype('<i8')
    r-=(r*r>a)
    r+=((r+1)**2<=a)
    z=r*128
    assert z.max()<=1+65535*32768
    q=np.maximum(1,(z-2)//(B-1))
    for k in (1,2,4,8):q|=q>>k
    c=(z-B+q-1)//(2*q)
    d=B+(2*c+1)*q
    lo=np.maximum(d-2*q+1,np.where(q==1,B,(q+1)//2*(B-1)+2))
    hi=np.minimum(d,(q+1)*(B-1)+1)
    lo=np.where(z<B,z,lo)
    hi=np.minimum(np.where(z<B,z,hi),1+65535*32768)
    low=np.maximum(0,(((lo+127)//128)**2-4295+31)//32)
    high=((hi//128+1)**2-4296)//32
    assert np.all((low<=s)&(s<=high)) and np.max(high-low)<2**29
    return r,np.where(z<B,0,q),np.where(z<B,r,c),low,high

def parse(buf,key,req,profile):
    pair=buf.startswith(b'Q3pair02')
    if pair:
        lead,first=struct.unpack_from('<II',buf,8)
        packet=buf[16:16+first]
    else:packet=buf
    assert packet.startswith((b'Q3cuda01',b'Q3cuda02')) and packet[8]==2
    N,R,limit,policy=struct.unpack_from('<4I',req)
    T=N+R-1
    expect=profile[:11]
    sizes={}
    def take(what,n):
        nonlocal j
        sizes[what]=sizes.get(what,0)+n
        j+=n
        return j-n
    def count(what):
        return struct.unpack_from('<I',packet,take(what,4))[0]
    j=0
    take('header',9)
    extra=0
    high_width=[]
    for _ in range(57*T):
        k=take('direction',21)
        d=struct.unpack_from('<Q',packet,k)[0]
        changes=packet[k+20]
        take('jumps',8*(changes!=0)+3*changes)
        width=max(0,((d-1)//B).bit_length()-16)
        if width:
            high_width.append(width)
            extra+=width*128
        take('direction_high',1024*int(width>0))
    heads=[]
    rows=[]
    for layer in range(28):
        for b in range(4):
            cnt=count('qkv')
            take('qkv',cnt*5)
            if b!=3:heads.append(np.frombuffer(packet,'<i8',8*T,take('qk_norm',64*T)))
        rows.append(np.frombuffer(packet,[('shift','<i4'),('total','<u2'),('prev','<u4')],16*T,take('attention',160*T)))
    take('final_hidden',2048*R)
    n=count('gate_tail')
    take('gate_tail',4*n)
    assert j==expect[0]['bytes'],(key,j,expect[0]['bytes'])
    take('step',R)
    kept=20 if policy else 1
    leaders=np.frombuffer(packet,[('id','<u4'),('score','<i8')],R*kept,take('leaders',12*R*kept))['id'].reshape(R,kept)
    take('outsider',0)
    for tile in range(149):
        n=count('vocabulary_fix')
        for _ in range(n):
            idx,change=struct.unpack_from('<Ib',packet,take('vocabulary_fix',5))
            if change<0 and tile*1024+idx%1024 not in leaders[idx//1024]:
                take('outsider',8)
    assert j==sum(v['bytes'] for v in expect[:2])
    take('trace_root',256)
    take('counts',4*65536)
    assert j==sum(v['bytes'] for v in expect[:4]) and (not pair or j==lead)
    assert sum(sizes.values())==j and len(packet)==sum(v['bytes'] for v in expect)
    sizes.update(application=sum(v['bytes'] for v in expect[4:-1]),openings=expect[-1]['bytes'],
                 second=len(buf)-len(packet)-16*pair,framing=16*pair)
    assert sum(sizes.values())==len(buf)
    hs=np.concatenate(heads)
    r,q,c,lower,upper=head_cells(hs)
    width=upper-lower+1
    a=np.concatenate(rows)
    prev=a['prev'].astype('<i8')-4097
    deficit=4096-a['total'].astype('<i8')
    assert deficit.min()>=0 and prev.min()>=0 and (prev<4097*T).all()
    stats=dict(case=key,live=T,steps=R,kept=kept,lead=j,total=len(buf),**sizes)
    lattice=dict(case=key,qk=hs.size,small=int((q==0).sum()),max_norm=hs.max(),max_q=q.max(),
        width_median=int(np.median(width)),width_max=int(width.max()),wide=int((width>B).sum()),
        further=int((width>B*B).sum()),subcell=int(((hs-lower)>=B).sum()),
        extra_bits=int(np.ceil(np.log2((width+B-1)//B)).sum()),
        band_max=max(high_width,default=0),band_bytes=extra,
        attention=a.size,shift_min=a['shift'].min(),shift_max=a['shift'].max(),
        max_deficit=deficit.max(),max_prev_delta=prev.max(),zero_deficit=np.count_nonzero(deficit==0),
        short_prior=np.count_nonzero(prev<B),jump_bytes=sizes['jumps'])
    return stats,lattice

def cases(raw,inputs,verify):
    records=base/'results/qwen3-soundness/paired'
    saved={r['case']:r for r in read(records/'verified.csv')}
    for c in json.loads((inputs/'bench.json').read_bytes()):
        for i,name in enumerate(c['requests']):
            stem=c['label']+'-'+str(i)
            file=raw/(stem+'.proof')
            if not file.exists():continue
            packet=file.read_bytes()
            h=saved.pop(name)
            assert len(packet)==int(h['bytes']) and sha(packet)==h['digest']
            req=(inputs/(name+'.ids')).read_bytes()
            record=json.loads((verify/(stem+'.json')).read_bytes())
            assert len(packet)==record['packet_bytes']
            yield name,packet,req,record
    assert not saved

if __name__=='__main__':
    sizes=[]; cells=[]; times=[]
    for name,packet,req,row in cases(*map(Path,sys.argv[1:4])):
        s,z=parse(packet,name,req,row['profile'])
        sizes.append(s)
        cells.append(z)
        times.append(dict(case=name,**{p['phase']+'_ms':round(p['seconds']*1e3,6) for p in row['profile'][:11]}))
    save('sizes',sizes)
    save('cells',cells)
    save('first-lane',times)
    print(sizes[0])
    print(cells[0])
