"""Static Qwen3-0.6B certificate, with no calibration traces or model execution."""
from pathlib import Path
from hashlib import file_digest,sha256
import csv,json,math,sys
import numpy as np

root,out=map(Path,sys.argv[1:])
path=root/'model.safetensors'
with path.open('rb') as f:
    assert file_digest(f,'sha256').hexdigest()=='f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b'
    f.seek(0)
    n=int.from_bytes(f.read(8),'little')
    header=json.loads(f.read(n))

def read(name):
    a=header[f'model.layers.{layer}.{name}.weight']
    assert a['dtype']=='BF16'
    z=np.memmap(path,'<u2','r',offset=8+n+a['data_offsets'][0],shape=tuple(a['shape']))
    return (z.astype('<u4')<<16).view('<f4').astype(float)

def code(w,q):
    return np.floor(np.ldexp(w,q)+.5).astype('<i4')

def lengths(w,L):
    a=w.astype(np.int64)
    assert w.shape==(3072,1024) and np.abs(a).max()<2**24
    return np.array([math.isqrt(L**2*int(x)) for x in (a*a).sum(1)],dtype=np.int64)

def rel(w,x,q):
    return math.sqrt(np.square(w-np.ldexp(x.astype(float),-q)).sum()/np.square(w).sum())

def save(file,rows):
    with (out/file).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        w.writeheader()
        w.writerows(rows)

rows=[]
codes=[]
for layer in range(28):
    gain=read('post_attention_layernorm')
    g=read('mlp.gate_proj')*gain
    u=read('mlp.up_proj')*gain
    d=read('mlp.down_proj')
    assert gain.shape==(1024,) and d.shape==(1024,3072)
    down={b:code(d,b) for b in (10,12)}
    for h in range(5,11):
        L=32*(1<<h)+16
        for gu in (16,17,18,19,20,21):
            w=code(g,gu-h)
            width=lengths(w,L)
            codes.append(dict(layer=layer,h=h,total=gu,peak=int(abs(w).max()),zero=int((w==0).sum()),
                              radius=int(width.max()),relative=rel(g,w,gu-h),unit_rms=2**(-h)/math.sqrt(12),
                              weight_sha256=sha256(w).hexdigest()))
        for v in (18,20,22):
            a=code(u,v-h)
            M=lengths(a,L)
            relative=rel(u,a,v-h)
            for b,f in [(10,8),(12,10)]:
                D=down[b]
                assert int(M.max())*int(abs(D).max())*3072 < 2**63
                base=abs(D)@M
                peak=int(base.max())
                ratio=((1<<62)//peak)
                rows.append(dict(layer=layer,h=h,up=v,down=b,label=f,shift=v+b+f-10,L=L,
                       up_word=int(abs(a).max()),down_word=int(abs(D).max()),up_max=int(M.max()),
                       max_coefficient=peak,max_label=ratio,max_real=ratio/(1<<f),relative_up=relative,
                       bound_at_16=peak*(16<<f),bound_at_64=peak*(64<<f),
                       bound_sha256=sha256(base.astype('<i8')).hexdigest()))
    if layer%4==3:print(layer+1,flush=True)
save('gate.csv',codes)
save('envelope.csv',rows)
print('h, total, worst relative matrix error, max coefficient, max raw gate')
for h in range(5,11):
    print(h,[(p,round(max(r['relative'] for r in codes if r['h']==h and r['total']==p),5),
           max(r['peak'] for r in codes if r['h']==h and r['total']==p),
           max(r['radius'] for r in codes if r['h']==h and r['total']==p)) for p in (16,18,20)])
for v in (18,20,22):
    for b in (10,12):
        group=[r for r in rows if r['up']==v and r['down']==b and 6<=r['h']<=9]
        print('up,down,shift,worst allowed clip,max word',v,b,group[0]['shift'],
              min(r['max_real'] for r in group),max(r['up_word'] for r in group),flush=True)
