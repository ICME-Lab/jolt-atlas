"""I0583. QKV and Gate codes, exact exceptions or recalculated dyadic column grids."""
from pathlib import Path
import csv,hashlib,math,sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'folded-prefix'))
import registered as reg
if not __debug__:raise RuntimeError('enable assertions')
checkpoint,work,out=map(Path,sys.argv[1:])
def read(p):
    with (out.parent/p).open() as f:return list(csv.DictReader(f))
def sha(a):return hashlib.sha256(a).hexdigest()
def channels(e):
    f=e.copy()
    n=0
    while f.size>1:
        a,b=f[::2],f[1::2];n+=np.count_nonzero(a!=b)
        f=np.unique(np.column_stack((a,b)),axis=0,return_inverse=True)[1].reshape(-1)
    return int(n)
def exact(a,b):
    high=(a+(1<<(b-1)))>>b
    code=a-(high<<b)
    assert -(1<<(b-1))<=code.min() and code.max()<1<<(b-1)
    assert -32768<=high.min() and high.max()<32768 and np.array_equal(code+(high<<b),a)
    return int(np.count_nonzero(high))
raw=reg.read(checkpoint)
pinned={(int(r['layer']),r['op'],int(r['b'])):r['sha256'] for r in read('level-history/digests.csv')}
source={(int(r['layer']),r['op'],int(r['h']),int(r['bits'])):r for r in read('folded-prefix/weights.csv')}
seen={(int(r['layer']),r['op']):r['sha256'] for r in read('deferred-updates/inner.csv')}
prior=read('width-catalog/counts.csv')
records=[];matrix=[];qkv=hashlib.sha256()
with (work/'qkv').open('wb') as file:
    for l in range(28):
        def get(k):return raw(f'model.layers.{l}.'+k)
        for op,name in zip('QKVG',reg.names[:4],strict=True):
            h,b=(8,10) if op=='G' else (10,16)
            w=get(name)*get('post_attention_layernorm' if op=='G' else 'input_layernorm')
            a,o,e,digest=reg.pack(w,b)
            ref=source[l,name,h,b]
            assert sha(a)==pinned[l,name,b] and digest==ref['sha256'] and int(ref['shifted'])==np.count_nonzero(e)
            if op in 'VG':assert seen[l,op]==sha(a)
            if op!='G':
                qkv.update(a);a.tofile(file)
                assert int(ref['bound'])<=2**44
            blocks=a.size>>20
            assert a.shape==(blocks*1024,1024)
            matrix.append(dict(layer=l,op=op,blocks=blocks,logical=sha(a),code=sha(o),diagonal=sha(e),shifted=np.count_nonzero(e),
                         top=e.max(),varying=channels(e),bound=ref['bound']))
            x=np.ldexp(w.astype(float),b)
            low,high=x.min(0),x.max(0)
            norm=int(np.square(a.astype('<i8')).sum())
            assert norm>0
            for t in range(8,17):
                edge=1<<(t-1)
                p=e.copy()
                while True:
                    f=np.ldexp(1.,p)
                    m=(low<(-edge-.5)*f)|(high>=(edge-.5)*f)
                    if not m.any():break
                    p[m]+=1
                for mode,z in [('logical',np.zeros_like(e)),('code',e),('cap',np.minimum(e+2,p)),('free',p)]:
                    if mode=='logical':v=a
                    elif mode=='code':v=o.astype('<i4')
                    else:v=np.floor(np.ldexp(x,-z)+.5).astype('<i4')
                    n=exact(v,t);delta=(v<<z)-a
                    changed=np.count_nonzero(delta)
                    shift=int(np.count_nonzero(z))
                    assert int(z.max())<64 and (mode!='free' or n==0)
                    assert mode in ('free','cap') or changed==0
                    assert t!=16 or changed==0
                    sq=np.square(delta.astype('<i8')).sum() if changed else 0
                    switch=channels(z) if shift else 0
                    records.append(dict(layer=l,op=op,bits=t,mode=mode,points=n,columns=shift,peak=z.max(),lines=switch*blocks,
                        changed=changed,rows=int(np.count_nonzero(delta.any(1))),words=v.size,entries=len(v),
                        norm=norm,error=sq,maximum=int(abs(delta).max())))
        if l%7==6:print(l+1,'layers',flush=True)
assert (work/'qkv').stat().st_size==112*2**22
summary=[]
for group in ('Q','K','V','G','QKV','QKVG'):
    for mode in ('logical','code','cap','free'):
        for t in range(8,17):
            a=[v for v in records if v['op'] in group and v['mode']==mode and v['bits']==t]
            assert len(a)==len(group)*28
            def total(k):return sum(int(v[k]) for v in a)
            d={k:total(k) for k in ('points','columns','lines','words','changed','entries','rows','norm','error')}
            if group=='G' and mode=='logical' and t not in (14,15):
                assert d['points']==int(next(v for v in prior if v['role']=='G' and int(v['bits'])==t)['exceptions'])
            size=6*d['points']+(2*(len(a)+d['columns']) if mode!='logical' else 0)
            summary.append(dict(op=group,bits=t,mode=mode,**d,peak=max(v['peak'] for v in a),maximum=max(v['maximum'] for v in a),
                         side=size,relative=math.sqrt(d['error']/d['norm'])))
for name,rows in [('matrices',matrix),('cases',records),('summary',summary)]:reg.save(out,name,rows)
print('QKV',qkv.hexdigest())
for v in summary:
    if v['op']=='QKVG' and v['bits'] in (10,12,14,16):
        print(*(v[k] for k in ('bits','mode','points','columns','lines','changed','maximum','side','relative')))
