"""I0535. Reconstruct every selected polynomial and count exact overflow records."""
from pathlib import Path
import sys, ctypes as ct, hashlib
import numpy as np
folder=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(folder/'folded-prefix'))
import registered as reg
model,work,out=map(Path,sys.argv[1:])
get=reg.read(model)
fn=ct.CDLL(str((work/'shift.dylib').resolve())).scan
fn.argtypes=[ct.c_int,ct.c_int,ct.c_void_p,ct.c_int,ct.c_void_p,ct.c_void_p]
fn.restype=None
widths=np.array([6,8,10,12,16],dtype='<i4')
def audit(a):
    a=np.ascontiguousarray(a)
    h=np.zeros((len(widths),7),dtype='<i8')
    fn(*a.shape,a.ctypes.data,len(widths),widths.ctypes.data,h.ctypes.data)
    return h
arms=[(24,8,6),(26,9,7),(26,9,6),(28,9,7),(28,9,8),(30,10,8),(32,11,9)]
data=[]
for l in range(28):
    def src(name):return get(f'model.layers.{l}.'+name)
    for tag,weight in [('U',src('mlp.up_proj')*src('post_attention_layernorm')),
        ('D',src('mlp.down_proj')),('V',src('self_attn.v_proj')*src('input_layernorm')),
        ('O',src('self_attn.o_proj'))]:
        for b in sorted({u if tag in 'UD' else v for _,u,v in arms}):
            code=np.floor(np.ldexp(weight.astype(float),b+6)+.5).astype('<i4')
            m=(code+4)>>3
            y=(m+4)>>3
            d1=m-(y<<3)
            d2=code-(m<<3)
            assert d1.min()>=-4 and d1.max()<4 and d2.min()>=-4 and d2.max()<4
            assert np.array_equal((y<<6)+(d1<<3)+d2,code)
            peak=int(abs(y).max())
            assert 2*peak<1<<20
            digest=hashlib.sha256(code).hexdigest()
            g1,g2,both=map(int,(np.count_nonzero(d1),np.count_nonzero(d2),np.count_nonzero((d1!=0)&(d2!=0))))
            r,c=audit(y),audit(y.T)
            for k,bits in enumerate(widths):
                B=1<<(int(bits)//2)
                h=(y+B*B//2)>>int(bits)
                q=y-h*B*B
                x0=(q&(B-1))-B//2
                x1=q>>(int(bits)//2)
                assert int(abs(h).max())<32768
                assert x0.min()>=-B//2 and x0.max()<B//2 and x1.min()>=-B//2 and x1.max()<B//2
                assert np.array_equal(x0+B//2+B*x1+B*B*h,y)
                assert r[k,0]==c[k,0]==np.count_nonzero(h)
                assert max(r[k,5],c[k,5])+peak<(32767*B*B)
                t=dict(layer=l,matrix=tag,b=b,bits=int(bits),size=y.size,peak=peak,d1=g1,d2=g2,
                       both=both,fine16=int(((code < -32768)|(code>=32768)).sum()),digest=digest)
                for pre,nums in [('row',r[k]),('col',c[k])]:
                    for key,val in zip(('hits','support','most','remain','shifts','offset','bad'),nums):
                        t[pre+'_'+key]=int(val)
                data.append(t)
    print(l,len(data),flush=True)
reg.save(out,'blocks',data)
agg=[]
for E,u,v in arms:
    for bits in widths:
        t=[s for s in data if s['bits']==bits and s['b']==(u if s['matrix'] in 'UD' else v)]
        def total(k):return sum(s[k] for s in t)
        assert len(t)==112 and total('size')==252*(1<<20)
        rec=dict(E=E,u=u,v=v,bits=int(bits),size=total('size'),d1=total('d1'),d2=total('d2'),
                 both=total('both'),fine16=total('fine16'),peak=max(s['peak'] for s in t),
                 raw=total('col_hits'),raw_bytes=6*total('col_hits'))
        alternatives=[]
        for s in t:
            choices=[(6*s['row_hits'],'raw')]
            for a in ('row','col'):
                channels=(3072 if s['matrix']=='U' else 1024) if a=='row' else {'U':1024,'D':3072,'V':1024,'O':2048}[s['matrix']]
                choices.append((6*s[a+'_remain']+4*channels,a))
            alternatives.append(min(choices,key=lambda x:x[0]))
        rec['best_bytes']=sum(x[0] for x in alternatives)
        for a in ('row','col'):
            rec[a+'_tensors']=sum(x[1]==a for x in alternatives)
            for k in ('support','remain','bad'):
                rec[a+'_'+k]=total(a+'_'+k)
        agg.append(rec)
reg.save(out,'exceptions',agg)
