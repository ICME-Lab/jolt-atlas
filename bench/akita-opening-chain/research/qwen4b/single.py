"""I0644. Registered per-channel integer ceilings at the actual FFN widths."""
from pathlib import Path
import csv,sys,math
import numpy as np
here=Path(__file__).resolve()
out=here.parents[2]/'results/qwen4b'
out.mkdir(exist_ok=True)
sys.path.insert(0,str(here.parent.parent/'qwen35-transfer'))
import four_data,decoder_data
if not __debug__:raise RuntimeError('enable checks')
A=four_data.model
B=decoder_data.model
def save(name,rows):
    with (out/(name+'.csv')).open('w') as f:
        w=csv.DictWriter(f,rows[0],lineterminator='\n')
        w.writeheader();w.writerows(rows)
def source(work,model):
    if model==A:
        data,_=four_data.assemble(work)
        return lambda i,match: ((name,shape,buf) for name,shape,buf in data(f'model.layers.{i}.') if match(name))
    data,_=decoder_data.decoder(work)
    def load(i,match):
        p=f'model.language_model.layers.{i}.'
        for name,info,buf in data(lambda x:x.startswith(p) and match(x[len(p):])):
            assert info['dtype']=='BF16'
            yield name[len(p):],info['shape'],buf
    return load
def bf(buf,shape):return (np.frombuffer(buf,'<u2').astype('<u4')<<16).view('<f4').reshape(shape)
def target(name):return name.startswith('mlp.') or name=='post_attention_layernorm.weight'
def layer(src,i,m):
    w={name:bf(buf,shape) for name,shape,buf in src(i,target)}
    norm=w.pop('post_attention_layernorm.weight').astype(float)+int(m==B)
    return [w[f'mlp.{k}_proj.weight'] for k in ['gate','up','down']]+[norm]
def bits(x,n):return np.floor(np.ldexp(x,n)+.5).astype('<i4')
def cauchy(x,bound):
    m=int(np.abs(x).max())
    assert m*m*x.shape[1]<2**53
    v=x.astype(float)
    sq=np.einsum('ij,ij->i',v,v)
    return np.fromiter((math.isqrt(int(q)*bound) for q in sq),'<i8')
def cap(d,v):
    # Exact dot products of nonnegative integers in base 2^k, each sum below 2^53.
    assert len(v)==d.shape[1] and v.min()>=0
    w=np.abs(d.astype(float))
    k=53-(int(w.max())*len(v)).bit_length()
    assert 0<k<=52
    a=np.zeros(len(w),dtype=object)
    for t in range(0,int(v.max()).bit_length(),k):
        q=w@((v>>t)&((1<<k)-1)).astype(float)
        assert q.max()<2**53
        a+=q.astype('<i8').astype(object)*(1<<t)
    for i in [0,len(d)//2,int(a.argmax())]:
        assert a[i]==sum(abs(int(x))*int(y) for x,y in zip(d[i],v))
    return a
def stat(w):
    return int(w.min()),int(w.max()),int(np.count_nonzero((w< -32768)|(w>32767)))
def inspect(work):
    rows=[];arms=[]
    for model,n,m,depth in [(A,2560,9728,36),(B,1024,3584,24)]:
        src=source(work,model)
        bound=(n*(2*256**2+2*256+1)-1)//2
        for i in range(depth):
            g,u,d,gain=layer(src,i,model)
            assert g.shape==u.shape==(m,n) and d.shape==(n,m)
            gate=bits(g*gain,10)
            up=bits(u*gain,12)
            down=bits(d.astype(float),12)
            del g,u,d
            gc=cauchy(gate,bound);uc=cauchy(up,bound)
            gu,uu,du=stat(gate),stat(up),stat(down)
            u0=(up+4)//8; u1=up-8*u0
            d0=(down+4)//8; d1=down-8*d0
            a0=cauchy(u0,bound);a1=cauchy(u1,bound)
            f8=(gc+512)//1024;f5=(gc+4096)//8192
            assert int(uc.max())*int(f8.max())<2**63
            r=dict(model=model,layer=i,width=n,hidden=m,sq_cap=bound,
                   gain_min=gain.min(),gain_max=gain.max(),gate_min=gu[0],gate_max=gu[1],gate_wide=gu[2],
                   up_min=uu[0],up_max=uu[1],up_wide=uu[2],down_min=du[0],down_max=du[1],down_wide=du[2],
                   gate_cap=gc.max(),gate_out=(gc>2**30).sum(),up_cap=uc.max(),fine_multiply=(uc*f8).max(),
                   split_carry=stat(u0)[2]+stat(d0)[2])
            rows.append(r)
            def add(name,p,z):
                top=max(z)
                arms.append(dict(model=model,layer=i,arm=name,prefix=p,argmax=int(z.argmax()),envelope=top,
                    bits=top.bit_length(),above61=sum(z>=2**61),above63=sum(z>=2**63),
                    no_lift=sum(z+2**60>=2**64-59)))
                return top
            split=add('mixed',34,cap(d0,a0*f8+a1*f5)+cap(d1,a0*f5))
            for j in [0,1,2,3]:
                v=(gc+(512<<j))//(1024<<j)
                z=add('fine'+str(8-j),40-j,cap(down,uc*v))
                if not j:whole=z
            print(model,i,gu[2],uu[2],du[2],int(gc.max()),split,whole,flush=True)
            del gate,up,down,u0,u1,d0,d1
        save('channels',rows);save('scale',arms)
if __name__=='__main__':inspect(Path(sys.argv[1]))
