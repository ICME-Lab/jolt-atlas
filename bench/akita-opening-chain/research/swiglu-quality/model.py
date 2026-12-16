"""I0443. Same g26 core, with the FFN intervention limited to norm/Gate/Up/Down."""
from pathlib import Path
from hashlib import sha256
import json, sys
import numpy as np
import mlx.core as mx

folder=Path(__file__).resolve().parents[1]
for sibling in ('unit-reasoning','virtual-mlp'):
    sys.path.insert(0,str(folder/sibling))
from diagonal import scale, families
import rollout as g
from rollout import u, z, run, work, out, sha, write, uc
qwen=z.qwen
mx.set_cache_limit(512<<20)
settings={f'v{r[1]}':r for r in families if r[2:]==(20,12,10)}
settings['v15']=families[0]
cases=['base','g26','defer','v15','v16','s16','v17','s17','v18','v20']
assert set(settings)=={'v15','v16','v17','v18','v20'}
tags=lambda label: 'v'+label[1:] if label.startswith('s') else label
def raw(layer,name,header,path,n):
    a=header[f'model.layers.{layer}.{name}.weight']
    assert a['dtype']=='BF16'
    z=np.memmap(path,'<u2','r',offset=8+n+a['data_offsets'][0],shape=tuple(a['shape']))
    return (z.astype('<u4')<<16).view('<f4').astype(float)

def load(names,export=()):
    m,fresh=g.build('g26')
    assert m.bits==10 and m.q==12 and m.eps==4295
    m.__class__=Projected
    m.records=[]
    m.inspect=False
    m.bank={a:[] for a in names}
    path=run.root/'model.safetensors'
    with path.open('rb') as f:
        n=int.from_bytes(f.read(8),'little')
        header=json.loads(f.read(n))
    pins={(int(r['h']),int(r['gate']),int(r['up']),int(r['layer'])):r
          for r in uc.read('virtual-mlp/diagonal.csv') if r['down']=='12'}
    for label in export:(work/label).mkdir(exist_ok=True)
    for i in range(28):
        def read(name):return raw(i,name,header,path,n)
        a=read('post_attention_layernorm')
        G=read('mlp.gate_proj')*a
        U=read('mlp.up_proj')*a
        D=np.floor(read('mlp.down_proj')*(1<<12)+.5).astype('<i2')
        assert np.array_equal(D,np.array(m.weights[f'model.layers.{i}.mlp.down_proj.weight']))
        for label in names:
            h,p,v,b,f=settings[label]
            pre,ge,ue,wg,wu=scale(G,U,h,p,v)
            post_g,post_u=ge-pre,ue-pre
            pin=pins[h,p,v,i]
            digest=sha256()
            for name,w in zip(['pre','pg','pu','g','u','d'],[pre,post_g,post_u,wg,wu,D],strict=True):
                digest.update(w)
                if label in export:
                    with (work/label/name).open('wb' if i==0 else 'ab') as stream:stream.write(w)
            assert digest.hexdigest()==pin['sha256'] and float(pin['limit'])>=32
            def integer(w,e):
                return mx.array(w.astype(np.int32)<<e) if e.any() else mx.array(w)
            params=(mx.array((1<<pre).astype(np.int32)),integer(wg,post_g),integer(wu,post_u))
            mx.eval(*params)
            m.bank[label].append(params)
    ax=np.arange(-16384,16385)
    silu=np.floor(ax/(1+np.exp(-ax/1024))+.5).astype('<i4')
    silu[0],silu[-1]=0,16384
    for label in export:silu.tofile(work/label/'lookup')
    m.labels=mx.array(silu)
    return m,fresh

def dot(x,w):
    return qwen.dot(x[None],w[None],wide=True)[0]
def nearest(x,s):
    return (x+(1<<(s-1)))>>s

class Projected(z.Aligned):
    def select(self,label,inspect=False):
        self.mode=label
        self.tag=tags(label)
        self.variant=self.tag in settings
        self.inspect=inspect
        self.records.clear()
        if self.variant:
            self.h,self.p,self.v,self.b,self.f=settings[self.tag]

    def norm(self,x,name):
        if not (self.variant and name.endswith('.post_attention_layernorm')):
            return super().norm(x,name)
        layer=int(name.split('.')[2])
        c,_,_=self.bank[self.tag][layer]
        x=x.astype(mx.int64)
        L=mx.sum(x*x,axis=-1,keepdims=True)
        d=1+qwen.root(4*L+4295)
        r=(1<<(self.h+22))//d
        y=nearest(x*r*c,16).astype(mx.int32)
        if self.inspect:
            w=y.astype(mx.int64)*(512//c)
            self.norm_check=mx.stack([mx.max(mx.abs(y)),mx.max(mx.sum(w*w,axis=1)),
                  mx.max(mx.abs(x)),mx.max(d),mx.max(r),mx.max(d*r)])
        return y

    def gated_output(self,y,mlp):
        if self.mode=='g26':return super().gated_output(y,mlp)
        i=int(mlp.split('.')[2])
        if self.mode=='defer':
            gate=dot(y,self.weights[mlp+'gate_proj.weight'])
            u0=dot(y,self.weights[mlp+'up_proj.weight'])
            bits=self.precision.gate
            lo=16<<bits
            a=nearest(gate,self.bits+self.projection_bits-bits)
            s=mx.where(a<=-lo,0,mx.where(a>=lo,a,self.gate_table[mx.clip(a,-lo,lo).astype(mx.int32)+lo]))
            self.last_shift=self.q*2+bits
        else:
            _,wg,wu=self.bank[self.tag][i]
            gate,u0=dot(y,wg),dot(y,wu)
            a=nearest(gate,self.p-10)
            s=mx.where(a<=-16384,0,mx.where(a>=16384,mx.minimum(a,32768),
                      self.labels[mx.clip(a,-16384,16384).astype(mx.int32)+16384]))
            self.last_shift=self.v+self.b+self.f-10
            if self.mode.startswith('s'):
                u0=nearest(u0,self.v-10)
                self.last_shift=self.b
        value=s.astype(mx.int64)*u0
        if self.mode.startswith('s'):value=nearest(value,10)
        if self.inspect and self.variant:
            self.pending=(y,gate,mx.concatenate([self.norm_check,mx.stack([mx.max(mx.abs(u0)),
                      mx.max(mx.abs(value)),mx.sum(a>32768),mx.max(mx.abs(s))]).astype(mx.int64)]))
        return value

    def linear(self,x,name):
        if self.mode=='g26' or not name.endswith('.mlp.down_proj'):return super().linear(x,name)
        d=self.weights[name+'.weight']
        shift=self.last_shift
        if self.mode.startswith('s'):
            out0=nearest(dot(x.astype(mx.int32),d),shift)
        else:
            # Split into two exactly representable inputs. Divide at the split
            # before the remaining high bits, keeping the nearest offset once.
            hi=dot((x>>22).astype(mx.int32),d)
            lo=dot((x&((1<<22)-1)).astype(mx.int32),d)
            out0=(hi+((lo+(1<<(shift-1)))>>22))>>(shift-22)
        if self.inspect and self.variant:
            h,g0,meta=self.pending
            peak=mx.max(mx.abs(out0))
            self.records.append((h,g0,mx.concatenate([meta,peak.reshape(1)]),out0))
        return out0.astype(mx.int32)
