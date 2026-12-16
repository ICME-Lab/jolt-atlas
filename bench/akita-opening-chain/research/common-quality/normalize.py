"""I0435. One dyadic probability mass and an optional final-only rounding."""
from pathlib import Path
import csv, gc, hashlib, json, math, sys
import mlx.core as mx
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'unit-calibration'))
import calibrate as uc
from calibrate import u,z,run,work,out,write,read,sha

specs=dict(r20=(20,1),r20sep=(20,1),r20k4=(20,4),r24k4=(24,4),
           r28=(28,1),r28k16=(28,16),r20sink=(20,1))
tau=64*math.sqrt(128)*(26/16)**2

choose=mx.fast.metal_kernel(
    name="dyadic_row",input_names=["gap","e"],output_names=["weight","aux"],
    header="""
    inline long sum_mass(long x) {
        uint lo=simd_sum(uint(x & 65535L));
        uint hi=simd_sum(uint(x >> 16));
        return long(lo)+(long(hi)<<16);
    }
    """,
    source="""
    uint row=thread_position_in_grid.x/32, lane=thread_index_in_simdgroup;
    uint n=gap_shape[2], idx=row*n;
    int low=-1, high=32768;
    while(high-low>1){
        int mid=(low+high)/2;
        long sum=0;
        for(uint j=lane;j<n;j+=32)
            sum+=e[min(gap[idx+j]+mid,131071)];
        if(sum_mass(sum)>long(A)) low=mid;
        else high=mid;
    }
    long s=0,t=0;
    for(uint j=lane;j<n;j+=32){
        int g=min(gap[idx+j]+high,131071);
        s+=e[g];
        t+=g==0?A+1:e[g-1];
    }
    long m=sum_mass(s), next=sum_mass(t);
    long k=(K*(long(A)-m))/(next-m);
    long d=K*(long(A)-m)-k*(next-m);
    uint self=n-gap_shape[1]+row%gap_shape[1];
    for(uint j=lane;j<n;j+=32){
        int g=min(gap[idx+j]+high,131071);
        long x=e[g], y=g==0?A+1:e[g-1];
        weight[idx+j]=int((K-k)*x+k*y+(j==self?d:0));
    }
    if(lane==0){
        aux[5*row]=high; aux[5*row+1]=m; aux[5*row+2]=next;
        aux[5*row+3]=k; aux[5*row+4]=d;
    }
    """,
)

def make(name):
    bits,K=specs[name]
    A=(1<<bits)//K
    table=np.floor(A*np.exp(-np.arange(131072)/tau)+.5).astype('<i4')
    assert table[0]==A and table[65534]==0 and np.all(np.diff(table)<=0)
    m,fresh,c=u.make(26,8)
    ref=next(r for r in read('grid-transfer/labels.csv') if r['mode']=='g26')
    assert c['gain_digest']==ref['gain_digest'] and m.q==12
    m.__class__=Projected
    m.mode,m.mass_bits,m.K,m.A,m.exp=name,bits,K,A,mx.array(table)
    m.track,m.inspect,m.skips,m.archive,m.calls=False,True,None,None,0
    m.logs,m.proj,m.counters=[],[],[]
    if name.endswith('sink'):
        a=[int(r['local']) for r in read('sink-quality/masks.csv') if r['mode']=='sink128']
        assert len(a)==224 and sum(a)==128
    else:a=[0]*224
    m.mask=np.array(a,'u1').reshape(28,8)
    m.local=mx.array(np.repeat(m.mask,2,axis=1).astype(bool)[:,:,None,None])
    m.cpu=False
    return m,fresh,table

class Projected(z.Aligned):
    def attention_output(self,q,k,v,mask):
        h,n,t=q.shape[0]//16,q.shape[1],k.shape[1]
        layer=self.calls%28
        self.calls+=1
        if self.mode.endswith('sink'):
            i=mx.arange(t-n,t)[None,:,None]
            j=mx.arange(t)[None,None,:]
            shift=0 if self.skips is None else mx.repeat(self.skips,16)[:,None,None]
            mask=mask&(~mx.tile(self.local[layer],(h,1,1))|(j<shift+32)|(j>i-96))
        scores=z.qwen.dot(q,k,wide=True)
        top=mx.max(mx.where(mask,scores,-(1<<62)),axis=-1,keepdims=True)
        gap=mx.where(mask,top-scores,131072).astype(mx.int32)
        w,aux=choose(inputs=[gap,self.exp],grid=(32*h*16*n,1,1),threadgroup=(32,1,1),
           template=[('A',self.A),('K',self.K)],output_shapes=[gap.shape,(16*h,n,5)],
           output_dtypes=[mx.int32,mx.int64])
        num=z.qwen.dot(w,v.transpose(0,2,1),wide=True)
        if self.inspect:
            c,M,F,k0,d=[aux[:,:,i] for i in range(5)]
            raw=mx.where(mask,top-scores+c[:,:,None],0)
            total=mx.sum(w.astype(mx.int64),axis=2)
            worst=mx.stack([mx.max(raw),mx.sum(raw>=131072),mx.max(mx.abs(q)),mx.max(mx.abs(k)),
                mx.max(mx.abs(v)),mx.max(mx.abs(num)),mx.min(w),mx.max(c),mx.max(M),mx.min(F),
                mx.min(k0),mx.max(k0),mx.min(d),mx.max(d),mx.max(d-F+M),
                mx.max(mx.abs(total-(1<<self.mass_bits))),mx.sum(d),mx.sum(k0)])
            mx.eval(worst,num)
            self.logs.append(np.array(worst))
            self.peaks=mx.repeat(mx.max(mx.abs(v),axis=1),2,axis=0).reshape(1,1,-1)
            if self.cpu and layer in (0,13,27) and t==1024:
                g=np.array(gap)[:,-1].astype(np.int64)
                vt=np.repeat(np.array(v,dtype=np.int64),2,axis=0)
                E=np.array(self.exp,dtype=np.int64)
                host=[]
                for a,s in enumerate(g):
                    lo,hi=-1,32768
                    while hi-lo>1:
                        mid=(lo+hi)//2
                        if E[np.minimum(s+mid,131071)].sum()>self.A:lo=mid
                        else:hi=mid
                    x=E[np.minimum(s+hi,131071)]
                    y=np.where(s+hi==0,self.A+1,E[np.clip(s+hi-1,0,131071)])
                    q0,rem=divmod(self.K*(self.A-x.sum()),y.sum()-x.sum())
                    vec=(self.K-q0)*x+q0*y
                    vec[-1]+=rem
                    assert vec.sum()==1<<self.mass_bits
                    host.append(vec@vt[a])
                self.test=np.array(host).reshape(-1)
                assert np.array_equal(self.test,np.array(num)[:,-1].reshape(-1))
            if self.archive is not None:
                for key,r in [('q',q),('k',k[:,-n:]),('v',v[:,-n:])]:
                    x=self.archive[key]
                    y=np.array(r)
                    assert np.array_equal(y,y.astype(x.dtype))
                    x[layer,:,t-n:t]=y
                self.where=(layer,t-n,t)
        elif self.skips is not None:
            shifted=mx.where(mask,top-scores+aux[:,:,0:1],0)
            self.counters.append(mx.max(shifted.reshape(h,16,n,t),axis=(1,3)))
        if self.mode=='r20sep':
            return ((num+(1<<(self.mass_bits-1)))>>self.mass_bits).astype(mx.int32)
        return num

    def linear(self,x,name):
        if not name.endswith('.self_attn.o_proj'):return super().linear(x,name)
        w=self.weights[name+'.weight']
        if self.mode=='r20sep':
            acc=z.qwen.dot(x[None],w[None],wide=True)[0]
            shift=12
        else:
            # Left inputs can exceed int32. Split exactly before both tiled products.
            top=x>>22
            low=(x&((1<<22)-1)).astype(mx.int32)
            a=z.qwen.dot(top.astype(mx.int32)[None],w[None],wide=True)[0]
            b=z.qwen.dot(low[None],w[None],wide=True)[0]
            acc=(a<<22)+b
            shift=12+self.mass_bits
        y=((acc+(1<<(shift-1)))>>shift).astype(mx.int32)
        if self.inspect:
            envelope=z.qwen.dot(self.peaks,mx.abs(w)[None],wide=True)
            t=mx.stack([mx.max(envelope),mx.max(mx.abs(acc)),mx.max(mx.abs(y)),
                        mx.max(mx.sum(mx.abs(w.astype(mx.int64)),axis=1))])
            mx.eval(t,y)
            self.proj.append(np.array(t))
            if getattr(self,'test',None) is not None:
                ref=self.test
                if self.mode=='r20sep':ref=(ref+(1<<19))>>20
                product=np.array(w,dtype=np.int64)@ref
                assert np.array_equal(product,np.array(acc[-1]))
                assert np.array_equal((product+(1<<(shift-1)))>>shift,np.array(y[-1]))
                self.test=None
            if self.archive is not None:
                l,a,b=self.where
                self.archive['o'][l,a:b]=np.array(y)
                if not a:
                    weight=np.array(w)
                    assert np.array_equal(weight,weight.astype('<i2'))
                    self.archive['w'][l]=weight
        return y

def fixture(m,table):
    p=work/m.mode
    p.mkdir(exist_ok=True)
    m.mask.tofile(p/'mask')
    table.tofile(p/'e')
    m.archive={}
    for key,dtype,shape in [('q','<i2',(16,1024,128)),('k','<i2',(8,1024,128)),
               ('v','<i4',(8,1024,128)),('o','<i4',(1024,1024)),('w','<i2',(1024,2048))]:
        m.archive[key]=np.memmap(p/key,dtype,mode='w+',shape=(28,*shape))

def score(tag):
    m,fresh,table=make(tag)
    hashes,scores,checks=[],[],[]
    for off,n in uc.test:
        m.cpu=off==100000
        if m.cpu and tag in ('r20','r20sink'):fixture(m,table)
        result=run.score(m,fresh,tag,off,n)
        scores.append(result)
        rows=np.stack(m.logs).reshape(n//128,28,18)
        stage=np.stack(m.proj).reshape(n//128,28,4)
        m.logs.clear()
        m.proj.clear()
        maxima=rows.max(0)
        maxima[:,[6,9,10,12]]=rows.min(0)[:,[6,9,10,12]]
        maxima[:,16:]=rows.sum(0)[:,16:]
        for l,(a,b) in enumerate(zip(maxima,stage.max(0),strict=True)):
            assert a[6]>=0 and a[8]<=m.A<a[9] and 0<=a[10]<=a[11]<m.K
            assert a[12]>=0 and a[14]<0 and a[15]==0
            assert a[4]<=2**23 and a[5]<=2**52 and b[3]<=2**25
            # Reserve 2^48 for recombining the 22-bit split and positive half offset.
            limit=(1<<63)-(1<<48) if m.mass_bits==28 else 1<<62
            assert int(b[0])*(1<<m.mass_bits)<=limit,(tag,off,l,b)
            assert b[1]<=1<<62 and b[2]<=1<<22,(tag,off,l,b)
            row=dict(mode=tag,offset=off,length=n,layer=l)
            row.update(zip('gap overflow q k v num min_weight shift max_mass min_previous kmin kmax dmin dmax excess mass_error dsum ksum'.split(),
                           map(int,a),strict=True))
            row.update(zip('envelope accumulator output norm'.split(),map(int,b),strict=True))
            checks.append(row)
        if m.archive is not None:
            for a in m.archive.values():a.flush()
            m.archive=None
            for name in ['mask','e',*'qkvow']:
                f=work/tag/name
                with f.open('rb') as file:
                    hashes.append(dict(mode=tag,name=name,bytes=f.stat().st_size,
                       sha256=hashlib.file_digest(file,'sha256').hexdigest()))
            print('fixture',tag,off,n,result['prediction_sha256'],flush=True)
    label=dict(mode=tag,bits=m.mass_bits,K=m.K,A=m.A,table_sha256=sha(table),
               first_zero=int((table>0).sum()),mask_sha256=sha(m.mask))
    return label,scores,checks,hashes

def main():
    run.work=work.parent/'grid-holdout'
    rng=np.random.default_rng(3027)
    draw=np.hstack([rng.integers(0,8,(30000,8))*3+i for i in range(3)])
    data={tag:[r for r in read('sink-quality/test.csv') if r['mode']==tag] for tag in ('full','sink128')}
    labels,tests,trace,hashes,summary,paired=[],[],[],[],[],[]
    def val(tag,key):
        return np.array([float(r[key]) for r in data[tag]])
    for name in specs:
        f=work/(name+'.json')
        if not f.exists():f.write_text(json.dumps(score(name)))
        c,s,t,h=json.loads(f.read_text())
        data[name]=s
        labels.append(c)
        tests.extend(s)
        trace.extend(t)
        hashes.extend(h)
        summary_row=dict(mode=name,kl=val(name,'kl').mean(),nll=val(name,'nll').mean())
        summary_row.update({k:int(val(name,k).sum()) for k in ('changed','correct','strong','strong_changed')})
        summary_row.update({k:max(r[k] for r in t) for k in ('gap','shift','q','k','v','num','envelope','accumulator','output','norm','dmax')})
        summary_row.update(overflow=sum(r['overflow'] for r in t),
            lift_bound=summary_row['envelope']*(1<<c['bits']),
            old_envelope_failures=sum((r['envelope']<<c['bits'])>1<<62 for r in t),anchor_ppm=1e6*sum(r['dsum'] for r in t)/
                (sum(r['length']*16 for r in t)*(1<<c['bits'])))
        summary.append(summary_row)
        for ref in ('full','sink128','r20','r20sep','r28'):
            if ref==name or ref not in data:continue
            for k in ('kl','nll','changed','correct'):
                delta=val(name,k)-val(ref,k)
                lo,hi=np.percentile(delta[draw].mean(1),[2.5,97.5])
                paired.append(dict(mode=name,reference=ref,key=k,delta=delta.mean(),lo=lo,hi=hi))
        for key,table in [('labels',labels),('test',tests),('layers',trace),('fixtures',hashes),
                          ('summary',summary),('paired',paired)]:
            if table:write(out/(key+'.csv'),table)
        print(summary_row,flush=True)
        gc.collect()
        mx.clear_cache()

if __name__=='__main__':main()
