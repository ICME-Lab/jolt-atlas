"""Fixed complete response comparison. Keep only token digests, metrics and table sizes."""
from model import *
import ctypes as ct
from report import report

panel=work.parent/'answer-proof/fixed.json'
assert sha(panel.read_bytes())=='0d37d9075591d17a3be70bd4583e5e63c0386bf853fec6d78bbca31116ec80cc'
tasks=json.loads(panel.read_text())
lib=ct.CDLL(str(work/'support.dylib'))
support=lib.support
pointer=np.ctypeslib.ndpointer(dtype=np.int64,flags='C')
support.argtypes=[pointer,ct.c_size_t,pointer]
support.restype=None
save_tags=('v16',)
m,fresh=load(list(settings),save_tags)
base,init,_=run.build('base')
m.track=True

def stats(i,t,save):
    if not m.records:return {}
    assert len(m.records)==28
    h,gates,meta,y=zip(*m.records)
    meta=np.array(mx.stack(meta))
    assert meta.shape==(28,11)
    a=meta.max(0)
    assert a[0]<=16385 and a[1]<=((32*(1<<m.h)+16)*512)**2 and a[2]<=2**24
    assert a[5]<=1<<(m.h+22) and a[7]<(1<<53) and a[9]<=32768 and a[10]<=1<<30
    if m.mode.startswith('s'):assert a[7]<1<<31
    raw=np.asarray(mx.stack(gates),dtype=np.int64,order='C')
    assert raw.shape==(28,t,3072)
    tab=np.empty(9,np.int64)
    support(raw,raw.size,tab)
    if i==0:
        part=np.ascontiguousarray(raw[:2,:4])
        host=np.unique(part)
        small=np.empty(9,np.int64)
        support(part,part.size,small)
        assert list(small[:2])==[abs(host).max(),len(host)]
        for b in range(17,24):
            radius=7<<(b-4)
            assert small[b-15]==np.sum((host< -radius)|(host>=radius))
    record=dict(h_peak=int(a[0]),x_peak=int(a[2]),up_peak=int(a[6]),product_peak=int(a[7]),
                clipped=int(meta[:,8].sum()),a_peak=int(a[9]),y_peak=int(a[10]),
                g_peak=int(tab[0]),unique=int(tab[1]),cells=raw.size)
    record.update({f'exc{b}':int(tab[b-15]) for b in range(17,24)})
    record['dense_bits']=next((b for b in range(17,24) if tab[b-15]<=(1<<(b-3))),0)
    del raw
    hh=np.array(mx.stack(h),dtype='<i2')
    yy=np.array(mx.stack(y),dtype='<i4')
    assert hh.shape==yy.shape==(28,t,1024)
    if i==0 or save:
        # Check selected full integer columns, including the last position.
        for l in ([0,13,26,27] if not i else [27]):
            c,g,u=(np.asarray(x) for x in m.bank[m.tag][l])
            row=hh[l,-1].astype(np.int64)
            gate=g@row
            up=u@row
            assert np.array_equal(gate,np.array(gates[l][-1]))
            q=(gate+(1<<(m.p-11)))>>(m.p-10)
            w=np.where(q<=-16384,0,np.where(q>=16384,np.minimum(32768,q),np.array(m.labels)[np.clip(q+16384,0,32768)]))
            if m.mode.startswith('s'):
                up=(up+(1<<(m.v-11)))>>(m.v-10)
                z0=(w*up+512)>>10
            else:z0=w*up
            down=np.array(m.weights[f'model.layers.{l}.mlp.down_proj.weight'])[::127]
            assert int(np.max(abs(down.astype(np.int64))@abs(z0)))<=2**62
            y0=(down@z0+(1<<(m.last_shift-1)))>>m.last_shift
            assert np.array_equal(y0,yy[l,-1,::127])
    for key,matrix in [('h',hh),('y',yy)]:
        record[key+'_sha256']=sha(matrix)
        if save:matrix.tofile(work/m.tag/f'{key}-{i}')
    m.records.clear()
    return record

def logp(y):return y-mx.logsumexp(y,axis=-1,keepdims=True)
def score(ref,y,seq):
    a=mx.argmax(ref,axis=1)
    b=mx.argmax(y,axis=1)
    top=mx.topk(ref,k=2,axis=1)
    strong=mx.abs(top[:,0]-top[:,1])>=1
    loss=-y[mx.arange(len(seq)),mx.array(seq)]
    kl=mx.sum(mx.exp(ref)*(ref-y),axis=1)
    good=mx.array(seq)==b
    same=a==b
    mx.eval(loss,kl,b,good,same,strong)
    loss,kl,b,good,same,strong=map(np.array,(loss,kl,b,good,same,strong))
    assert np.isfinite(loss+kl).all() and kl.min()>-0.0001
    return dict(nll=float(loss.mean(dtype=float)),kl=float(kl.mean(dtype=float)),kl_peak=float(kl.max()),
                strong=int(strong.sum()),changed=int((~same).sum()),strong_changed=int((strong&~same).sum()),
                correct=int(good.sum()),pred_sha256=sha(b.astype('<i4')))

rows=[]
for i,(item,p,s) in enumerate(tasks):
    dest=work/f'row-{i}.json'
    inputs=(p+s)[:-1]
    if not dest.exists():
        n=len(s)
        ref=logp(base(inputs,init(),n))
        mx.eval(ref)
        group=[]
        for label in cases:
            record=dict(index=i,item=item,mode=label,t=len(inputs),n=n)
            gap=''
            if label=='base':
                y=ref
                data={}
            else:
                m.select(label,True)
                y=logp(m(inputs,fresh(),n))
                mx.eval(y)
                assert len(m.traces)==28 and len(m.bounds)==56
                gap=int(mx.max(mx.stack(m.traces)[:,3]).item())
                m.traces.clear()
                m.bounds.clear()
                data=stats(i,len(inputs),label in save_tags)
            record.update(**score(ref,y,s),gap=gap,**data)
            group.append(record)
        tmp=dest.with_suffix('.part')
        tmp.write_text(json.dumps(group))
        tmp.replace(dest)
        print('request',i,item,len(inputs),[round(r['kl'],5) for r in group],flush=True)
    group=json.loads(dest.read_text())
    assert [r['mode'] for r in group]==cases and all(r['item']==item for r in group)
    rows.extend(group)
    if i%8==7:
        for row in rows:
            for k in rows[-1]:row.setdefault(k,'')
        report(rows,out,cases)
assert len(rows)==640
