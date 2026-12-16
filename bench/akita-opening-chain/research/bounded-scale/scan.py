"""I0513. The same r20 histories with certified row-dependent divisors."""
from pathlib import Path
import ctypes as ct, gc, json, math, sys
import mlx.core as mx
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'common-quality'))
import normalize as cm
from normalize import work,out,sha,run,read,write,u,z
root=work.parent/'answer-proof/fixed.json'
assert sha(root.read_bytes())=='0d37d9075591d17a3be70bd4583e5e63c0386bf853fec6d78bbca31116ec80cc'
panel=json.loads(root.read_text())
assert len(panel)==64 and sum(len(s) for j,p,s in panel)==17375
assert sum(len(p+s)-1 for j,p,s in panel)==22956
ref0={(int(r['item']),r['mode']):r for r in read('swiglu-quality/items.csv')}
call=ct.CDLL(str((work/'norm.dylib').resolve())).forward
pointer=np.ctypeslib.ndpointer(dtype=np.int32,flags='C')
longs=np.ctypeslib.ndpointer(dtype=np.int64,flags='C')
call.argtypes=[ct.c_int]*3+[pointer]*4+[longs]
call.restype=None
old={int(r['item']):r for r in read('norm-history/items.csv') if r['family']=='r20' and r['rule']=='old'}
assert len(old)==64
fields='energy x y hx hy dh numerator max_q initial_micro error_micro high_q low_q rank_rows dense_rows naf_rows index_bits forced xhigh yhigh xbreach ybreach dbreach'.split()
modes=('old','upper','lower','dense','naf','mixed','rank_switch')
stamp=sha(Path(__file__).read_bytes()+Path(__file__).with_name('norm.cpp').read_bytes())
def lp(y):return y-mx.logsumexp(y,axis=-1,keepdims=True)
def score(ref,y,s,control):
    a,b=mx.argmax(ref,axis=1),mx.argmax(y,axis=1)
    v=mx.topk(ref,k=2,axis=1)
    strong=mx.abs(v[:,0]-v[:,1])>=1
    loss=-y[mx.arange(len(s)),mx.array(s)]
    kl=mx.sum(mx.exp(ref)*(ref-y),axis=1)
    base_loss=-ref[mx.arange(len(s)),mx.array(s)]
    good=mx.array(s)==b
    same=(a==b)
    mx.eval(loss,kl,a,b,strong,same,good,base_loss)
    loss,kl,a,b,strong,same,good,base_loss=map(np.array,(loss,kl,a,b,strong,same,good,base_loss))
    assert np.isfinite(loss+kl).all() and kl.min()>-0.0001
    base_pred=sha(a.astype('<i4'))
    assert base_pred==control['pred_sha256']
    return dict(nll=float(loss.mean(dtype=float)),bf_nll=float(base_loss.mean(dtype=float)),
        kl=float(kl.mean(dtype=float)),kl_peak=float(kl.max()),strong=int(strong.sum()),
        changed=int((~same).sum()),strong_changed=int((strong&~same).sum()),correct=int(good.sum()),
        bf_correct=int((a==s).sum()),pred_sha256=sha(b.astype('<i4')))

def reference(mode,x,g,shift):
    B=65536
    S=sum(int(t)**2 for t in x)
    d=4*S+4295
    h=math.isqrt(d)
    def nearest(value,den):
        return (math.isqrt(4*value//den)+1)//2
    def need(a,b):return max(B,1+math.isqrt(max(0,S*a*a-1)//(48*b)**2))
    qs=need(5,2)
    if mode==5:mode=4 if qs==B else 3
    if mode==6:mode=4 if qs==B else 1
    if mode==0:
        den=1024<<shift
        a=((B<<shift)+h//2)//h
    elif mode in (1,2):
        p=64*B
        a=math.isqrt(p*p//d)
        den=nearest(a*a*d,4096)
        if mode==1 or not a or 32*max(abs(int(v)) for v in g)>96*den:
            a=math.isqrt((p*p-1)//d)+1
            den=nearest(a*a*d,4096)
    elif mode==3:
        den=need(20495,40960)
        a=nearest((64*den*(1<<28))**2,d)
    else:den=qs
    result=[]
    for xx,y in zip(map(int,x),map(int,g),strict=True):
        if mode<=2:c=a*y
        elif mode==3:c=(a*y+2**27)//2**28
        else:
            z,c,t=y,0,1
            while z:
                b=2-z%4 if z%2 else 0
                c+=b*nearest((t*64*den)**2,d)
                z=(z-b)//2
                t*=2
        result.append((xx*c+den//2)//den)
    return result

def build():
    m,fresh,table=cm.make('r20')
    assert sha(table)=='06cf5d742eeced84c544adc7de9af9fc9edefeefb221c74fa3855df5ff94ec94'
    m.inspect=False
    m.skips=0
    shift=m.norm_shift
    assert shift==16
    original=m.norm
    gains={}
    def norm(x,name):
        if name.endswith(('.q_norm','.k_norm')):return original(x,name)
        if name not in gains:gains[name]=np.ascontiguousarray(m.weights[name+'.weight'],dtype=np.int32)
        gain=gains[name]
        assert gain.shape==(1024,) and x.shape==m.prev.shape and x.dtype==mx.int32
        a=np.ascontiguousarray(x,dtype=np.int32)
        b=np.empty_like(a)
        call(m.rule,shift,len(a),gain,a,b,m.prev,m.info)
        if m.verify:
            i=int(np.argmax((a.astype(np.int64)**2).sum(1)))
            assert np.array_equal(b[i],reference(m.rule,a[i],gain,shift))
            if m.rule==0:assert np.array_equal(b,np.array(original(x,name)))
        m.norms+=1
        return mx.array(b)
    m.norm=norm
    return m,fresh

def measure():
    family='r20'
    base,init,_=run.build('base')
    m,fresh=build()
    rows=[]
    for i,(item,p,s) in enumerate(panel):
        seq=(p+s)[:-1]
        t,n=len(seq),len(s)
        path=work/f'{family}-{i}.json'
        group=[]
        if path.exists():
            d=json.loads(path.read_text())
            if d['source']==stamp:group=d['rows']
        if len(group)!=len(modes):
            ref=lp(base(seq,init(),n))
            mx.eval(ref)
            for rule,name in enumerate(modes):
                if rule<len(group):continue
                m.prev=np.zeros((t,1024),np.int32)
                m.info=np.zeros(len(fields),np.int64)
                m.rule,m.norms,m.verify,m.peaks=rule,0,i==0,[]
                # Include all 57 rows of normalizers even when the vocabulary reads fewer.
                y=lp(m(seq,fresh(),t)[-n:])
                mx.eval(y)
                assert m.norms==57
                peaks=m.counters
                assert len(peaks)==28
                gap=int(mx.max(mx.stack(peaks)).item())
                peaks.clear()
                r=dict(family=family,rule=name,index=i,item=item,inputs=t,targets=n,gap=gap)
                r.update(score(ref,y,s,ref0[item,'base']))
                r.update(zip(fields,map(int,m.info),strict=True))
                if not rule:
                    before=old[item]
                    assert r['pred_sha256']==before['pred_sha256'] and gap==int(before['gap'])
                    assert all(r[k]==int(before[k]) for k in 'energy x y hx hy dh xhigh yhigh'.split())
                else:
                    assert r['initial_micro']<=48000001 and r['error_micro']<=64000001
                    assert r['rank_rows']+r['dense_rows']+r['naf_rows']==t*57
                group.append(r)
                tmp=path.with_suffix('.part')
                tmp.write_text(json.dumps(dict(source=stamp,rows=group)))
                tmp.replace(path)
                del y
            del ref
        assert [r['rule'] for r in group]==list(modes) and all(r['item']==item for r in group)
        rows.extend(group)
        print(family,i+1,max(r['hx'] for r in group),max(r['gap'] for r in group),flush=True)
        if (i+1)%4==0:
            mx.clear_cache()
            gc.collect()
    return rows

if __name__=='__main__':
    rows=measure()
    sums=[]
    for mode in modes:
        rr=[r for r in rows if r['rule']==mode]
        assert len(rr)==64
        total=lambda k:sum(r[k] for r in rr)
        avg=lambda k:sum(r[k]*r['targets'] for r in rr)/total('targets')
        a=dict(rule=mode,requests=len(rr),inputs=total('inputs'),targets=total('targets'),rows=57*total('inputs'))
        for k in 'nll bf_nll kl'.split():a[k]=avg(k)
        for k in 'strong changed strong_changed correct bf_correct'.split()+fields[10:]:a[k]=total(k)
        for k in ['gap','kl_peak']+fields[:10]:a[k]=max(r[k] for r in rr)
        a.update(nll_shift=a['nll']-a['bf_nll'],index_bytes=a['index_bits']//8,
                 address_fail=sum(r['gap']>=131072 for r in rr))
        sums.append(a)
        print(a['rule'],a['changed'],a['kl'],a['index_bytes'],flush=True)
    write(out/'items.csv',rows)
    write(out/'summary.csv',sums)
