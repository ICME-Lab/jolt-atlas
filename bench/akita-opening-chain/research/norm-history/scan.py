"""I0501. Fixed complete histories for three attention families and eight trunk rules."""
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
fields='energy envelope low_ss x y hx hy dh numerator plain_ss err_micro corrected_rows over_budget offsets xhigh yhigh xbreach ybreach dbreach extreme edge err_gt64'.split()
modes=('old','large','dense','dense_plain','dense_switch','naf','naf_plain','naf_switch')
families=('q10','g26','r20')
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
    def nearest(p):
        y=(math.isqrt((2*p)**2//d)+1)//2
        return -y if p<0 else y
    row=list(map(int,x))
    S=sum(v*v for v in row)
    d=4*S+4295
    h=math.isqrt(d)
    ans=[]
    for a,b in zip(row,map(int,g),strict=True):
        if mode==0:
            den=1024<<shift
            num=a*b*(((65536<<shift)+h//2)//h)
        elif mode==1:
            den=4294639621
            num=a*b*((64*den+h//2)//h)
        else:
            den=65437
            if mode<=4:
                high=S>39405177363940
                slope=(nearest(64*den*2**28)*b+2**27)//2**28
            else:
                high=S>1578516837212
                v,slope,t=b,0,1
                while v:
                    bit=2-v%4 if v%2 else 0
                    slope+=bit*nearest(t*64*den)
                    v=(v-bit)//2
                    t*=2
            adjust=(mode-2)%3==0 or ((mode-2)%3==2 and high)
            bias=65536*((a+32768)//65536) if adjust else 0
            num=(a-bias)*slope+nearest(64*den*b*bias)
        ans.append((num+den//2)//den)
    return ans

def build(family):
    if family=='q10':
        m,fresh,_=run.build('q10')
    elif family=='g26':
        m,fresh,c=u.make(26,8)
        m.track=False
        assert c['gain_digest']==next(r for r in read('grid-transfer/labels.csv') if r['mode']=='g26')['gain_digest']
    else:
        m,fresh,table=cm.make('r20')
        assert sha(table)=='06cf5d742eeced84c544adc7de9af9fc9edefeefb221c74fa3855df5ff94ec94'
        m.inspect=False
        m.skips=0
    shift=m.norm_shift
    assert shift==(14 if family=='q10' else 16)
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
    attention=m.attention_output
    def apply(q,k,v,mask):
        raw=z.qwen.dot(q,k,wide=True)
        top=mx.max(mx.where(mask,raw,-(1<<62)),axis=-1,keepdims=True)
        peak=mx.max(mx.where(mask,top-raw,0))
        m.peaks.append(peak)
        mx.async_eval(peak)
        return attention(q,k,v,mask)
    if family!='r20':m.attention_output=apply
    return m,fresh

def measure(family):
    base,init,_=run.build('base')
    m,fresh=build(family)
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
                peaks=m.counters if family=='r20' else m.peaks
                assert len(peaks)==28
                gap=int(mx.max(mx.stack(peaks)).item())
                peaks.clear()
                r=dict(family=family,rule=name,index=i,item=item,inputs=t,targets=n,gap=gap)
                r.update(score(ref,y,s,ref0[item,'base']))
                if family=='g26' and rule==0:
                    before=ref0[item,'g26']
                    assert r['pred_sha256']==before['pred_sha256'] and gap==int(before['gap'])
                r.update(zip(fields,map(int,m.info),strict=True))
                if rule in (2,4,5,7):
                    assert not r['err_gt64'] and r['numerator']<420000000000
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

def summary(rows):
    sums=[]
    for family in dict.fromkeys(r['family'] for r in rows):
        for name in modes:
            rr=[r for r in rows if r['family']==family and r['rule']==name]
            assert len(rr)==64
            count=lambda k:sum(r[k] for r in rr)
            avg=lambda k:sum(r['targets']*r[k] for r in rr)/count('targets')
            result=dict(family=family,rule=name,requests=len(rr),inputs=count('inputs'),
                        targets=count('targets'),rows=count('inputs')*57)
            for k in 'nll bf_nll kl'.split():result[k]=avg(k)
            for k in 'strong changed strong_changed correct bf_correct'.split()+fields[11:]:result[k]=count(k)
            for k in ['gap','kl_peak']+fields[:11]:result[k]=max(r[k] for r in rr)
            result.update(nll_shift=result['nll']-result['bf_nll'],
                certified_fraction=1-result['corrected_rows']/result['rows'] if name.endswith('_switch') else '',
                address_fail=sum(r['gap']>=131072 for r in rr) if family!='q10' else '')
            sums.append(result)
    write(out/'summary.csv',sums)
    write(out/'items.csv',rows)
    for a in sums[-8:]:
        print(a['family'],a['rule'],a['changed'],a['kl'],a['err_gt64'],a['corrected_rows'],flush=True)

if __name__=='__main__':
    rows=[]
    for family in families:
        rows.extend(measure(family))
        summary(rows)
        gc.collect()
        mx.clear_cache()
