"""I0453. Fit only on WikiText validation. Keep the full answer-proof workload."""
from pathlib import Path
import sys,math
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'swiglu-quality'))
from model import *
from report import save

class Predictor(Projected):
    def gated_output(self,y,mlp):
        i=int(mlp.split('.')[2])
        _,wg,wu=self.bank['v16'][i]
        gate,up=dot(y,wg),dot(y,wu)
        a=nearest(gate,6)
        s=mx.where(a<=-16384,0,mx.where(a>=16384,mx.minimum(a,32768),
                   self.labels[mx.clip(a,-16384,16384).astype(mx.int32)+16384]))
        self.last_shift=32
        value=s.astype(mx.int64)*up
        if self.collect:self.samples.append((up,gate,s))
        if self.plan is None:return value
        off,c,b,d=self.plan[i]
        return mx.where(off,c*up+16*b*gate+d,value)

def envelope(m,i):
    pre,wg,wu=m.bank['v16'][i]
    def cap(w):
        a=np.array(w).astype(np.int64)*np.array(pre).astype(np.int64)[None,:]
        assert a.shape==(3072,1024) and np.max(abs(a))<2**26
        return np.array([math.isqrt(2064**2*int(z)) for z in np.sum(a*a,axis=1)],np.int64)
    mu,mg=cap(wu),cap(wg)
    assert int(mu.max())*32768<2**53 and int(mg.max())*16*32768<2**61
    return mu,mg

def moments(m,fresh):
    tokens=run.tok.encode("".join(uc.pq.read_table(uc.val,columns=['text'])['text'].to_pylist()),
                          add_special_tokens=False,verbose=False)
    assert sha(np.array(tokens,'<i4'))=='da29bc2443fb92e37ced9b6cf880fd971b49539d8b2723c6a0194d75abd63444'
    at=[8000+16000*i for i in range(16)]
    m.collect=True
    stats=np.zeros((28,9,3072))
    for t in at:
        m.samples=[]
        ids=tokens[t:t+512]
        assert len(ids)==512
        mx.eval(m(ids,fresh(),1))
        assert len(m.samples)==28
        for i,(up,gate,s) in enumerate(m.samples):
            u=np.array(up).astype(float)/2**20
            g0=np.array(gate).astype(float)/2**16
            y=u*np.array(s).astype(float)/1024
            assert u.shape==y.shape==g0.shape==(512,3072)
            for k,v in enumerate((u,g0,y,u*u,g0*g0,y*y,u*g0,u*y,g0*y)):
                stats[i,k]+=v.sum(0)
        m.samples.clear()
        print('fit',t,flush=True)
    m.collect=False
    return stats/(len(at)*512)

def fit(m,stats):
    U,G,Y,UU,GG,YY,UG,UY,GY=stats.transpose(1,0,2)
    A,B,C=UU-U*U,GG-G*G,UG-U*G
    R,S=UY-U*Y,GY-G*Y
    det=A*B-C*C
    static=np.stack([envelope(m,i) for i in range(28)])
    mu,mg=static[:,0],static[:,1]
    limit=32768*mu
    norm=np.array([(np.array(m.weights[f'model.layers.{i}.mlp.down_proj.weight']).astype(float)**2).sum(0)
                   for i in range(28)])
    assert norm.shape==U.shape
    def ratio(x,y):return np.divide(x,y,out=np.zeros_like(y),where=y>0)
    def label(x):return np.clip(np.floor(x*1024+.5),-32768,32768).astype(np.int64)
    def params(c,b,offset):
        room=limit-abs(c)*mu-16*abs(b)*mg
        c,b=[np.where(room>=0,z,0) for z in (c,b)]
        d=0*mu
        if offset:
            base=np.floor((Y-(c*U+b*G)/1024)*(1<<30)+.5)
            d=np.where(room>=0,np.clip(base,-room,room),0).astype(np.int64)
        assert (abs(c)*mu+16*abs(b)*mg+abs(d)<=limit).all()
        return np.stack([c,b,d])
    def residual(p):
        c,b,d=p[0]/1024,p[1]/1024,p[2]/2**30
        r=YY+c*c*UU+b*b*GG+d*d+2*(c*b*UG+c*d*U+b*d*G-c*UY-b*GY-d*Y)
        assert np.isfinite(r).all() and r.min()>-1e-8
        return np.maximum(r,0)*norm
    P={'zero':params(0*mu,0*mu,False),'mean':params(0*mu,0*mu,True),
       'label':params(label(ratio(UY,UU)),0*mu,False),
       'two':params(label(ratio(B*R-C*S,det)),label(ratio(A*S-C*R,det)),True)}
    scores={k:residual(p) for k,p in P.items()}
    pick=np.argmin(np.stack(list(scores.values())),axis=0)
    P['fit']=np.take_along_axis(np.stack(list(P.values())),pick[None,None],axis=0)[0]
    scores['fit']=residual(P['fit'])
    assert (scores['fit']<=scores['zero']+1e-6).all()
    P['prune']=P['zero']
    scores['prune']=scores['zero']
    rank=lambda s:np.argsort(np.argsort(s,axis=1,kind='stable'),axis=1)
    order,order0=rank(scores['fit']),rank(scores['zero'])
    plans={}
    rows=[]
    for k in (64,256,512,1024):
        for method in (['fit','zero','mean','label','prune'] if k in (256,1024) else ['fit']):
            mode=f'{method}{k}'
            mask=(order0 if method=='prune' else order)<k
            coef=np.where(mask[None],P[method],0)
            assert (mask.sum(1)==k).all()
            plans[mode]=[(mx.array(mask[i]),*[mx.array(a) for a in coef[:,i]]) for i in range(28)]
            np.savez(work/f'{mode}.npz',off=mask,cbd=coef)
            for i,z0 in enumerate(mask):
                c,b,d=coef[:,i]
                rows.append(dict(mode=mode,layer=i,k=k,
                    mask_sha256=sha(z0.astype('u1')),code_sha256=sha(coef[:,i].astype('<i8')),
                    train_score=scores[method][i,z0].sum(),train_zero=scores['zero'][i,z0].sum(),
                    train_total=scores['zero'][i].sum(),agree_prune=int((z0&(order0[i]<k)).sum()),
                    peak_c=abs(c).max(),peak_b=abs(b).max(),peak_d=abs(d).max(),
                    nonzero_c=np.count_nonzero(c),nonzero_b=np.count_nonzero(b),nonzero_d=np.count_nonzero(d),
                    peak_limit=limit[i].max(),min_slack=(limit[i]-abs(c)*mu[i]-16*abs(b)*mg[i]-abs(d))[z0].min()))
    save(out/'fit.csv',rows)
    return plans

def logp(y):return y-mx.logsumexp(y,axis=-1,keepdims=True)

def score(y,ref,old,seq):
    idx=mx.argmax(y,axis=1)
    token=mx.array(seq)
    loss=-y[mx.arange(len(seq)),token]
    vals=[loss,idx,idx==token]
    for r in (ref,old):
        a=mx.argmax(r,axis=1)
        top=mx.topk(r,k=2,axis=1)
        strong=mx.abs(top[:,0]-top[:,1])>=1
        vals.extend([mx.sum(mx.exp(r)*(r-y),axis=1),a!=idx,strong])
    mx.eval(*vals)
    loss,b,good,*extra=map(np.array,vals)
    result=dict(nll=float(loss.mean(dtype=float)),correct=int(good.sum()),pred_sha256=sha(b.astype('<i4')))
    for label,(kl,changed,strong) in zip(['','v_'],[extra[:3],extra[3:]],strict=True):
        assert np.isfinite(kl+loss).all() and kl.min()>-1e-4
        result.update({label+k:v for k,v in dict(kl=float(kl.mean(dtype=float)),peak=float(kl.max()),
                       changed=int(changed.sum()),strong=int(strong.sum()),flips=int((strong&changed).sum())).items()})
    return result

def aggregate(rows,modes):
    group={k:[r for r in rows if r['mode']==k] for k in modes}
    n=np.array([r['n'] for r in group['base']])
    assert len(n)==64 and n.sum()==17375
    boot=np.random.default_rng(3200).integers(0,len(n),(30000,len(n)))
    totals=[]
    measures={}
    for label,items in group.items():
        assert [r['item'] for r in items]==[r['item'] for r in group['base']]
        row=dict(mode=label,requests=len(n),targets=n.sum())
        def field(k):return np.array([r[k] for r in items])
        for key in ('nll','kl','v_kl'):
            measures[label,key]=field(key)*n
            row[key]=measures[label,key].sum()/n.sum()
        for key in ('correct','changed','strong','flips','v_changed','v_strong','v_flips'):
            measures[label,key]=field(key)*100
            row[key]=field(key).sum()
        row['peak']=field('peak').max()
        row['v_peak']=field('v_peak').max()
        row['gap']=field('gap').max() if label!='base' else ''
        row['overflow']=int((field('gap')>=131072).sum()) if label!='base' else ''
        totals.append(row)
    save(out/'summary.csv',totals)
    diffs=[]
    for label in modes:
        if label=='base':continue
        controls=['base'] if label=='v16' else ['base','v16']
        if label in ('fit256','fit1024'):
            controls.extend(k+label[3:] for k in ('zero','mean','label','prune'))
        for control in controls:
            for key in ('kl','v_kl','nll','correct','changed','flips'):
                vec=measures[label,key]-measures[control,key]
                l,h=np.quantile(vec[boot].sum(1)/n[boot].sum(1),[.025,.975])
                diffs.append(dict(mode=label,control=control,metric=key,delta=vec.sum()/n.sum(),lo=l,hi=h))
    save(out/'contrasts.csv',diffs)

if __name__=='__main__':
    m,fresh=load(['v16'])
    m.__class__=Predictor
    m.select('v16')
    m.plan=None
    stats=moments(m,fresh)
    np.save(work/'moments.npy',stats)
    plans=fit(m,stats)
    print('plans',list(plans),flush=True)
    base,init,_=run.build('base')
    m.track=True
    panel=work.parent/'answer-proof/fixed.json'
    assert sha(panel.read_bytes())=='0d37d9075591d17a3be70bd4583e5e63c0386bf853fec6d78bbca31116ec80cc'
    tasks=json.loads(panel.read_bytes())
    prior={(int(r['index']),r['mode']):r for r in uc.read('swiglu-quality/items.csv')}
    modes=['base','v16',*plans]
    rows=[]
    for i,(item,p,s) in enumerate(tasks):
        ids=(p+s)[:-1]
        def evaluate(plan):
            m.plan=plan
            y=logp(m(ids,fresh(),len(s)))
            mx.eval(y)
            assert len(m.traces)==28 and len(m.bounds)==56
            gap=int(mx.max(mx.stack(m.traces)[:,3]).item())
            m.traces.clear()
            m.bounds.clear()
            m.input_peaks.clear()
            return y,gap
        ref=logp(base(ids,init(),len(s)))
        mx.eval(ref)
        old,gap0=evaluate(None)
        for label in modes:
            if label=='base':y,gap=ref,''
            elif label=='v16':y,gap=old,gap0
            else:y,gap=evaluate(plans[label])
            rec=dict(index=i,item=item,mode=label,t=len(ids),n=len(s),gap=gap,**score(y,ref,old,s))
            if label in ('base','v16'):
                control=prior[i,label]
                assert int(control['item'])==item and rec['pred_sha256']==control['pred_sha256']
                assert abs(rec['kl']-float(control['kl']))<1e-6 and str(gap)==control['gap']
            rows.append(rec)
            del y
        del ref,old
        if (i+1)%4==0:
            save(out/'items.csv',rows)
            print('tasks',i+1,flush=True)
    aggregate(rows,modes)
