"""E02969. Transfer frozen score units and a single reciprocal repair."""
from pathlib import Path
import csv, gc, hashlib, json, math, sys
import mlx.core as mx
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'grid-scale'))
import units as u
from units import z,run,work,out,write,data

windows=[(92000+8000*i,512<<(i%3)) for i in range(24)]
all_scores=list(csv.DictReader((data/'grid-holdout/test.csv').open()))
modes="b77 g16 g19 g20 g24 g26 g28 g32 g40 g32p10 joint10fit repair".split()
cuts=(65536,131072,262144,393216)

def probe(self,q,k,v,mask):
    scores=z.qwen.dot(q,k,wide=True)
    high=mx.max(mx.where(mask,scores,-(1<<62)),axis=-1,keepdims=True)
    gap=mx.where(mask,high-scores,0)
    shift=self.exp_shift+self.spec.stride-self.spec.uq-self.spec.uk
    idx=mx.minimum(gap>>shift,self.exp.size-1).astype(mx.int32)
    e=mx.where(mask,self.exp[idx],0)
    mass=mx.sum(e.astype(mx.int64),axis=-1,keepdims=True)
    num=z.qwen.dot(e,v.transpose(0,2,1),wide=True)
    assert self.spec.adjust
    d=z.att.adjust(mass)
    anchor=mx.repeat(v[:,-q.shape[1]:,:],self.heads//self.groups,axis=0)
    y=z.qwen.divide(num+d*anchor,mass+d)
    t=[mx.max(gap),mx.max(mx.abs(high)),mx.max(mx.abs(q)),mx.max(mx.abs(k))]
    t.extend(mx.sum(gap>=cut) for cut in cuts)
    tr=mx.stack([r.astype(mx.int64) for r in t])
    mx.eval(tr,y)
    self.stats.append(tr)
    return y

def build(tag):
    if tag in ('joint10fit','repair'):
        m,fresh=z.att.profile(z.att.chosen,False)
        raw=(work.parent/'phase-gram/joint10fit.bin').read_bytes()
        assert hashlib.sha256(raw).hexdigest()=='c66013407fef3f2e363a9d44f2aa8d94127d201b6708e7b1329bf96cf1e663fd'
        w=np.frombuffer(raw,'<i2').reshape(64,28,4).copy()
        assert tuple(w[50,0])==(0,3,4667,60)
        if tag=='repair':
            w[50,0]=(0,36,389,5)
        w=w.reshape(64,112).T.reshape(28,2,128)
        for l in range(28):
            for j in range(2):
                m.weights[f"model.layers.{l}.self_attn.{'qk'[j]}_norm.weight"]=mx.array(w[l,j].astype(np.int32))
        label=dict(gamma=1,phase=0,gain_digest=hashlib.sha256(w.tobytes()).hexdigest(),
                   table_digest='',first_zero=(m.exp.size-1)<<16,period=0,
                   qmax=int(abs(w[:,0]).max()),kmax=int(abs(w[:,1]).max()))
    else:
        scale=(16,8) if tag=='b77' else ((26,8) if tag=='g26' else u.settings[tag])
        m,fresh,label=u.make(*scale)
        if tag=='b77':
            step=65536/(2**20*math.sqrt(128))
            original=np.floor(65536*np.exp(-np.arange(4096)*step)+.5).astype('<i4')
            m.exp_shift=16
            m.exp=mx.array(np.append(np.trim_zeros(original,trim='b'),np.int32(0)))
            codes=original[np.arange(65536).clip(max=16383)//4]
            T=int(np.count_nonzero(codes))
            label.update(first_zero=T,period=65536-T,table_digest=hashlib.sha256(codes).hexdigest())
    m.track=False
    m.stats=[]
    m.__class__=type('Measured',(m.__class__,),{'attention_output':probe})
    return m,fresh,dict(mode=tag,**label)

def arm(tag):
    m,fresh,c=build(tag)
    scores,trace=[],[]
    for off,n in windows:
        scores.append(run.score(m,fresh,tag,off,n))
        x=np.stack([np.array(t) for t in m.stats]).reshape(n//128,28,8)
        m.stats.clear()
        peak=x[:,:,:4].max(0)
        counts=x[:,:,4:].sum(0)
        for l in range(28):
            trace.append(dict(mode=tag,offset=off,length=n,layer=l,
                        gap=int(peak[l,0]),row_max=int(peak[l,1]),q=int(peak[l,2]),k=int(peak[l,3]),
                        **{'ge'+str(k):int(v) for k,v in zip(cuts,counts[l],strict=True)}))
    return c,scores,trace

def aggregate():
    records,match=[],[]
    rng=np.random.default_rng(2969)
    pick=np.hstack([3*rng.integers(0,8,(30000,8))+i for i in range(3)])
    def val(tag,k):
        return np.array([float(r[k]) for r in panels[tag]])
    for tag,s in panels.items():
        assert [(int(a['offset']),int(a['length'])) for a in s]==windows
        t=[r for r in layers if r['mode']==tag]
        r=dict(mode=tag,kl=val(tag,'kl').mean(),nll=val(tag,'nll').mean())
        r.update({k:int(val(tag,k).sum()) for k in ('strong','changed','strong_changed','correct')})
        r.update({k:max((a[k] for a in t),default='') for k in ['gap','row_max','q','k']})
        r.update({'ge'+str(k):sum(a['ge'+str(k)] for a in t) if t else '' for k in cuts})
        records.append(r)
        for ref in ('base','s77','b77','g16','g24','g26','g32','g40','shaped10','grid','joint10fit'):
            if tag==ref or ref not in panels or tag not in modes:
                continue
            for key in ('kl','nll','changed','correct'):
                diff=val(tag,key)-val(ref,key)
                lo,hi=np.percentile(diff[pick].mean(axis=1),[2.5,97.5])
                match.append(dict(mode=tag,reference=ref,key=key,delta=diff.mean(),lo=lo,hi=hi,
                             smaller=int((diff<0).sum()),larger=int((diff>0).sum())))
    write(out/'summary.csv',records)
    write(out/'paired.csv',match)
    write(out/'test.csv',[x for tag in modes if tag in panels for x in panels[tag]])
    write(out/'trace.csv',layers)
    write(out/'labels.csv',labels)
    print(records[-1],flush=True)

if __name__=='__main__':
    panels={t:[r for r in all_scores if r['mode']==t] for t in ('base','shaped10','s77','grid')}
    labels,layers=[],[]
    for tag in modes:
        f=work/('units-'+tag+'.json')
        if not f.exists():
            f.write_text(json.dumps(arm(tag)))
        c,s,t=json.loads(f.read_text())
        panels[tag]=s
        labels.append(c)
        layers.extend(t)
        aggregate()
        gc.collect()
        mx.clear_cache()
