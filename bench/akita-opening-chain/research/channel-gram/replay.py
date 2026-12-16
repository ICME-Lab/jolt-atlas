"""I0459. No fitting, substitution or feedback into the saved v16 rows."""
from pathlib import Path
from hashlib import sha256
import csv,sys
import numpy as np

src,plans,out=map(Path,sys.argv[1:])
def read(p):return list(csv.DictReader((out.parent/p).open()))
def save(p,rows):
    with (out/p).open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
def sha(x):return sha256(x).hexdigest()
def map_file(k,shape,t):return np.memmap(src/k,t,'r',shape=shape)
fixed=read('answer-proof/fixed.csv')
prior=[v for v in read('swiglu-quality/items.csv') if v['mode']=='v16']
assert len(prior)==len(fixed)==64
n,j=1024,3072
rows=[]
gaps=[]
dtypes=[]
starts=[]
for i,(f0,m0) in enumerate(zip(fixed,prior,strict=True)):
    t,p,q=[int(f0[k]) for k in ('inputs','prompt','response')]
    assert t==int(m0['t'])==p+q-1 and p>=2 and q==int(m0['n']) and f0['item']==m0['item']
    for k,v,ty in [('h',rows,'<i2'),('y',gaps,'<i4')]:
        a=map_file(f'{k}-{i}',(28,t,n),ty)
        assert sha(a)==m0[k+'_sha256']
        v.append(a)
    starts.extend([i]*t)
    dtypes.extend([0]+[1]*(p-2)+[2]*q)
types=np.array(dtypes)
assert len(types)==22956 and (types==2).sum()==17375
parts=['first','prefix','targets','all']
files=[map_file(k,(28,n),'<i4') for k in ('pre','pg','pu')]
files.extend(map_file(k,(28,j,n),'<i2') for k in ('g','u'))
files.append(map_file('d',(28,n,j),'<i2'))
tab=np.fromfile(src/'lookup','<i4')
ref=read('ffn-gram/weights.csv')
fit={(int(z['layer']),z['mode']):z for z in read('affine-channels/fit.csv')}
modes=['fit64','fit256','zero256','mean256','label256','prune256','identity']
bank={}
for k in modes[:-1]:
    with np.load(plans/(k+'.npz'),allow_pickle=False) as z:bank[k]=z['off'],z['cbd']

def row_squares(x):return np.einsum('ij,ij->i',x,x)
def grouped(e,kind):
    return e if kind=='all' else e[types==parts.index(kind)]
def dot(x,w):
    assert int(abs(x).max())*int(abs(w).max())*n<2**53
    return (x.astype(float)@w.astype(float).T).astype(np.int64)
def down(y,d):
    # Match each saved output, using two exact integer-valued binary64 products.
    high=y>>23
    m=int(abs(d).sum(1).max())
    assert max(int(abs(high).max()),2**23)*m<2**53
    delta=(high.astype(float)@d.T).astype(np.int64)
    low=((y&(2**23-1)).astype(float)@d.T).astype(np.int64)
    return (delta+((low+2**31)>>23))>>9

# Aggregated moments of each per-position vector, never of flattened scalars.
class Audit:
    def __init__(self,ix,d):
        self.ix=ix
        self.d=np.ascontiguousarray(d[:,ix].T)
        self.norm=row_squares(self.d)
        self.sum=np.zeros((3,n))
        self.metrics=[]
    def add(self,e,tag,first):
        e=e.astype(float)/2**30
        diag=(e*e)@self.norm
        z=e@self.d
        joint=row_squares(z)
        if first:
            total=((e.T@e)*(self.d@self.d.T)).sum()
            assert np.isclose(total,joint.sum(),rtol=1e-8,atol=1e-10)
        for k in range(3):self.sum[k]+=z[tag==k].sum(0)
        self.metrics.append(np.column_stack([diag,joint,(abs(z)).max(1)]))
    def result(self,i,name,aspects,base):
        stats=np.vstack(self.metrics)
        rec=[]
        for kind in parts:
            a=grouped(stats,kind)
            power=grouped(base,kind)
            num=len(a)
            mean=self.sum.sum(0) if kind=='all' else self.sum[parts.index(kind)]
            diag,joint=a[:,:2].sum(0)
            h=joint/num
            dc=float(mean@mean)/num**2
            assert dc<=h*(1+1e-8)+1e-9
            rec.append(dict(layer=i,mode=name,part=kind,positions=num,units=len(self.ix),
                   **aspects,diag=diag/num,joint=h,mean=dc,variation=max(0,h-dc),
                   joint_per_diag=joint/diag if diag else '',base=power.mean(),
                   relative=(joint/power.sum())**.5 if power.sum() else '',
                   peak_pos=float(a[:,1].max()),rms_pos_p99=float(np.sqrt(np.quantile(a[:,1],.99)/n)),
                   peak_component=float(a[:,2].max())))
        return rec

def layer(i):
    digest=sha256()
    for w in files:digest.update(w[i])
    assert digest.hexdigest()==ref[i]['hash']
    pre,pg,pu,g,u,d=[v[i].astype(np.int64) for v in files]
    g,u=g<<pg,u<<pu
    d=d.astype(float)
    x=np.vstack([v[i] for v in rows]).astype(np.int64)
    old=np.vstack([v[i] for v in gaps]).astype(np.int64)
    test={}
    for name,(mask,code) in bank.items():
        a=fit[i,name]
        assert sha(mask[i].astype('u1'))==a['mask_sha256'] and sha(code[:,i].astype('<i8'))==a['code_sha256']
        ix=np.flatnonzero(mask[i])
        test[name]=Audit(ix,d)
    test['identity']=Audit(np.arange(j),d)
    cuts=[]
    for l in range(0,len(types),768):
        sl=slice(l,l+768)
        tag=types[sl]
        A=dot(x[sl],g)
        B=dot(x[sl],u)
        t=(A+32)>>6
        w=np.where(t<-16384,0,np.where(t>16384,t,tab[np.clip(t,-16384,16384)+16384]))
        y=B*np.minimum(w,32768)
        assert np.array_equal(down(y,d),old[sl])
        cuts.append((w>32768).sum(1))
        for name,a in test.items():
            if name=='identity':
                hot=np.flatnonzero(w.max(0)>32768)
                if len(hot)==0:
                    a.metrics.append(np.zeros((len(tag),3)))
                    continue
                sub=Audit(hot,d)
                sub.add(B[:,hot]*np.maximum(w[:,hot]-32768,0),tag,True)
                a.sum+=sub.sum
                a.metrics.extend(sub.metrics)
            else:
                ix=a.ix
                c,b,o=bank[name][1][:,i][:,ix]
                e=c*B[:,ix]+16*b*A[:,ix]+o-y[:,ix]
                a.add(e,tag,l==0)
    outrows=[]
    base=row_squares(old.astype(float)*4)
    for name,a in test.items():
        f=fit.get((i,name),{})
        src0={k:f.get(k,'') for k in ['train_score','train_zero','train_total']}
        outrows+=a.result(i,name,src0,base)
    return outrows,np.concatenate(cuts)

allrows=[]
allcaps=[]
for i in range(28):
    result,counts=layer(i)
    allrows+=result
    allcaps.append(counts)
    print(i,int(counts.sum()),*(round(r['relative'],6) for r in result if r['part']=='targets'),flush=True)
caps=np.array(allcaps)
for j0,r in enumerate(prior):
    assert caps[:,np.array(starts)==j0].sum()==int(r['clipped'])
assert caps.sum()==5054
save('layers.csv',allrows)
ca=[]
for i,v in enumerate([*caps,caps.sum(0)]):
    for part in parts:
        s=grouped(v,part)
        ca.append(dict(layer=i if i<28 else 'all',part=part,n=len(s),
                       affected=int((s>0).sum()),clipped=s.sum(),peak=s.max()))
save('caps.csv',ca)
t=[]
for name in modes:
    for part in parts:
        sub=[r for r in allrows if r['part']==part and r['mode']==name]
        assert len(sub)==28
        def agg(k):return sum(r[k] for r in sub)
        def worst(k):return max(sub,key=lambda r:r[k])['layer']
        v=dict(mode=name,part=part,n=sub[0]['positions'],
               **{k:agg(k) for k in ('diag','joint','mean','variation','base')},
               joint_per_diag=agg('joint')/agg('diag') if agg('diag') else '',
               test_per_train=agg('diag')/sum(float(r['train_score']) for r in sub) if name!='identity' else '',
               pooled_relative=np.sqrt(agg('joint')/agg('base')),
               layer_median=np.median([r['relative'] for r in sub]),
               worst_layer=worst('relative'),worst_relative=max(r['relative'] for r in sub),
               highest_energy_layer=worst('joint'),highest_energy=max(r['joint'] for r in sub))
        t.append(v)
save('summary.csv',t)
