"""E03266. Locate calibration changes without fitting to this panel."""
from pathlib import Path
import sys,json,math,csv
from hashlib import sha256
import numpy as np
src,plans,out,root=map(Path,sys.argv[1:])
def sha(x):return sha256(x).hexdigest()
def data(k):return list(csv.DictReader((out.parent/k).open()))
def save(name,z):
    with (out/name).open('w') as f:
        w=csv.DictWriter(f,fieldnames=z[0],lineterminator='\n')
        w.writeheader()
        w.writerows(z)
def weights(k,sh,t):return np.memmap(src/k,t,'r',shape=(28,*sh))
def share(x,k):
    a=x.ravel()
    return np.partition(a,len(a)-k)[-k:].sum()/a.sum()
def top_mass(x,k):return np.partition(x.ravel(),x.size-k)[-k:]
def score(s,c,b,d,weight):
    U,G,Y,UU,GG,YY,UG,UY,GY=s
    return weight*(YY+c*c*UU+b*b*GG+d*d+2*(c*b*UG+c*d*U+b*d*G-c*UY-b*GY-d*Y))

bench=(plans.parent/'answer-proof/fixed.json').read_bytes()
assert sha(bench)=='0d37d9075591d17a3be70bd4583e5e63c0386bf853fec6d78bbca31116ec80cc'
seq=json.loads(bench)
first=seq[0][1]
common=next(i for i in range(min(len(p) for _,p,_ in seq)) if len({p[i] for _,p,_ in seq})!=1)
sequences=[p+s[:-1] for _,p,s in seq]
nodes=sum(len({tuple(x[:i+1]) for x in sequences if len(x)>i}) for i in range(max(map(len,sequences))))
assert (common,nodes)==(3,22745) and len({tuple(x[:4]) for x in sequences})==47 and len({tuple(x[:8]) for x in sequences})==64
vocab=(root/'tokenizer.json').read_bytes()
assert sha(vocab)=='aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4'
num={k for w,k in json.loads(vocab)['model']['vocab'].items() if len(w)==1 and w in '0123456789'}
assert len(num)==10
tok=np.array([k for _,p,s in seq for k in [p[-1]]+s[:-1]])
digit=np.isin(tok,list(num))
req=np.repeat(np.arange(64),[len(s) for _,p,s in seq])
n=len(tok)
assert n==17375
mats=[weights(k,(1024,),'<i4') for k in ('pre','pg','pu')]
mats.extend(weights(k,(3072,1024),'<i2') for k in ('g','u'))
mats.append(weights('d',(1024,3072),'<i2'))
tab=np.fromfile(src/'lookup','<i4')
meta=data('ffn-gram/weights.csv')
saved=[r for r in data('swiglu-quality/items.csv') if r['mode']=='v16']
prior={(int(r['layer']),r['mode']):r for r in data('channel-gram/layers.csv') if r['part']=='targets'}
pins={(int(r['layer']),r['mode']):r for r in data('affine-channels/fit.csv')}
mom=np.load(plans/'moments.npy',allow_pickle=False)
assert mom.shape==(28,9,3072)
H=[]
for i,(item,p,s) in enumerate(seq):
    v=np.memmap(src/f'h-{i}','<i2','r',shape=(28,len(p+s)-1,1024))
    assert sha(v)==saved[i]['h_sha256']
    H.append(v[:,len(p)-1:])
keys=['fit64','fit256','prune256']
bank={}
for k in keys:
    with np.load(plans/(k+'.npz'),allow_pickle=False) as z:bank[k]=z['off'],z['cbd']
values={k:[]for k in keys}
positions={k:np.zeros(n) for k in keys}
cells={k:[] for k in keys}
obs=[]
for layer in range(28):
    dig=sha256()
    for w in mats:dig.update(w[layer])
    assert dig.hexdigest()==meta[layer]['hash']
    pre,pg,pu,g,u,d=[v[layer].astype(np.int64) for v in mats]
    h=np.vstack([v[layer] for v in H]).astype(float)
    ix=np.flatnonzero(bank['fit256'][0][layer]|bank['prune256'][0][layer])
    def dot(w,shift):
        a=w[ix]<<shift
        assert 1024*int(abs(h).max())*int(abs(a).max())<2**53
        return (h@a.T.astype(float)).astype(np.int64)
    G=dot(g,pg)
    U=dot(u,pu)
    z=(G+32)//64
    Y=U*np.where(z<=-16384,0,np.where(z>=16384,np.minimum(z,32768),tab[z.clip(-16384,16384)+16384]))
    for k,(mask,code) in bank.items():
        p=pins[layer,k]
        assert sha(mask[layer].astype('u1'))==p['mask_sha256'] and sha(code[:,layer].astype('<i8'))==p['code_sha256']
        sel=mask[layer]
        sub=sel[ix]
        assert sub.sum()==sel.sum()
        c,b,o=code[:,layer][:,sel]
        q=(d[:,sel]**2).sum(0).astype(float)
        cal=score(mom[layer][:,sel],c/1024,b/1024,o/2**30,q)
        dev=c*U[:,sub]+16*b*G[:,sub]+o-Y[:,sub]
        e=(dev.astype(float)/2**30)**2*q
        power=e.sum(0)/n
        assert np.isclose(cal.sum(),float(p['train_score']),rtol=1e-9)
        assert np.isclose(power.sum(),float(prior[layer,k]['diag']),rtol=1e-9)
        values[k].append(power)
        positions[k]+=e.sum(1)
        cells[k].append(top_mass(e,1000))
        t=np.argmax(power)
        obs.append(dict(mode=k,layer=layer,train=cal.sum(),target=power.sum(),ratio=power.sum()/cal.sum(),
            worst=np.flatnonzero(sel)[t],top_value=power[t],prior_value=cal[t],
            single=share(power,1),four=share(power,4),digit=e[digit].sum()/e.sum(),
            position=share(e.sum(1),100),hundred_cells=share(e,100)))
    print(layer,flush=True)

summary=[]
for k in keys:
    p=positions[k]
    a=np.stack(values[k])
    v=a.ravel()
    x=np.bincount(tok,weights=p)
    r=np.bincount(req,weights=p)
    peak=np.concatenate(cells[k])
    b=min(100,len(v))
    summary.append(dict(mode=k,targets=n,digits=digit.sum(),digit_mass=p[digit].sum()/p.sum(),
            unit1=share(v,1),unit10=share(v,10),unit100=share(v,b),layer1=share(a.sum(1),1),
            layer4=share(a.sum(1),4),req1=share(r,1),req8=share(r,8),tok1=share(x,1),tok10=share(x,10),
            pos1=share(p,1),pos100=share(p,100),cell1=peak.max()/p.sum(),cell1000=top_mass(peak,1000).sum()/p.sum(),
            largest=np.argmax(a.sum(1))))
save('channels.csv',obs)
save('concentration.csv',summary)
