"""I0425. Exact integer upper bounds for direct and reciprocal rotary rules."""
import csv, hashlib, json, math, sys
from pathlib import Path
import numpy as np

model,cache,tmp,out=map(Path,sys.argv[1:])
data=Path(__file__).resolve().parents[2]/'results'
K=65536
def digest(b):
    return hashlib.sha256(b).hexdigest()

def dump(name,rows):
    with (out/(name+'.csv')).open('w') as f:
        w=csv.DictWriter(f,rows[0],lineterminator='\n')
        w.writeheader()
        w.writerows(rows)

def upper(num,den):
    a=math.isqrt((num*K*K)//den)
    q=a+int(a*a*den<num*K*K)
    assert (q-1)**2*den<num*K**2<=q*q*den or q==num==0
    return q

def radius(C2,m,u):
    return upper(4295*int(C2),4294*m*2**(2*u))

def gap(x,y,e):
    return 2*(x+K*e)*(y+K*e)//(K*K)

def cap(r):
    return (2*r+K)//(2*K)

def read(r):
    start,end=int(r['start']),int(r['end'])
    for p in (cache/r['model']).glob(r['shard']+'-*'):
        a,b=map(int,p.name.rsplit('-',2)[-2:])
        if a<=start and b>=end:
            d=p.read_bytes()[start-a:end-a]
            assert digest(d)==r['sha256'] and r['dtype']=='BF16' and r['shape']=='256'
            w=1+(np.frombuffer(d,'<u2').astype('<u4')<<16).view('<f4').astype(float)
            z=np.ldexp(w,24).astype('int64')
            assert np.all(np.ldexp(z.astype(float),-24)==w)
            return z
    raise FileNotFoundError(r['tensor'])

def rounded(z,mul,div):
    # Exact nearest z*sqrt(mul/div) with ties upward.
    a=4*z*z*mul
    b=math.isqrt(a//div)
    if z>=0:
        return (b+1)//2
    return -((b+1)//2-int(b%2==1 and b*b*div==a))

def candidate(W,n,ratio):
    answer=[]
    for w,x,y in zip(W,ratio,ratio[::-1]):
        a=[rounded(int(z)*n,int(v),int(u)*2**48) for z,u,v in zip(w,x,y,strict=True)]
        answer.append(a)
    return np.array(answer,'int64')

def maxima(w):
    return np.r_[np.tile(np.abs(w[:64].reshape(2,32)).max(0),2),abs(w[64:])]

def diags(Z):
    G=np.max(abs(Z),axis=1)
    r=[radius((int(v)*257)**2,16,8) for v in G]
    g=gap(*r,8)
    a=[int(np.max(abs(w[:64]))) for w in Z]
    u=[int(np.max(abs(w[64:]))) for w in Z]
    C=[max(257*b,256*c) for b,c in zip(a,u)]
    s=[radius(v*v,16,8) for v in C]
    return dict(q=G[0],k=G[1],qrad=r[0],krad=r[1],qcode=cap(r[0]),kcode=cap(r[1]),
                gap=g,split_gap=gap(*s,8),digest=digest(Z.astype('<i2')))

slices={}
for r in csv.DictReader((data/'qwen-gates/slices.csv').open()):
    name=r['tensor'].split('.')
    if name[-3]=='self_attn' and name[-2] in ('q_norm','k_norm'):
        key=(r['model'],int(name[-4]))
        slices.setdefault(key,{})[name[-2][0]]=read(r)
assert len(slices)==18 and all(set(s)=={'q','k'} for s in slices.values())
hybrid,per=[],{}
for (name,i),roles in sorted(slices.items()):
    W=np.stack([roles['q'],roles['k']])
    norm=np.stack(list(map(maxima,W)))
    assert norm.min()>0
    base=np.ones_like(W)
    direct=diags(candidate(W,256,base))
    assert direct['gap']<65536
    for t,ratio in [('original',base),('minimax',norm)]:
        lo,hi=0,1024
        while hi-lo>1:
            n=(lo+hi)//2
            if diags(candidate(W,n,ratio))['gap']<65536:
                lo=n
            else:
                hi=n
        assert 256<=lo and diags(candidate(W,lo+1,ratio))['gap']>=65536
        per[name,i,t]=(lo,W,ratio)
for (name,i,t),(limit,W,ratio) in per.items():
    common=min(v[0] for (m,_,k),v in per.items() if m==name and k==t)
    for route,n in [('unit',256),('common',common),('layer',limit)]:
        d=diags(candidate(W,n,ratio))
        assert d['gap']<65536
        hybrid.append(dict(model=name,layer=i,grid=t,scale=route,n=n,**d))
for m in sorted({k[0] for k in per}):
    for t in ['original','minimax']:
        for route in ('unit','common','layer'):
            a=[x for x in hybrid if (x['model'],x['grid'],x['scale'])==(m,t,route)]
            print(m,t,route,len(a),min(x['n'] for x in a),max(x['n'] for x in a),
                  max(x['qcode'] for x in a),max(x['kcode'] for x in a),max(x['gap'] for x in a))
dump('hybrid',hybrid)

path=model/'model.safetensors'
with path.open('rb') as f:
    assert hashlib.file_digest(f,'sha256').hexdigest()=='f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b'
    f.seek(0)
    size=int.from_bytes(f.read(8),'little')
    spec=json.loads(f.read(size))
gains=[]
for i in range(28):
    for side in 'qk':
        t=spec[f'model.layers.{i}.self_attn.{side}_norm.weight']
        assert t['dtype']=='BF16' and t['shape']==[128]
        x=np.memmap(path,'<u2','r',offset=8+size+t['data_offsets'][0],shape=(128,))
        gains.append((x.astype('<u4')<<16).view('<f4').astype(float))
g=np.stack(gains).reshape(28,2,2,64)
a,b=np.linalg.norm(g[:,0],axis=1),np.linalg.norm(g[:,1],axis=1)
recorded={v['mode']:v['sha256'] for v in csv.DictReader((data/'grid-balance/gains.csv').open())}
q3=[]
for u,v in ((4,4),(5,5),(5,7),(6,6),(7,7)):
    for kind in ('s','b'):
        mode=f'{kind}{u}{v}'
        ratio=np.sqrt(2.**(u-v)*b/a) if kind=='b' else np.ones_like(a)
        Z=np.floor(g*256*np.stack([ratio,1/ratio],axis=1)[:,:,None,:]+.5).astype('<i2')
        if kind=='b':
            assert digest(Z)==recorded[mode]
        for i,z in enumerate(Z):
            V=np.abs(z).max(axis=(1,2))
            r=[radius((257*int(V[j]))**2,32,shift) for j,shift in enumerate((u,v))]
            q3.append(dict(mode=mode,layer=i,q=V[0],k=V[1],qrad=r[0],krad=r[1],
                      qcode=cap(r[0]),kcode=cap(r[1]),gap=gap(*r,6)))
        last=q3[-28:]
        print(mode,*[max(r[k] for r in last) for k in ('qcode','kcode','gap')])
dump('direct',q3)

# Joint tables and the refits keep the same phase and rotation shift.
source={v['tag']:v for v in csv.DictReader((data/'grid-phase/coefficients.csv').open())}
other={v['tag']:v for v in csv.DictReader((data/'phase-gram/totals.csv').open())}
rec=[]
for p in (6,10,14):
    root='joint'+str(p)
    buf=(tmp/'grid-phase'/(root+'.bin')).read_bytes()
    assert digest(buf)==source[root]['digest']
    phase=np.frombuffer(buf,'i1',offset=14336).reshape(64,2,4096).astype('int64')
    peak=(phase**2).sum(axis=1).max(axis=1)
    for tag in (root,root+'fit'):
        if root==tag:
            z=buf[:14336]
        else:
            z=(tmp/'phase-gram'/(tag+'.bin')).read_bytes()
            assert digest(z)==other[tag]['digest']
        gain=np.frombuffer(z,'<i2').reshape(64,112).T.reshape(28,2,2,64).astype('int64')
        if tag in recorded:
            assert digest(gain.astype('<i2').tobytes())==recorded[tag]
        for i,x in enumerate(gain):
            C=((x**2)*peak).max(axis=(1,2))
            r=[upper(136*2**48*int(v),2**(2*(14+p))) for v in C]
            rec.append(dict(mode=tag,layer=i,Cq2=C[0],Ck2=C[1],qcode=cap(r[0]),kcode=cap(r[1])))
        print(tag,*[max(r[k] for r in rec[-28:]) for k in ('qcode','kcode')],other[tag]['output_bound'])
dump('reciprocal',rec)

# Distinct local obstructions. These do not assume reachability from a token sequence.
def pair_rule(x,y,g,h,c,s,shift,method):
    x,y,g,h,c,s=map(int,(x,y,g,h,c,s))
    u,v=c*g*x-s*h*y,s*g*x+c*h*y
    root=math.isqrt(32*(x*x+y*y)+4295)
    if method=='joint':
        den=2**24
        factor=(2**30+root//2)//root
    else:
        den=root<<shift
        if den>=65536:
            m=1
            while den>1+131070*m:
                m*=2
            assert m<=16384
            q=2*m-1
            den=65536+(2*((den-65536+q-1)//(2*q))+1)*q
        factor=1
    return (u*factor+den//2)//den,(v*factor+den//2)//den

theta=json.loads((model/'config.json').read_text())['rope_theta']
angles=theta**(-np.arange(0,128,2)/128)
def coeff(f,t):
    return tuple(int(np.floor(v*256+.5)) for v in (np.cos(t*angles[f]),np.sin(t*angles[f])))

examples=[]
for mode in ('s77','b77','b57'):
    u,v=map(int,mode[1:])
    ratio=np.sqrt(2.**(u-v)*b/a) if mode[0]=='b' else np.ones_like(a)
    Z=np.floor(g*256*np.stack([ratio,1/ratio],axis=1)[:,:,None,:]+.5).astype('<i2')
    best=None
    for i,z in enumerate(Z):
        for f in range(64):
            qg,kg=z[:,:,f]
            for x,y in ((64,0),(0,64)):
                q=pair_rule(x,y,*qg,*coeff(f,1),u,'direct')
                for l,r in ((64,0),(0,64)):
                    first=pair_rule(l,r,*kg,*coeff(f,0),v,'direct')
                    last=pair_rule(-l,-r,*kg,*coeff(f,1),v,'direct')
                    d=q[0]*(first[0]-last[0])+q[1]*(first[1]-last[1])
                    if best is None or abs(d)>best['gap']:
                        best=dict(mode=mode,layer=i,f=f,qx=x,qy=y,kx=l,ky=r,
                            q0=q[0],q1=q[1],k00=first[0],k01=first[1],k10=last[0],k11=last[1],gap=abs(d))
    assert best['gap']>=65536
    print('gap',best)
    examples.append(best)
dump('gap-witness',examples)

def joint(tag):
    t=(tmp/'grid-phase/joint10.bin').read_bytes()
    assert digest(t)==source['joint10']['digest']
    w=t[:14336] if tag=='joint10' else (tmp/'phase-gram/joint10fit.bin').read_bytes()
    assert tag=='joint10' or digest(w)==other[tag]['digest']
    return (np.frombuffer(w,'<i2').reshape(64,28,2,2).astype('int64'),
            np.frombuffer(t,'i1',offset=14336).reshape(64,2,4096).astype('int64'))

g0,phase=joint('joint10')
g1,_=joint('joint10fit')
affected=[]
for f in range(64):
    cs=phase[f]
    peak=int((cs**2).sum(axis=0).max())
    for i in range(28):
        def limit(x):
            return cap(upper(136*2**48*peak*int(np.abs(x).max())**2,2**48))
        assert limit(g0[f,i])<=2**21-1
        if limit(g1[f,i])<2**21:
            continue
        h,k=g1[f,i,1]
        # Pick a single key channel and maximize an actual output coordinate.
        best=None
        for x,y in ((64,0),(0,64),(1024,0),(0,1024)):
            j=(cs[0]*h*x-cs[1]*k*y)**2+(cs[1]*h*x+cs[0]*k*y)**2
            for t in (int(j.argmax()),int(abs(cs[0]).argmax()),int(abs(cs[1]).argmax()),0):
                result=pair_rule(x,y,h,k,*cs[:,t],0,'joint')
                check=max(map(abs,result))
                if best is None or check>best['code']:
                    best=dict(layer=i,f=f,bound=limit(g1[f,i]),previous=limit(g0[f,i]),kx=x,ky=y,
                        g=h,h=k,pos=t,c=cs[0,t],s=cs[1,t],k0=result[0],k1=result[1],code=check)
        affected.append(best)
assert any(r['code']>=2**22 for r in affected)
print('affected',len(affected),max(affected,key=lambda r:r['code']))
dump('fallback',affected)

# Factor repair in the single failing block. Use exact moments from I0418.
def moments(x,y):
    z=(x@y.T).astype(object)
    diag=((x*x).sum(0).astype(object)*(y*y).sum(0).astype(object)).sum()
    c=int((z*z).sum()+diag)
    assert c%2==0
    s=int(z[0,0]*z[1,1]-z[0,1]*z[1,0])
    return [c//2,s,s,c//2]

def products(w):
    x,y,z,t=map(int,w)
    return x*z,x*t,y*z,y*t

assert len(affected)==1 and affected[0]['layer']==0 and affected[0]['f']==50
angles50=np.arange(4096)*angles[50]
true=np.floor(np.stack([np.cos(angles50),np.sin(angles50)])*2**20+.5).astype('int64')
ph=phase[50]
ref,mix,same=moments(true,true),moments(true,ph),moments(ph,ph)
targets=products((g[0,:,:,50]*2**24).flatten())
constant=sum(y*y*z for y,z in zip(targets,ref))
A=[v*2**136 for v in same]
B=[y*z*2**68 for y,z in zip(targets,mix)]
def cost(w):
    return constant+sum(p*(p*d-2*b) for p,d,b in zip(products(w),A,B))
base=next(z for z in csv.DictReader((data/'phase-gram/scores.csv').open()) if
          z['tag']=='joint10' and z['layer']=='0' and z['frequency']=='50')
assert constant==int(base['norm2'])
peak=int((ph**2).sum(axis=0).max())
def bound(v):
    return cap(upper(136*2**48*peak*v*v,2**48))
maxgain=math.isqrt((2**21-1)**2//(136*peak))
while bound(maxgain+1)<2**21:
    maxgain+=1
assert bound(maxgain)<2**21 and bound(maxgain+1)>=2**21
fixed=[]
for j in range(1,maxgain+1):
    keys=[max(-maxgain,min(maxgain,(2*B[k]+j*A[k])//(2*j*A[k]))) for k in (2,3)]
    v=(0,j,*keys)
    fixed.append((cost(v),max(map(abs,v)),v))
best=min(fixed)[2]
repair=[]
for label,codes in [('original',tuple(g0[50,0].ravel())),('fit',tuple(g1[50,0].ravel())),
                    ('unit',(0,10,1400,18)),('fixed_zero',best)]:
    loss=cost(codes)
    if label in ('original','fit'):
        assert loss==int(base['initial2' if label=='original' else 'refit2'])
    row=dict(mode=label,q0=codes[0],q1=codes[1],k0=codes[2],k1=codes[3],
             loss=loss,relative=math.sqrt(loss/constant),cert=bound(max(map(abs,map(int,codes)))),
             peak=peak,maxgain=maxgain)
    repair.append(row)
    print(label,tuple(map(int,codes)),row['relative'],row['cert'],maxgain)
dump('repair',repair)
