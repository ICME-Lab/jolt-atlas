"""Synthetic fixed-input DeltaNet paths, one value coordinate each."""
from pathlib import Path
import csv
import sys
import numpy as np

out = Path(sys.argv[1])
T,L,J,W = 4096,128,256,12
R = L*L
modes = ("plain","floor","mid","sign","reset","project")
i = np.arange(T,dtype=np.int64)
unit = np.zeros((T,L),np.int64)
unit[:,0] = L
flip = 1-2*(i%2)
rev = unit*flip[:,None]
orth = unit.copy()
orth[1::2] = np.roll(orth[1::2],1,axis=1)
rng = np.random.default_rng(415)
noise = rng.standard_normal((T,L))
walk = np.cumsum(noise,axis=0)
one = np.ones(T,np.int64)
zero = np.zeros(T,np.int64)
bound = 32*one
clock = i*13//T
frac = 32+((i*13)%T)*32//T
pairs = []


def project(x):
    length = np.sqrt((x*x).sum(1))[:,None]
    return np.trunc(L*x/length).astype(np.int64)


def case(name,k,v,b,n=zero,s=bound):
    assert ((k*k).sum(1)<=R).all()
    assert np.max(abs(one*v))<=4096 and np.min(one*b)>=0 and np.max(one*b)<=J
    assert n.min()>=0 and n.max()<=W and (np.diff(n)>=0).all()
    assert ((s>=32)&(s<=64)).all() and (np.diff(s<<n)>=0).all()
    pairs.append((name,k,one*v,one*b,n,s))


case("dead",unit,127,1)
case("resonance",rev,128,1)
case("reversed_signal",rev,127*flip,1)
case("orthogonal",orth,128,1)
case("orthogonal_opposed",orth,127*flip,1)
case("inactive",rev,128,0)
case("saturation",rev,4096*flip,256)
case("jump12",rev,127*flip,1,12*(i>=2048))
case("ratchet",rev,127*flip,1,clock,frac)
case("half_key",unit//2,127,1)
case("last_tie",unit,-128,1)
wave = np.zeros_like(unit,dtype=float)
wave[:,0] = np.cos(i/64)
wave[:,1] = np.sin(i/64)
signal = rng.integers(-128,129,T)
for name,k in [("circle",project(wave)),("walk",project(walk)),("noise",project(noise))]:
    case(name+"_constant",k,127,1)
    case(name+"_weak",k,signal,1)
    case(name+"_ordinary",k,signal,128)
    case(name+"_clock",k,signal,rng.integers(0,J+1,T),clock,frac)

count = len(pairs)
keys,V,gate,n,s = [np.stack(group,axis=1) for group in list(zip(*pairs,strict=True))[1:]]
shape = (count,len(modes))
prefix = np.zeros((*shape,L),np.int64)
target = np.zeros((count,1,L))
prior = np.zeros((count,L),np.int64)
previous = np.zeros(shape,np.int64)
power = 32*one[:count]
last = np.zeros_like(power)
rho = np.zeros(shape)
w = np.zeros_like(prefix,dtype=float)
radius = np.zeros(shape)
stats = {k:np.zeros(shape) for k in ("peak","state_sq","output_sq","allowance","defect","identity","shortfall")}
counts = {k:np.zeros(shape,np.int64) for k in ("u_nonzero","y_changed","largest_u","largest_y")}
checkpoints = []


def norm(x):
    return np.sqrt((x*x).sum(-1))


def records(t,error,y,yref):
    for c,(name,*_) in enumerate(pairs):
        for f,mode in enumerate(modes):
            checkpoints.append(dict(path=name,mode=mode,t=t,error=error[c,f],output=int(y[c,f]),
                                    reference=float(yref[c,0]),bound=radius[c,f]+abs(rho[c,f])))


for t in range(T):
    K = keys[t]
    b,v = gate[t],V[t]
    G = (K*K).sum(1)
    dot = (K*prior).sum(1)
    jump = n[t]-last
    cap = R>>jump
    h = J*G*(1<<jump)
    r = (J*R-b*G)*dot
    optimum = np.clip((2*r+h)//np.maximum(2*h,1),-cap,cap)
    assert (((optimum==-cap)|(h*(2*optimum-1)<=2*r))&
            ((optimum==cap)|(2*r<h*(2*optimum+1))|(G==0))).all()
    coeff = np.stack((zero[:count],cap,cap,np.where(dot<0,-cap,cap),
                      np.where(dot<0,0,cap),optimum),axis=1)
    p = s[t]<<n[t]
    decay = (power/p)[:,None]
    beta = b[:,None]/J
    kk = K[:,None,:]/L
    div = ((R<<W)*s[t])[:,None]
    before = ((prefix*K[:,None,:]).sum(-1) << (W-n[t])[:,None])
    assert (previous%R==0).all()
    incoming = coeff*(previous//R)
    D = J*div
    assert ((-D<=2*incoming)&(2*incoming<D)).all()
    raw = b[:,None]*(div*v[:,None]-before)+incoming
    u = (raw+D//2)//D
    assert np.max(abs(u))<2**23 and (u[b==0]==0).all()
    E = raw-u*D
    high = E>>30
    assert ((high>=-8*s[t,:,None])&(high<8*s[t,:,None])).all()
    kept = E-(E%32768)
    kept[:,0] = 0
    kept[:,2:] += 16384
    oldrho = rho
    rho = kept/D
    tail = (E-kept)/D
    assert np.max(abs(tail[:,2:]))<=2.0**-25
    prefix += (p[:,None]*u)[:,:,None]*K[:,None,:]
    state = prefix/(p[:,None,None]*L)
    after = ((prefix*K[:,None,:]).sum(-1) << (W-n[t])[:,None])
    y = (after+div//2)//div
    target *= decay[:,:,None]
    target += (beta*(v[:,None]-(target*kk).sum(-1)))[:,:,None]*kk
    yref = (target*kk).sum(-1)
    lam = coeff/cap[:,None]
    defect = (lam+beta*dot[:,None]/R)[:,:,None]*kk-prior[:,None,:]/L
    gap = norm(defect)
    assert (gap[:,-1,None]<=gap+1e-13).all()
    corrected = state-target+kk*rho[:,:,None]
    pred = (decay[:,:,None]*(w-kk*(beta*(w*kk).sum(-1))[:,:,None]+
                             oldrho[:,:,None]*defect)-kk*tail[:,:,None])
    radius = decay*(radius+abs(oldrho)*gap)+abs(tail)
    error = norm(state-target)
    bound = radius+abs(rho)
    assert (norm(corrected-pred)<1e-9).all() and (error<=bound+1e-8).all()
    stats["peak"] = np.maximum(stats["peak"],error)
    stats["state_sq"] += error**2
    stats["output_sq"] += (y-yref)**2
    stats["defect"] += gap
    stats["identity"] = np.maximum(stats["identity"],norm(corrected-pred))
    stats["shortfall"] = np.maximum(stats["shortfall"],error-bound)
    stats["allowance"] = bound
    counts["u_nonzero"] += u!=0
    counts["y_changed"] += y!=np.floor(yref+.5)
    counts["largest_u"] = np.maximum(counts["largest_u"],abs(u))
    counts["largest_y"] = np.maximum(counts["largest_y"],abs(y))
    if t+1 in (1,2,16,64,254,256,512,1024,2048,4096):
        records(t+1,error,y,yref)
    last,prior,power,previous,w = n[t],K,p,kept,corrected

assert counts["u_nonzero"][0,0]==0
assert next(r["output"] for r in checkpoints if r["path"]=="resonance" and
            r["mode"]=="floor" and r["t"]==254)==-127
results = []
for c,(name,*_) in enumerate(pairs):
    for f,mode in enumerate(modes):
        results.append(dict(path=name,mode=mode,t=T,final=error[c,f],peak=stats["peak"][c,f],
                state_rms=np.sqrt(stats["state_sq"][c,f]/T),output_rms=np.sqrt(stats["output_sq"][c,f]/T),
                mean_defect=stats["defect"][c,f]/T,allowance=stats["allowance"][c,f],
                identity=stats["identity"][c,f],shortfall=stats["shortfall"][c,f],
                **{key:int(x[c,f]) for key,x in counts.items()}))
    print(name,*(round(float(row["peak"]),5) for row in results[-len(modes):]),flush=True)
for path,rows in (("results",results),("checkpoints",checkpoints)):
    with (out/(path+".csv")).open("w",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
