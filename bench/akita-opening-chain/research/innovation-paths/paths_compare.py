"""Same paths at the same refined grid, with the gate before and after rounding."""
import contextlib
import csv
import io
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import numpy as np
out = Path(sys.argv[1])
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"carry-paths"))
with TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
    sys.argv[1] = tmp
    from paths import T,L,J,W,R,V,keys,s,n,gate,count,pairs,norm,results

g = np.array([1,1,4,4,16,16])
assert T*g.max()**2<=2**20
first = np.arange(len(g))%2==1  # True rounds the innovation before applying the gate
mode = [("pre" if f else "post")+str(r) for r,f in zip(g,first,strict=True)]
write_scale = np.where(first,J,1)
shape = (count,len(g))
prefix = np.zeros((*shape,L),np.int64)
ref = np.zeros((count,1,L))
power = np.full(count,32,np.int64)
mass = np.zeros((count,1))
measure = {k:np.zeros(shape) for k in ("peak","squares","ysq","shortfall","error_cost")}
codes = {k:np.zeros(shape,np.int64) for k in
         ("nonzero","changes","umax","ymax","pmax","hmax","amax","ties","utop","ytop")}


def reads(raw,d):
    code = (raw+d//2)//d
    error = raw-code*d
    assert ((-d<=2*error)&(2*error<d)).all()
    return code,error


def dot():
    a = (prefix*K[:,None,:]).sum(-1)
    bound = int(abs(a).max())
    assert bound<2**63 and (((2**63-1)>>shift)>=abs(a)).all()
    return a << shift


for i in range(T):
    K = keys[i]
    b,v = gate[i,:,None],V[i,:,None]
    S = s[i,:,None]
    p = s[i]<<n[i]
    shift = W-n[i,:,None]
    alpha = (power/p)[:,None]
    beta = b/J
    mass = alpha**2*mass+beta
    C = (R<<W)*S
    D = C*J
    before = dot()
    coef = np.where(first,1,b)
    write = np.where(first,b,1)
    raw = (C*write_scale*g*v-before)*coef
    u,E = reads(raw,D)
    negative = reads(-before,D)[0]
    assert np.array_equal(u[:,first],(g*v+negative)[:,first])
    assert ((abs(u)<2**23)&(abs(raw)<6400000*D)).all()
    prefix += ((write*u)*p[:,None])[:,:,None]*K[:,None,:]
    assert abs(prefix).max()<2**55
    after = dot()
    y,F = reads(after,C*write_scale)
    assert abs(y).max()<2**23
    # Exactly the same signed high table for both operations.
    h,a = E>>30,(E>>15)%32768
    h2 = F>>np.where(first,30,22)
    assert ((-8*S<=h)&(h<8*S)&(-8*S<=h2)&(h2<8*S)).all()
    state = prefix/(p[:,None]*L*write_scale*g)[:,:,None]
    kk = K[:,None,:]/L
    ref *= alpha[:,:,None]
    ref += (beta*(v-(ref*kk).sum(-1)))[:,:,None]*kk
    yref = (ref*kk).sum(-1)
    err = norm(state-ref)
    loss = -E/D*write/write_scale/g
    charge = np.divide(loss*loss,beta,out=np.zeros_like(err),where=beta>0)
    measure["error_cost"] = alpha**2*measure["error_cost"]+charge
    bound = np.sqrt(measure["error_cost"])
    assert (err<=bound+1e-8).all()
    assert (measure["error_cost"][:,first]<=mass/(4*g[first]**2)+1e-8).all()
    measure["shortfall"] = np.maximum(measure["shortfall"],err-bound)
    measure["peak"] = np.maximum(measure["peak"],err)
    measure["squares"] += err**2
    measure["ysq"] += (y/g-yref)**2
    codes["nonzero"] += write*u!=0
    codes["changes"] += y!=np.floor(g*yref+.5)
    codes["ties"] += 2*E==-D
    for k,x in (("umax",u),("ymax",y),("pmax",np.max(abs(prefix),axis=-1)),
                ("hmax",h),("amax",a),("utop",raw),("ytop",after)):
        codes[k] = np.maximum(codes[k],abs(x))
    power = p

rows = []
for j,(name,*_) in enumerate(pairs):
    prior = next(r for r in results if r["path"]==name and r["mode"]=="plain")
    assert abs(prior["peak"]-measure["peak"][j,0])<1e-10 and prior["y_changed"]==codes["changes"][j,0]
    for k,label in enumerate(mode):
        rows.append(dict(path=name,mode=label,t=T,final=err[j,k],peak=measure["peak"][j,k],
            state_rms=np.sqrt(measure["squares"][j,k]/T),output_rms=np.sqrt(measure["ysq"][j,k]/T),
            final_bound=bound[j,k],violation=measure["shortfall"][j,k],
            **{key:int(val[j,k]) for key,val in codes.items()}))
    print(name,*(round(r["peak"],6) for r in rows[-len(mode):]),flush=True)
with (out/"results.csv").open("w",newline="") as f:
    writer = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
