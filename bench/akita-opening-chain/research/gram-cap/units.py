"""I0478. Certified activation units for QKV and common-mass output."""
from iterate import bounds,caps,base,out,key_shift,save
from pathlib import Path
import sys
import numpy as np

P=2**64-59
q=65437
J=4294639621
get=bounds.model(Path(sys.argv[1]))


def roundcodes(f,b,d=1):
    x=f*b
    z=np.floor(x/d+.5).astype(np.int64)
    # BF16 inputs and these small integer multipliers have exact binary64 products.
    assert ((2*z-1)*d<=2*x).all() and (2*x<(2*z+1)*d).all()
    return z


def parts(w,g):
    return (bounds.ceilroot(caps(w*g,8)[-1]),64*bounds.ceilroot(caps(w,8)[-1]))


def radius(t,u):
    return u*t[0]+t[1]


def bound(t,u):
    return radius(t,u)**2+4295*512*u*u


layers,plans,values=[],[],[]
for l in range(28):
    g=roundcodes(get(l,"input_layernorm"),1024)
    heads=[]
    for role in "qk":
        w=roundcodes(get(l,f"self_attn.{role}_proj"),4096)
        for h,row in enumerate(w.reshape(-1,128,1024)):
            heads.append((role,h,parts(row,g)))
    u=max(v for v in range(1,33) if all(bound(t,v)<P for r,h,t in heads))
    assert u>=16
    for role,h,t in heads:
        b=bound(t,u)
        plans.append(dict(layer=l,role=role,head=h,u=u,b=128*u,ideal=t[0],error=t[1],
                          cap=b,nu=key_shift(b)))
    layers.append(dict(layer=l,u=u,half=32 if u==32 else 16,b=128*u,
                       maximum=max(bound(t,u) for r,h,t in heads),
                       half_cap=max(bound(t,16) for r,h,t in heads),
                       larger=min(u+1,32),larger_cap=max(bound(t,min(u+1,32)) for r,h,t in heads)))
    v=get(l,"self_attn.v_proj")
    w=roundcodes(get(l,"self_attn.o_proj"),4096).reshape(1024,16,128)
    lengths=(w*w).sum(2)
    c=np.array([bounds.ceilroot(int(a)) for a in lengths.flat],np.int64).reshape(1024,16)
    for name,u0,m,den in [("half",layers[-1]["half"],1,128*layers[-1]["half"]),
                          ("q12",32,1,4096),("unit",u,1,128*u),
                          ("p16",u,16,q),("p8",u,8,q),("p4",u,4,q)]:
        a=roundcodes(v,den*32,m*u0)
        assert abs(a).max() < (1<<31)
        d=[radius(parts(row,g),u0) for row in a.reshape(8,128,1024)]
        b=[(r*m+den-1)//den+6 for r in d]
        V=max(b)
        n=m*max(d)
        pre=max(sum(int(x)*int(t) for x,t in zip(r,np.repeat(b,2))) for r in c)
        acc=pre<<20
        y=(acc+J//2)//J
        # Signed update source plus public 65536 corrections of at most 127.
        margin=P-102*(acc+J*65536*127+J)-J*1108343775
        values.append(dict(mode=name,layer=l,u=u0,m=m,den=den,code=int(abs(a).max()),
                           sse=float(((a*(m*u0/(32*den))-v)**2).sum()),raw=n,v_radius=V,
                           output=acc,update=y,margin=margin))
    print(l,u,flush=True)
save("layers",layers)
save("heads",plans)
save("values",values)
for k in dict.fromkeys(r["mode"] for r in values):
    t=[r for r in values if r["mode"]==k]
    print(k,"sse",sum(r["sse"] for r in t),*[max(r[m] for r in t) for m in
          ("code","raw","v_radius","output","update")],min(r["margin"] for r in t))
