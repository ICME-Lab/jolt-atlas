"""I0479. Single output direction, registration scan."""
from pathlib import Path
import csv, sys, math, ctypes
import numpy as np

base=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(base/"research/raw-head"))
import bounds
P,q,J=2**64-59,65437,4294639621
root=base/"results/value-direction"
layers=list(csv.DictReader((base/"results/gram-cap/layers.csv").open()))


def save(name,rows):
    with (root/(name+".csv")).open("w") as f:
        w=csv.DictWriter(f,rows[0],lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def codes(x,b,d=1):
    y=x*b
    z=np.floor(y/d+.5).astype(np.int64)
    assert ((2*z-1)*d<=2*y).all() and (2*y<(2*z+1)*d).all()
    return z


def contract(lib,g,u,v,w,d=1,m=0):
    # w[j,h,k], v[h//2,k,i]. Force standard binary64 exact integer products.
    assert 128*int(abs(v).max())*int(abs(w).max()) < 2**38
    s=np.zeros(1024,dtype=object)
    z=np.zeros(1024,dtype=np.int64)
    g=np.ascontiguousarray(g,np.int64)
    for h in range(16):
        t=w[:,h]
        a=np.ascontiguousarray(t.astype(float)@v[h//2].astype(float))
        lib.caps(ctypes.c_void_p(a.ctypes.data),ctypes.c_void_p(g.ctypes.data),
                 ctypes.c_int64(u),ctypes.c_int64(d),ctypes.c_void_p(z.ctypes.data))
        if m:
            s+=(m*z.astype(object)+q-1)//q+(abs(t).sum(1)+1)//2
        else:
            s+=z
    return int(max(s))


def price(x,den):
    y=(x+den//2)//den
    h=(y+65535)//65536
    hi=65536*h+65535
    return dict(num=x,den=den,update=y,delta=h,margin=P-x-den*hi-den//2,
                range_words=((den-1).bit_length()+15)//16)


def screen(get,lib):
    arms,raw=[],[]
    old={(r["mode"],int(r["layer"])):int(r["output"])
         for r in csv.DictReader((base/"results/gram-cap/values.csv").open())}
    for i,r in enumerate(layers):
        u=int(r["u"])
        g=codes(get(i,"input_layernorm"),1024)
        v=get(i,"self_attn.v_proj").reshape(8,128,1024)
        w=codes(get(i,"self_attn.o_proj"),4096).reshape(1024,16,128)
        for m in [16,8,4]:
            a=codes(v,32*q,m*u)
            b=contract(lib,g,u,a,w,m=m)<<20
            z=price(b,J)
            key=f"p{m}"
            arms.append(dict(layer=i,u=u,m=m,old=old[key,i],ratio=b/old[key,i],
                              weak=P-102*(b+J*65536*127+J)-J*1108343775,**z))
        c=contract(lib,g,u,codes(v,4096),w)
        for b in range(12,25):
            raw.append(dict(layer=i,u=u,b=b,**price(c<<b,(128*u*4096)<<b)))
        print(i,arms[-1]["update"],max(r["b"] for r in raw if r["layer"]==i and r["margin"]>0),flush=True)
    save("rounded",arms)
    save("direct",raw)
    for m in [16,8,4]:
        v=[r for r in arms if r["m"]==m]
        print(m,max(r["update"] for r in v),max(r["delta"] for r in v),
              min(r["weak"] for r in v),min(r["margin"] for r in v),max(r["ratio"] for r in v))
    for b in range(12,25):
        v=[r for r in raw if r["b"]==b]
        print(b,max(r["update"] for r in v),max(r["delta"] for r in v),
              min(r["margin"] for r in v),sum(r["margin"]>0 for r in v))


if __name__=="__main__":
    screen(bounds.model(Path(sys.argv[1])),ctypes.CDLL(sys.argv[2]))
