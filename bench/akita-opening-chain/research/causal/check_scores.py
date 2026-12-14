"""Check the integer certificates directly against the public Q10 files."""

from pathlib import Path
import csv
import hashlib
import math
import struct
import sys

root, data = map(Path, sys.argv[1:])
base = 2**48


def rows(file):
    with (data / (file+".csv")).open() as f:
        return list(csv.DictReader(f))


def transform(v, gains, C, S, pos):
    e = sum(x*x for x in v)
    h = math.isqrt(32*e + 4295)
    s = (2**30+h//2)//h
    y = [(a*b*s+2**23)//2**24 for a,b in zip(v,gains)]
    out = []
    for i in range(128):
        k = 64*pos+i%64
        sin = S[k] if i >= 64 else -S[k]
        out.append((y[i]*C[k]+y[i^64]*sin+8)//16)
    assert all(-127 <= (a+32768)//65536 <= 127 for a in v+y+out)
    return out


bounds, pairs, scales, samples = map(rows, ("bounds","pairs","scales","witness"))
assert len(pairs) == len(bounds) == 84 and len(scales)==84*16
checked = 0
for i, m in enumerate(bounds):
    t, layer = (int(m[j]) for j in ["T","layer"])
    assert i == [64,256,1024].index(t)*28+layer and layer in range(28)
    case = {64:"p54",256:"p216",1024:"p1001"}[t]
    model = (root/case/"public/model").read_bytes()
    assert hashlib.sha256(model).hexdigest() == m["model_sha256"]
    qg, kg = (struct.unpack_from("<128i",model,4*(2304*layer+1024+128*j)) for j in (0,1))
    co, si = (struct.unpack_from(f"<{64*t}b",model,2**18+64*t*j) for j in (0,1))
    p = pairs[i]
    assert [p[x] for x in ("T","layer")] == [str(t),str(layer)]
    vp, vq, vk = ([int(p[f"{kind}{j}"]) for j in range(num)]
                  for kind,num in (("p",64),("q",128),("k",128)))
    assert min(vp+vq+vk)>0
    for j in range(64):
        phases = set(zip(co[j::64],si[j::64]))
        assert all(c*c+s*s <= 289 and max(abs(c),abs(s))<=16 for c,s in phases)
        u,v,k,l = vq[j],vq[j+64],vk[j],vk[j+64]
        for C,S in phases:
            for D,T in phases:
                x = C*D+S*T
                y = C*T-S*D
                a,b = qg[j]*kg[j]*x, -qg[j]*kg[j+64]*y
                c,d = qg[j+64]*kg[j]*y, qg[j+64]*kg[j+64]*x
                left, right = vp[j]**2-a*a-c*c, vp[j]**2-b*b-d*d
                assert min(left,right)>=0 and left*right >= (a*b+c*d)**2
                left, right = u*v*k-v*a*a-u*c*c, u*v*l-v*b*b-u*d*d
                assert min(left,right)>=0 and left*right >= (v*a*b+u*c*d)**2
                checked += 1
    caps = dict(pair=0,q=0,k=0)
    for j in range(2,18):
        s = {k:int(v) for k,v in scales[i*16+j-2].items()}
        assert (s["T"],s["layer"],s["scale_min"],s["scale_max"]) == (t,layer,j,16519105 if j==17 else j)
        h = min(2**29,2**31//(2*j-1))
        energy = 136*base if j==17 else min(2**53,((h+1)**2-4295)//32)*j*j
        assert energy == s["energy_numerator"] <= 200*base
        for name, values in zip(caps, (vp,vq,vk)):
            mu = s[name+"_threshold"]
            assert mu>=0 and (j<17 or mu>=max(values))
            cost = mu*energy + sum(max(0,x-mu) for x in values)*j*j*(2**53//len(values))
            assert cost == s[name+"_cost"]
            caps[name] = max(caps[name],cost)
    ideal = min(2*caps["pair"], caps["q"]+caps["k"])
    error = 34*(16*(max(map(abs,qg))+max(map(abs,kg)))+17)
    total = (ideal+2**56-1)//2**56 + error
    assert total == int(m["total"]) < 2**33
    assert int(m["fits"]) == int(total < 2**32)
    ex = [r for r in samples if r["T"]==str(t) and r["layer"]==str(layer)]
    assert len(ex)==int(total>=2**32)
    if ex:
        r = {k:int(v) for k,v in ex[0].items()}
        assert 0 <= r["key_plus"] < r["key_minus"] <= r["query"] < t
        q,k = [0]*128, [0]*128
        q[r["q_lane"]] = k[r["k_lane"]] = r["amplitude"]
        a = transform(q,qg,co,si,r["query"])
        b = transform(k,kg,co,si,r["key_plus"])
        c = transform([-x for x in k],kg,co,si,r["key_minus"])
        left,right = (sum(x*y for x,y in zip(a,v)) for v in (b,c))
        assert (left,right)==(r["score_plus"],r["score_minus"])
        assert 2**32 <= left-right == r["gap"] <= total
        print(t,layer,left,right,left-right)
print(len(bounds),"layer-height certificates,",checked,"ordered phase pairs,",len(samples),"local obstructions")
