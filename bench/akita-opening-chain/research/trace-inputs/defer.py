"""I0239. Replay the old draws, testing only the algebra of the changed messages."""
import json,struct,sys
from pathlib import Path
here=Path(__file__).resolve().parent
for f in ["model-opening","maverick-products"]:sys.path.insert(0,str(here.parent/f))
import verify,boundary
from check import add,sub,mul,evaluate,ZERO,ONE
r=verify.r
assert r is boundary.r and __debug__
def replay(record,expected):
    t=record["trial"]
    state=r.domain(t)
    q=[]
    for j,hashes in enumerate(r.prepare(record)):
        state=r.bind(state,hashes)
        if j:q.append(r.draw(state))
    y=r.combine(t,record["model"])
    assert len(q)==20 and len(y)==52
    trials=0
    for s,a in enumerate(record["anchors"]):
        a=tuple(a)
        sent=[[tuple(x) for x in row[s]] for row in record["rounds"]]
        full=a
        z=ZERO
        b=ONE
        for (u,v,w),x in zip(sent,q,strict=True):
            assert add(u,v)==full
            full=evaluate((u,v,w),x)
            z=evaluate((u,sub(z,u),w),x)
            b=mul(b,mul(x,sub((2,0),x)))
            assert full==add(z,mul(b,a))
        if expected:
            h,*v=expected[s]
            assert h==a
        else:
            p,c=r.coefficients(t,s)
            f=ONE
            for u,x in zip(p,q,strict=True):
                f=mul(f,add(mul(u,x),mul(sub(ONE,u),sub(ONE,x))))
            v=[mul(x,f) for x in c]
        target=sub(r.dot(y,v),mul(b,a))
        assert z==target
        for j in range(52):
            assert z!=add(target,y[j])
            trials+=1
        assert z!=sub(target,b)
        trials+=1
        for j in range(20):
            for m in [0,2]:
                h=ZERO
                for i,((u,_,w),x) in enumerate(zip(sent,q,strict=True)):
                    if i==j:
                        if m==0:u=add(u,ONE)
                        else:w=add(w,ONE)
                    h=evaluate((u,sub(h,u),w),x)
                assert h!=target
                trials+=1
        for x in [ZERO,(2,0)]:
            u,v,w=sent[0]
            assert evaluate((u,v,w),x)==evaluate((u,sub(ZERO,u),w),x)
    print("slots",len(record["anchors"]),"quadratic steps",20*len(record["anchors"]),
          "changed single fields rejected",trials,"zero multipliers checked",2*len(record["anchors"]))
if __name__=="__main__":
    for arg in sys.argv[1:]:
        pub=Path(arg)
        local=pub/"boundaries.bin"
        mode=boundary if local.exists() else verify
        mode.bind(bytes.fromhex((pub/"pin.txt").read_text()))
        v=None
        if local.exists():
            raw=local.read_bytes()
            assert len(raw)==24*848
            v=[boundary.fields(raw[i:i+848]) for i in range(0,len(raw),848)]
        for path in sorted(pub.glob("rounds*.json")):
            print("actual" if v else "synthetic",path.name)
            replay(json.loads(path.read_text()),v)
