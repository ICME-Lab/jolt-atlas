"""O0420. Reconcile O0418/O0419 and compare conditional work curves."""
import csv
from fractions import Fraction as F
from hashlib import sha256
import json
from math import comb, log2
from pathlib import Path
from tape import P, pin, root

out = Path("bench/akita-opening-chain/results/qwen3-4b/soundness")
t = json.loads((out/"tape.json").read_bytes())
c = json.loads((out/"channel.json").read_bytes())
sha = lambda p: sha256(p.read_bytes()).hexdigest()
assert pin.hex()==c["pin"]==t["pin"]
assert t["source_sha256"]=={p.relative_to(root).as_posix():sha(p) for p in (root/"src").rglob("*.rs")}
assert sha(Path("qwen3-proof/native/joint.catalog"))==c["catalog"]
assert sha(out/"joint.csv")==c["schedule"]
with (out/"joint.csv").open(newline="") as f:
    rows = list(csv.DictReader(f))
checks = [r for r in rows if r["outputs"]]
count = sum(int(r["bits"])>=2 for r in checks)
squeezes = sum(1+int(r["outputs"]) for r in checks)
assert sum(int(r["multiplicity"]) for r in rows)==c["all_entries"]==2034
assert (len(rows),len(checks),count,squeezes)==(439,421,400,844)
assert all(r["work"]==len(checks) and r["squeezes"]==squeezes for r in c["frames"])
body = t["total_after_lead"]
assert body["bytes"]==16*body["fields"]+256+32==123744
calls = 1+body["steps"]+body["bulk"]+body["guard"]
assert all(r["requests"]==calls for a in t["reports"].values() for r in a["lanes"])

Q = P*P
W = 2**64
reserve = 16384
rate = 232
# Polynomial degrees or projection dimensions, in order of the outer tape.
product = lambda lo,n: 1+sum(2*i for i in range(lo,lo+n))
fraction = lambda n: 2+sum(2*i+1+(i==n-1) for i in range(1,n))
costs = dict(bits24=[2**31], words30=[product(1,29)]*2, count16=[product(6,16)+5],
    count20=[product(6,20)+5], ranges=[1], prefix=[19+29*2+1], screen=[5+22*2+1],
    lookup=[2+3], hist22=[971571199], column=[1+18*2], fraction28=[fraction(28)]*3,
    fraction27=[fraction(27)], fraction25=[fraction(25)], lookup_end=[1],
    moments=[2+2+28*2+1], matrix=[27+20+1+42+1], rows=[18+51+1], trace=[60], high=[8], binding=[])
assert list(costs)==list(t["after_lead"])
ranges = costs["words30"]+costs["count16"]+costs["count20"]
lookup = costs["fraction28"]+costs["fraction27"]+costs["fraction25"]
guard = {k: (costs[k][0]+2**i-1)//2**i for k,i in [("bits24",24),("hist22",22)]}
assert guard=={"bits24":128,"hist22":rate}
all_trees = sum(ranges+lookup)
first = max(ranges)+max(lookup)
early,late = (costs[k][0] for k in guard)
plain = sum(sum(x) for x in costs.values())-all_trees-early-late
assert (plain,all_trees,first)==(462,6522,1657)
def bits(x):
    return f"{log2(x.denominator)-log2(x.numerator):.9f}"
def shape(change):
    # Change only the range block and final row block (F6370).
    num = plain+15*change
    app = early+late+first+num
    debit = sum(guard.values())+all_trees+num
    logical = calls+7*change
    finish = 2*(1026+logical+squeezes)
    assert finish<=reserve and app==3119056966+15*change and debit==7344+15*change
    return dict(elements=body["elements"]+47*change,outer_calls=logical,pair_allowance_used=finish,
        plain=num,completion=debit,application=app,ideal_single_bits=bits(F(app,Q)),
        ideal_chronological_pair_bits=bits(F(app,Q)**2))
single = lambda w: F(rate*w,Q)+F(1,2**153)
pair = lambda w: F(rate**2*comb(w+reserve,2),Q**2)
def compare(s):
    def cap(f):
        return min((F(w,2**s)-f(w))*Q//w for w in (1,2**s))
    a = cap(single)
    b = cap(lambda w:F(rate**2*(w+reserve)**2,2*Q**2))
    return dict(residual=s-64,common_single=a,common_pair=b)
def at(f):
    def crosses(p):
        lo,hi = 0,Q
        while hi-lo>1:
            mid=(hi+lo)//2
            if f(mid)>=p:
                hi=mid
            else:
                lo=mid
        assert f(lo)<p<=f(hi)
        return dict(at=hi,log2=f"{log2(hi):.9f}")
    return dict(residual_at_2_64=bits(f(W)),half=crosses(F(1,2)),one=crosses(1))
result = dict(field_order=Q,work=W,verifier_reserve=reserve,work_checks=len(checks),
    eligible=count,extension_fields=body["fields"],bytes_after_lead=body["bytes"],
    head_ledger=costs,first_disputes=first,all_trees=all_trees,guard_ceilings=guard,
    head=shape(0),separate_proposal=shape(1),without_common=dict(single=at(single),pair=at(pair)),
    sufficient_comparisons={s:compare(s) for s in (100,120,121)})
print(json.dumps(result,indent=2))
