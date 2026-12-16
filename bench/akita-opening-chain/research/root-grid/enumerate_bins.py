"""Enumerate the nonempty inverse-root bins and audit every adjacent boundary."""
import csv
from pathlib import Path
import sys
import numpy as np
out = Path(sys.argv[1])
B = 1<<16
top = 1+(B-1)*32768
rows = []
for u in range(11):
    K = 1<<u
    start = B//K
    tab = []
    c = np.arange(B//2,dtype=np.int64)
    for j in range(15):
        m = 1<<j
        q = 2*m-1
        M = B+(2*c+1)*q
        P = np.maximum(1+(B-1)*m-(m==1),M-2*q)
        lo,hi = P//K+1,M//K+1
        ids = np.flatnonzero(lo<hi)
        a,b = lo[ids],hi[ids]
        assert a[0]==start and np.array_equal(b[:-1],a[1:])
        start = b[-1]
        r,d = M[ids]%K,b-a
        assert np.all((d>=1)&(d<=65534)&(b*K==M[ids]+K-r))
        assert np.all(a*K==M[ids]+K-r-K*d)
        assert np.all((M[ids]-B+2*ids+1)*(B//(2*m))==B*(2*ids+1))
        # At both ends replay the same grid as integer inference.
        for h in (a,b-1):
            z = K*h
            assert ((z>=B)&(z<=1+2*m*(B-1))).all()
            assert m==1 or (z>1+m*(B-1)).all()
            assert ((z-B+q-1)//(2*q)==ids).all()
            delta = M[ids]-z
            assert ((delta>=0)&(delta<2*q)&((B-1)*delta<4*z)).all()
        length = b*b-a*a
        assert ((length>0)&(length<1<<(32 if u>=8 else 48))).all()
        tab.append(dict(u=u,j=j,total=len(a),min_root=int(a[0]),max_root=int(b[-1]-1),
                        max_D=int(d.max()),r_count=len(np.unique(r)),max_width=int(length.max()),
                        max_slack_bits=int(length.max()-1).bit_length()))
    assert start==1+top//K and sum(r["max_root"]+1-r["min_root"] for r in tab)==start-B//K
    rows.extend(tab)
    print(u,sum(r["total"] for r in tab),max(r["max_width"] for r in tab),
          max(r["max_slack_bits"] for r in tab))
with (out/"bins.csv").open("w",newline="") as f:
    writer = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
