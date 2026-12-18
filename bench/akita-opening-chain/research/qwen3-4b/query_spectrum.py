"""Read and public count bounds after merging the low d multiplicity bits."""
import csv
from pathlib import Path

data=Path(__file__).resolve().parents[2]/'results/qwen3-4b/run117'
batches=list(csv.DictReader((data/'batches.csv').open()))
results=[]
for row in csv.DictReader((data/'cost.csv').open()):
    u,n=int(row['mass']),int(row['n'])
    part=[x for x in batches if int(x['n'])==n and int(x['mass'])==u]
    m,r,c=[int(row[k]) for k in ['records','runs','chunks']]
    for cutoff in range(n.bit_length()-1):
        lo=hi=counts=bits=0
        for x in part:
            w=int(x['width'])
            cap=int(x['dense'])
            l=w.bit_length()-1
            d=min(cutoff,l)
            a=[int(x['c'+str(j)]) for j in range(l+1)]
            # Length w has only its top bit, so this class is disjoint.
            full=int(x['runs'])-a[-1]
            h=sum(a[d:-1])
            left=max(max(a[:d],default=0),full-h)
            right=min(full,sum(a[:d]))
            assert 0<=left<=right
            lo+=left+h+a[-1]
            hi+=right+h+a[-1]
            counts+=(1<<d)-1+l+1-d
            # Cap is a power of two. Sum the digit counts of all lengths
            # from 1 through 2^d-1 by bins of constant ceil(log2(length)).
            bits+=sum((cap>>j).bit_length() for j in range(d,l+1))
            if d:
                bits+=cap.bit_length()
                for j in range(1,d+1):
                    bits+=((1<<(j-1))-int(j==d))*(cap>>j).bit_length()
        assert r<=lo<=hi<=c
        if cutoff==0:assert lo==hi==c and 4*counts==int(row['meta'])
        if cutoff==n.bit_length()-2:assert lo==hi==r
        results.append(dict(n=n,mass=u,low=cutoff,records=m,query_lo=lo,query_hi=hi,
            reads_lo=m+lo,reads_hi=m+hi,counts=counts,public_bytes=4*counts,
            packed_bytes=(bits+7)//8,read_fraction_lo=(m+lo)/(2*m),read_fraction_hi=(m+hi)/(2*m)))

for j in range(1,14):
    cap=1<<(2*j)
    for d in range(j+1):
        b=sum((cap//i).bit_length() for i in range(1,1<<d))
        assert b==((cap.bit_length() if d else 0)+sum(
            ((1<<(i-1))-int(i==d))*(cap>>i).bit_length() for i in range(1,d+1)))
with (data/'spectrum.csv').open('w') as f:
    w=csv.DictWriter(f,results[0],lineterminator='\n')
    w.writeheader()
    w.writerows(results)
