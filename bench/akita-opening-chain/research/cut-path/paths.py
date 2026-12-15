"""Locate the errors, score rounds and fresh additions in two ordered cuts."""
import csv
import lzma
from pathlib import Path
import sys

base, out = map(Path, sys.argv[1:3])
with lzma.open(base/'contexts.csv.xz','rt') as f:
    events = [(r['file'], *[int(r[k]) for k in ('stage','round','kind','ext','encoded_B')])
              for r in csv.DictReader(f) if (r['scheme'],r['case']) == ('scoresall','p1001')]
extra = {}
for item in sys.argv[3:]:
    name, path = item.split('=',1)
    alt = []
    for line in Path(path).read_text().splitlines():
        if line.startswith('context,'):
            _,part,stage,rnd,kind,_,encoded,_,ext = line.split(',')
            alt.append((part,*map(int,(stage,rnd,kind,ext,encoded))))
    assert alt
    extra[name] = alt


def extract(label, records):
    q = [r[1:] for r in records if r[0]=='qa-products']
    def index(stage, rnd, kind, ext, size=0):
        value = (stage,rnd,kind,ext,size)
        assert q.count(value)==1, (label,value)
        return q.index(value)
    data = []
    for fraction, upper, count in [(0,14730,10),(1,13830,7)]:
        start = index(upper,0,3,0,16*count*(2+2*fraction))
        edge = index(upper,1,4,1)
        assert edge == start+1
        previous = edge
        for i in range(count):
            base = (6100+256*i) if fraction else (15000+32*i)
            steps = [(j,r) for j,r in enumerate(q) if base<r[0]<=base+28]
            assert steps and previous < steps[0][0]
            low = steps[0][1][0]-base-1
            high = steps[-1][1][0]-base
            assert high-low == 5-fraction
            for d in range(low,high):
                values = [r[1:4] for _,r in steps if r[0]==base+d+1 and r[2]==4]
                expected = [(j,4,1) for j in range(d+fraction)]
                if d==high-1 or label not in ('direct','reduced','all120','folded120'):
                    expected.append((d+1+fraction,4,1))
                assert values == expected, (i,d,label)
            final = index(base+high,high+fraction,4,1)
            assert final == steps[-1][0]
            after = index(base+30+2*fraction,0,4,1+3*fraction)
            assert final < after
            scores = q[final+1:after]
            n = 0
            if scores:
                assert not fraction
                a = 20000+2*i
                assert scores[0]==(a,0,3,0,16)
                assert scores[-2:]==[(a+1,50,3,0,32),(a+1,51,4,2,0)]
                n = (len(scores)-3)//2
                assert n in (22,24)
                for j in range(n):
                    st, k = (a,j+1) if j<17 else (a+1,j-17)
                    assert scores[2*j+1:2*j+3] == [(st,k,3,0,32),(st,k,4,1,0)]
            rounds = (high-low)*(high+low+fraction-1)
            data.append([label, 'fraction' if fraction else 'scalar',i,base,low,high,edge,final,after,
                         rounds,n,count-i,rounds+2*n+count-i])
            previous = after
    assert [max(r[-1] for r in data if r[1]==s) for s in ('scalar','fraction')] == [296,191]
    return data


rows = extract('ordinary',events)
for label, records in extra.items():
    result = extract(label,records)
    assert [r[1:6]+r[9:] for r in rows[:17]] == [r[1:6]+r[9:] for r in result]
    rows.extend(result)
with out.open('x') as f:
    w = csv.writer(f,lineterminator='\n')
    w.writerow(('protocol cut index base low high shared_index last_fold_index final_mix_index '
                'descent_units score_rounds mixers selected_units').split())
    w.writerows(rows)
print(len(rows), 'ordered paths, matched with the reference')
