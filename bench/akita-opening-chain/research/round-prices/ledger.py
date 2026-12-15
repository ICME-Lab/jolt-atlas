"""Join fallback rows with their actual neighbors, source roles and degrees."""
from collections import Counter, defaultdict
from fractions import Fraction
from math import log2
from pathlib import Path
import csv, lzma, sys
from charges import classify

root,out=map(Path,sys.argv[1:])
out.mkdir(exist_ok=True)
def save(name,fields,rows):
    with (out/(name+'.csv')).open('w') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(fields.split())
        w.writerows(rows)

with (root/'guard-budget/application.csv').open() as f:
    sites=list(csv.DictReader(f))
with lzma.open(root/'score-options/contexts.csv.xz','rt') as f:
    contexts=[r for r in csv.DictReader(f) if r['policy']=='all120' and r['case']=='p1001']
old=None
j=0
rows=[]
for e in contexts:
    if e['kind']=='4':
        r=sites[j]
        j+=1
        p=e['file']
        s,b,n=map(int,(e['stage'],e['round'],e['ext']))
        assert [r[k] for k in ['part','stage','round','elements']]==[p,str(s),str(b),str(n)]
        if r['category']=='assumed':
            assert int(r['loss'])==max(n,32) and r['extra']=='0'
            reason,d,side=classify(p,s,b,n)
            degree=0
            if reason.endswith(' round'):
                assert old['file']==p and old['kind']=='3' and n==1
                assert int(old['encoded_B'])==d*16 and int(old['atoms'])==d*2
                assert old['stage']==str(s) and old['round']==str(b)
                degree=d
            short={'input tags':6,'model tags':7,'slot tags':5,'time tags':6,'counter tags':13}.get(reason,d)
            rows.append([j-1,p,s,b,n,int(r['loss']),reason,degree,d,side,d+side,short+side])
    old=e
assert j==len(sites)==4530 and len(rows)==260
assert [v[3] for v in rows if v[2]==1]==list(range(18))+list(range(24,33))+list(range(18,24))
assert sum(r[7]>0 for r in rows)==156 and sum(r[7] for r in rows)==782
save('calls','index part stage round elements fallback role message_degree primary side independent tensor',rows)
group=defaultdict(list)
for r in rows: group[r[6]].append(r)
save('roles','role calls message_degree fallback primary side independent tensor',
    [[key,len(g)]+[sum(x[i] for x in g) for i in [7,5,8,9,10,11]] for key,g in group.items()])
q=(2**64-59)**2
priced=[]
for target in (100,116,120,124,125,126,127,128):
    for mode,i in [('fallback',5),('independent',10),('tensor',11)]:
        loss=Counter(r[i] for r in rows)
        bits={d:((d<<target)//q).bit_length() for d in loss}
        work=sum(n<<bits[d] for d,n in loss.items() if bits[d])
        guards=sum(n for d,n in loss.items() if bits[d])
        events=sum(Fraction(d*n,q<<bits[d]) for d,n in loss.items())
        priced.append([target,mode,sum(d*n for d,n in loss.items()),guards,work,
                       float(events*2**128),-log2(events)])
save('prices','target policy unguarded_units guards expected_trials units128 bits_for_these_calls',priced)
print(len(rows),'mapped,',len(group),'roles,',sum('reserve' in r[6] for r in rows),'reserves')
