"""Price typed PCS sites and the conditional application budgets, keeping hypotheticals explicit."""
from collections import Counter, defaultdict
import csv
from fractions import Fraction
import lzma
from math import log2
from pathlib import Path
import sys

root,out = map(Path,sys.argv[1:])
out.mkdir(exist_ok=True,parents=True)
q = (2**64-59)**2
guard = root/'guard-budget'
opt = root/'score-options'
def read(base,name):
    with (base/(name+'.csv')).open() as f:
        return list(csv.DictReader(f))

pcs = next(r for r in read(guard,'pcs') if r['case']=='p1001')
pcs_mean = int(pcs['field_mean_trials'])+int(pcs['fold_mean_trials'])
pcs_sum = Fraction(int(pcs['units128_num']),int(pcs['units128_den'])<<128)
with lzma.open(guard/'plan.csv.xz','rt') as f:
    price = [r for r in csv.DictReader(f) if r['case']=='p1001' and int(r['loss'])]
pcs_cap = max(Fraction(int(r['loss']),(q if r['type']=='ProofOfWork' else 1<<int(r['set_bits']))<<int(r['work_bits'])) for r in price)
with lzma.open(opt/'contexts.csv.xz','rt') as f:
    ctx=[x for x in csv.DictReader(f) if x['policy']=='all120' and x['case']=='p1001' and x['kind']=='4']
assert len(ctx)==4530
extra = {(int(r['stage']),int(r['round'])):int(r['extra']) for r in read(root/'bin-checkpoint','coordinates') if r['case']=='p1001'}
assert len(extra)==140
classes={}
def add(key,role,d):
    assert key not in classes
    classes[key]=role,d

qa = 'qa-products'
for level in read(root/'tree-ledger/joint','levels'):
    if level['case']!='p1001' or level['scheme']!='scoresall':
        continue
    base,k,n,h,t,c=[int(level[a]) for a in ('first','start','end','join_units','final_fold_units','child_link_units')]
    file=level['file']
    flag=int(level['kind']=='fraction')
    if h:
        add((file,base,1),'roots',h)
    if c:
        add((file,base+32,0),'child batch',1)
    for i in range(k,n):
        if flag:
            add((file,base+1+i,0),'raw projection',1)
        for j in range(i):
            add((file,base+1+i,j+flag),'tree quadratic',2)
    add((file,base+n,n+flag),'last interpolation',t)
    if base in (14700,13800):
        add((file,base+30,1),'cut reset',0)
assert sum(r[1] for r in classes.values())==8170
for score in read(root/'tree-ledger/joint','scores'):
    if score['case']!='p1001' or score['scheme']!='scoresall':
        continue
    a,low,high = [int(score[s]) for s in ('stage','low','high')]
    for i in range(low):
        add((qa,a,i+1),'low score',2)
    for i in range(high):
        add((qa,a+1,i),'high score',2)
    add((qa,a+1,51),'score mixer',1)
assert sum(r[1] for r in classes.values())==8170+237
for j in range(10):
    add((qa,15030+32*j,0),'range mixer',1)

records=[]
count=Counter()
layout=defaultdict(list)
for i,r in enumerate(ctx):
    part,s,j,n = r['file'],int(r['stage']),int(r['round']),int(r['ext'])
    prior = 0
    if (part,s,j)==(qa,0,1):
        assert n==6
        role,loss = 'early',254803968
    elif (part,s,j)==(qa,12500,2):
        assert n==1 and ctx[i+1]['stage']=='12500' and ctx[i+1]['round']=='3'
        role,loss = 'late',234946560
    elif (part,s,j)==(qa,12500,3):
        role,loss = 'paired pole',0
    elif (part,s,j) in classes:
        role,loss=classes.pop((part,s,j))
        if part==qa:
            prior = extra.pop((s,j),0)
        assert 0<=prior<=1
    else:
        # Sensitivity assumptions only. Neither arity nor claim count proves a degree bound.
        role,loss='assumed',max(n,32)
    records.append([i,part,s,j,n,role,loss,prior])
    count[role]+=1
    layout[role].append(loss+prior)
assert not classes and not extra,(classes,extra)
print('roles',dict(count))
print('unproved',sum(layout['assumed']),max(layout['assumed']))

def bits(x):
    return round(log2(x.denominator)-log2(x.numerator),6)

def work(d,t):
    g=0
    while (d<<t) > (q<<g):
        g+=1
    return g

def histogram(counts, t):
    w = Counter()
    for d,n in counts.items():
        w[work(d,t)] += n
    return w

def cost(counts,t):
    mean=cap=active=0
    total = maximum = Fraction(0)
    for d,n in counts.items():
        g=work(d,t)
        if g:
            mean+=n<<g
            cap+=n*((g+13)//7)
            active+=n
        a=Fraction(d,q<<g)
        total+=a*n
        maximum=max(maximum,a)
    return mean,cap,active,total,maximum

def scenario(pop,t,add):
    mean,cap,active,total,maximum = cost(pop,t)
    if add:
        mean+=pcs_mean
        total+=pcs_sum
        maximum=max(maximum,pcs_cap)
    # Conservative conversion sensitivity for each extra address and each possible replay message.
    replay = len(ctx) + (int(pcs['field_draws']) if add else 0)
    codec=Fraction(1,1<<160)
    fixed=total+replay*codec
    rho=maximum+codec
    limit=max(-1,(Fraction(1,2**100)-fixed)//rho)
    return [mean,cap,active,bits(maximum),bits(fixed),bits(fixed+2**20*rho),bits(fixed+2**24*rho),
            bits(fixed+2**28*rho),bits(fixed+mean*rho),limit]

rows=[]
distribution=[]
for reserve in (32,128):
    other=Counter(max(n,reserve) if r=='assumed' else d+e
                  for _,_,s,j,n,r,d,e in records if r not in ('early','late','paired pole'))
    for t in [100,104,108,112,114,116,118,120,121,122,123,124,125,126,127,128]:
        w=histogram(other,t)
        for g,num in sorted(w.items()):
            distribution.append([reserve,t,g,num,num<<g if g else 0])
        for name,early,late in [('joint',254803968,234946560),('half degrees only',127401984,117506048)]:
            pair = Counter([early,late])
            part=cost(pair,t)
            o=cost(other,t)
            g,w = work(early,t),work(late,t)
            # A fixed two-guard implementation leaves all other sites unprotected.
            for policy in ('shifts','priced'):
                if policy=='priced':
                    model=scenario(pair+other,t,True)
                else:
                    # At 100 every non-comparison loss is unguarded. Recompute with their raw contributions.
                    m=part[0]+pcs_mean
                    c=Fraction(1,2**160)
                    fixed=part[3]+cost(other,100)[3]+pcs_sum+(len(ctx)+int(pcs['field_draws']))*c
                    rate=max(part[4],cost(other,100)[4],pcs_cap)
                    model=[m,part[1],part[2],bits(rate),bits(fixed),
                           *[bits(fixed+h*(rate+c)) for h in (2**20,2**24,2**28,m)],
                           max(-1,(Fraction(1,2**100)-fixed)//(rate+c))]
                rows.append([name,reserve,t,policy,g,w,part[0],o[0] if policy=='priced' else 0,*model])

for file,fields,items in [
    ('application','index part stage round elements category loss extra',records),
    ('work','reserve target bits other_sites extra_mean_trials',distribution),
    ('rates','profile reserve target policy early_bits late_bits comparison_trials other_trials '
             'total_trials application_cap_B application_guards fresh_bits replay_bits H20_bits H24_bits H28_bits '
             'mean_trial_allowance_bits Hmax100',rows)]:
    with (out/(file+'.csv')).open('x') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(fields.split())
        assert all(len(row)==len(fields.split()) for row in items)
        w.writerows(items)
