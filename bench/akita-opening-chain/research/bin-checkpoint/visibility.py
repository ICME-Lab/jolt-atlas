"""Reconstruct the slack coordinates from the I0195 reference replay and the block layout."""
import csv
from fractions import Fraction
import lzma
from pathlib import Path
import sys

source, gpu, out = map(Path,sys.argv[1:4])
out.mkdir(exist_ok=True,parents=True)
q = (2**64-59)**2
cost = {(int(v['target']),v['schedule']):v for v in csv.DictReader((gpu/'profiles.csv').open())}
with lzma.open(source/'contexts.csv.xz','rt') as f:
    events=[r for r in csv.DictReader(f) if r['scheme']=='scoresall' and r['file']=='qa-products']
levels = [r for r in csv.DictReader((source/'levels.csv').open()) if r['scheme']=='scoresall' and
          r['file']=='qa-products' and r['kind']=='scalar' and int(r['first'])>=15000]

def layout(t,blocks):
    # The three dyadic plane groups and the folded triangular gap rectangle.
    count = 28//blocks
    groups=[]
    for b in range(blocks):
        work=[(n,j,off) for j in range(count*b,count*(b+1))
              for off,n in [(0,128*128*t),(128,64*128*t),(192,8*128*t),(200,8*t*t)]]
        work.sort(key=lambda v:-v[0])
        remain=sum(c[0] for c in work)
        batch=[]
        while remain:
            size=1<<(min(remain,t*65536).bit_length()-1)
            remain-=size
            items=[]
            left=size
            while left:
                n,j,off=work.pop(0)
                assert left%n==0
                items.append((n,j,off))
                left-=n
            batch.append((size,items))
        assert not work
        groups.append(batch)
    for i,batch in enumerate(groups):
        for k,(size,_) in enumerate(batch):
            width=min(blocks,(131072*t)//size)
            if i%width==0:
                yield size*width, [c for b in groups[i:i+width] for c in b[k][1]]

def grind(d,b):
    w=0
    while (d<<b) > (q<<w):
        w+=1
    return w

def floor_bits(p):
    assert 0<p<1
    b=p.denominator.bit_length()-p.numerator.bit_length()
    return b-int((p.numerator<<b)>p.denominator)

sites=[]
charges=[]
rates=[]
for t,case,blocks in [(64,'p54',1),(256,'p216',1),(1024,'p1001',4)]:
    tape=[r for r in events if r['case']==case]
    sheet=[r for r in levels if r['case']==case]
    index={}
    for k,r in enumerate(tape):
        key=(int(r['stage']),int(r['round']),int(r['kind']))
        if r['kind']=='4':
            assert key not in index,key
        index[key]=k
    split=[(int(r['round']),int(r['kind']),int(r['encoded_B']),int(r['ext'])) for r in tape if r['stage']=='12500']
    assert split==[(0,3,256,0),(1,3,16,0),(2,4,0,1),(3,4,0,1)],split
    cut=index[12500,0,3]
    seen=[]
    uses={}
    for i,((size,items),level) in enumerate(zip(layout(t,blocks),sheet,strict=True)):
        depth=size.bit_length()-1
        base=15000+32*i
        assert 1<<depth==size and depth==int(level['end']) and base==int(level['first'])
        # A scalar tree inserts the last interpolation as bit 0.
        # All other coordinates are the preceding degree-two reductions.
        axes=[(base+depth,depth)]+[(base+depth,k) for k in range(depth-1)]
        mix=(base+30,0)
        start=0
        for n,j,off in items:
            assert start%n==0
            if off==128:
                assert n==64*128*t and n<=size
                seen.append(j)
                chosen=[*axes,mix]
                assert len(set(chosen))==depth+1 and depth<=27
                for k,(stage,rnd) in enumerate(chosen):
                    num=index[stage,rnd,4]
                    assert num<cut and tape[num]['ext']=='1'
                    role='column' if k<7 else 'mixer' if k==depth else 'address'
                    primary=1 if k in (0,depth) else 2
                    if num in uses:
                        assert uses[num][:4]==[stage,rnd,role,primary]
                    else:
                        uses[num]=[stage,rnd,role,primary,0]
                    uses[num][-1]+=1
                sites.append((case,t,j,i,start,n,depth,depth-7,base+depth,base+30))
            start+=n
        assert start==size
    assert sorted(seen)==list(range(28))
    for num,(stage,rnd,role,primary,layers) in sorted(uses.items()):
        charges.append((case,t,num,stage,rnd,role,layers,primary,1,primary+1))
    assert t*8*t*28 * 2**20 < 2**64-59
    a=28//blocks*(200*128*t+8*t*t)+12*1024*t
    r=57*4*1024*t
    h=2**{64:19,256:21,1024:24}[t]
    late=28*8*t*t+65536
    print(case,len(uses),'distinct shared draws',max(x[3] for x in uses.values())+1,'primary plus visibility')
    for target in (100,104,108,112,116,120,124,128):
        for mode,losses in [('joint',[max(a,r,h),late]),('split',[a,r,h,late])]:
            w=[grind(d,target) for d in losses]
            name=cost[target,mode]
            work=sum(1<<g for g in w if g)
            if t==1024:
                assert work==int(name['ideal_mean_trials'])
            price=[Fraction(d,q*(1<<g)) for d,g in zip(losses,w)]
            worst=max(price)
            # One verifier completion of each guarded comparison plus H queried addresses.
            one=sum(price)
            hmax=(Fraction(1,2**100)-one)//worst
            joint_weight=Fraction(0)
            extra=0
            for _,_,_,primary,_ in uses.values():
                g=grind(primary+1,target)
                joint_weight+=Fraction(primary+1,q*(1<<g))
                extra+=(1<<g) if g else 0
            rates.append([case,t,target,mode,' '.join(map(str,losses)),' '.join(map(str,w)),work,
                          name['device_median_us'] if t==1024 else '',name['p90_us'] if t==1024 else '',
                          floor_bits(worst),floor_bits(one),max(-1,hmax),
                          floor_bits(one+2**16*worst),floor_bits(one+2**20*worst),
                          len(uses),extra,floor_bits(one+joint_weight)])
for dst,head,rows in [
    ('layout','case T layer tree start length bits address_bits final_stage mixer_stage',sites),
    ('coordinates','case T index stage round role layers primary_assumed extra combined',charges),
    ('rates','case T target mode degrees work_bits mean_candidates H100_median_us H100_p90_us '
     'one_query_bits guarded_completion_bits max_queries_at_100 guarded_2pow16_bits guarded_2pow20_bits '
     'visibility_draws shared_total_candidates guarded_and_shared_completion_bits',rates)]:
    with (out/(dst+'.csv')).open('x') as stream:
        w=csv.writer(stream,lineterminator='\n')
        w.writerow(head.split())
        w.writerows(rows)
