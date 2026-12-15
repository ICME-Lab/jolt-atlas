"""Read Akita's typed plan and replay every transmitted nonce in the checked argument."""
from collections import Counter
import csv
from fractions import Fraction
from hashlib import sha256
import lzma
import math
from pathlib import Path
import sys

logs, archives, cover, out = map(Path, sys.argv[1:5])
out.mkdir(exist_ok=True,parents=True)
q = (2**64-59)**2
runs, groups, totals, events = [], [], [], []


def uleb(data,pos,width):
    value = 0
    for k in range(width):
        byte = data[pos+k]
        value |= (byte & 127) << (7*k)
        if byte < 128:
            assert not k or byte
            return value,k+1
    raise ValueError((pos,width))


def record(case):
    lines = (logs/(case+'.log')).read_text().splitlines()
    assert any(x.startswith('accepted ') for x in lines)
    wire = ((cover/'pmax' if case=='folded' else archives/case)/'public/state-opening').read_bytes()
    plan, = [list(map(int,l.split(',')[1:])) for l in lines if l.startswith('plan,')]
    nominal, queries, nbits, nbytes, size = plan
    assert nominal==128 and len(wire)==size
    group = [list(map(int,l.split(',')[1:])) for l in lines if l.startswith('group,')]
    assert [x[0] for x in group]==list(range(6))
    groups.extend([[case,*row] for row in group])
    schedule = [l.split(',')[1:] for l in lines if l.startswith('run,')]
    assert sum(int(x[4]) for x in schedule)==queries
    assert sum(int(x[4])*int(x[6]) for x in schedule)==nbits
    assert sum(int(x[8]) for x in schedule)==nbytes
    assert schedule[0][9].startswith('EvaluationBatch') and int(schedule[0][3])==sum(x[2] for x in group)
    ctx = [list(map(int,l.split(',')[1:])) for l in lines if l.startswith('pcs,')]
    events.extend([[case,*e] for e in ctx])
    offsets = []
    pos = 0
    payload = 0
    for j,e in enumerate(ctx):
        family,_,level,_,_,_,_,detail,kind,num,encoded,squeeze = e
        if kind in (2,3):
            if kind==2:
                assert encoded==4 and int.from_bytes(wire[pos:pos+4],'little')==ctx[j+1][10]
            pos += encoded
            payload += encoded
        elif kind in (5,7):
            assert num==1
            if kind==5:
                assert ctx[j+1]==[*e[:8],6,0,0,8]
            value,length = uleb(wire,pos,encoded)
            offsets.append((level,kind,detail,encoded,value,pos,length))
            pos+=length
        elif kind==6:
            assert ctx[j-1][8]==5
        else:
            assert kind in (1,4)
    assert pos==len(wire)
    cursor=0
    work = Counter()
    counts = Counter()
    contributions = []
    fold = {}
    coordinates = Counter()
    for idx,row in enumerate(schedule):
        n,kind,*other = row
        level,degree,mult,g,width,k,max_B = map(int,other[:-1])
        assert int(n)==idx
        counts[kind]+=1
        nonce,start,length = '','',0
        if kind=='FoldChallengeGroup':
            assert g==width==0 and mult>1
            coordinates[level]+=mult-1
        else:
            lev,tag,detail,encoded,nonce,start,length=offsets[cursor]
            cursor+=1
            assert mult==1 and level==lev and encoded==max_B==(width+6)//7 and nonce < 1<<width
            if kind=='FoldResponse':
                assert tag==7 and g==0 and detail==width==12
            else:
                assert tag==5 and detail==(g | width<<8) and width==g+7 and degree>0
                if kind=='FoldChallengeWork':
                    assert k>0
                    fold[level]=degree
                    order=1<<k
                else:
                    assert kind=='ProofOfWork' and k==0
                    order=q
                assert (order << (g-1)) < (degree<<128) <= order<<g
                contributions.append(Fraction(degree,order<<g))
                work[kind]+=1<<g
        runs.append([case,*row,start,nonce,length])
    assert cursor==len(offsets) and fold==coordinates
    assert counts['FoldResponse']==counts['FoldChallengeWork']==len(fold)
    assert sum(e[8]==4 for e in ctx)==counts['ProofOfWork']+counts['FoldChallengeGroup']
    assert sum(e[8]==5 for e in ctx)==len(contributions)
    assert max(contributions) <= Fraction(1,2**128)
    m=sum(contributions)*2**128
    b=math.prod(1+w for w in fold.values())
    print(case,size, size-payload,work.total(), 'one replay',round(float(m),3),'x 2^-128',b)
    totals.append([case,sha256(wire).hexdigest(),size,payload,size-payload,nbytes,queries,len(schedule),
                   sum(c[2] for c in group),counts['ProofOfWork'],counts['FoldResponse'],counts['FoldChallengeGroup'],
                   work['ProofOfWork'],work['FoldChallengeWork'],sum(fold.values()),b,
                   m.numerator,m.denominator,float(m),float(max(contributions)*2**128)])


for name in sys.argv[5:] or ('p54','p216','wiki00','p1024','p1001','pmax','folded'):
    record(name)
assert [r[1:11] for r in runs if r[0]=='pmax']==[r[1:11] for r in runs if r[0]=='folded']
for name,keys,rows in [
        ('pcs','case sha256 proof_B payload_B nonce_B cap_nonce_B expanded runs claims field_draws folds sparse_groups '
               'field_mean_trials fold_mean_trials pairs B_fold units128_num units128_den units128 worst128',totals),
        ('groups','case order variables claims',groups),
        ('plan','case index type level loss multiplicity work_bits width set_bits cap_B description offset nonce actual_B',runs),
        ('binding','case family invocation level stage round lane sub detail kind atoms encoded_B squeeze_B',events)]:
    with lzma.open(out/(name+'.csv.xz'),'xt',preset=3) if name in ('plan','binding') else (out/(name+'.csv')).open('x') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(keys.split())
        assert all(len(row)==len(keys.split()) for row in rows)
        w.writerows(rows)
