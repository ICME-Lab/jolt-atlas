"""Reconcile the public reader's challenge runs with individual nonce offsets."""
from collections import Counter,defaultdict
from fractions import Fraction
from math import log2
from pathlib import Path
import csv,lzma,sys

q=(2**64-59)**2
codec=Fraction(1,1<<160)
paths={'twin':'two-point-request','direct':'direct-bins'}
def get(file):
    with (lzma.open(file,'rt') if file.suffix=='.xz' else file.open()) as f:
        return list(csv.DictReader(f))
def save(file,rows):
    with (lzma.open(file,'wt',preset=3) if file.suffix=='.xz' else file.open('w')) as f:
        w=csv.DictWriter(f,rows[0].keys(),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
def cost(d,t):
    return ((d<<t)//q).bit_length()
def capture(trials,folder):
    dest=folder/(trials.parent.parent.name+'.csv.xz')
    records=[]
    for d in sorted(trials.iterdir()):
        if not (d/'events').is_file():continue
        for line in (d/'events').read_text().splitlines():
            if line.startswith(('guard,','context,')):records.append(d.name+','+line+'\n')
    with lzma.open(dest,'wt',preset=3) as f:f.writelines(records)
    print(dest,len(records))

def unpack(src,case,plan,nonce):
    offsets=Counter()
    pending=None
    data=[]
    start=True
    for line in src:
        kind,p,*fields=line.split(',')
        if kind=='guard':
            off,b,n=map(int,fields)
            assert b>0 and n>0 and pending is None and off==offsets[p]
            pending=off,b,n
            offsets[p]+=n
            continue
        s,j,typ,atoms,size,squeezed,ne=map(int,fields)
        if typ in (1,3):
            assert size>0 and pending is None
            if typ==3:offsets[p]+=size
            start=True
            continue
        assert typ==4
        i=len(data)
        r=plan[i]
        assert (p,s,j,squeezed,ne)==(r['part'],*(int(r[k]) for k in ('stage','round','squeezed_B','elements')))
        b=int(r['bits'])
        assert b==cost(int(r['loss']),int(case.rsplit('-',1)[1]))
        if b:
            g=nonce[i]
            assert g['part']==p and pending==tuple(int(g[k]) for k in ('offset','bits','wire_B'))
        else:assert pending is None and i not in nonce
        data.append((p,s,j,ne,int(r['loss']),b,start,squeezed))
        start=False
        pending=None
    assert pending is None and len(plan)==len(data)
    assert sum(b>0 for _,_,_,_,_,b,_,_ in data)==len(nonce)
    return data

def blocks(data,policy):
    v=[]
    for d in data:
        if d[6] or (d[5] and policy=='recorded') or policy=='calls':v.append([])
        v[-1].append(d)
    return v

def price(v,selected):
    if not selected:return sum(r[4] for r in v)
    ids=[r[1:4] for r in v]
    if len(v)==4 and ids[0]==(4,11,1):
        assert ids==[(4,11,1),(0,2,10),(0,3,24),(0,4,21)]
        return 31
    if len(v)==30:
        assert ids==[(9200,5,4),(8100,0,1)]+[(8100,i,2) for i in range(1,29)]
        return 1
    if len(v)==61:
        assert ids[:2] in [[(3121,21,1),(3030,0,39)]]
        assert ids[2:]==[(3000,0,1)]+[(3000,i,4) for i in range(1,58)]+[(3020,0,18)]
        return 13
    # Partially split groups retain the full additive prices in this model.
    return sum(r[4] for r in v)

def measure(case,t,layout,selected,chunks,pcs):
    pairs=Counter()
    for v in chunks:
        d=price(v,selected)
        b=cost(d,t) if layout=='replanned' else v[0][5]
        pairs[d,b,len(v)]+=1
    fixed=Fraction(int(pcs['units128_num']),int(pcs['units128_den'])<<128)
    fixed+=int(pcs['field_draws'])*codec
    peak=Fraction(1,1<<128)+codec
    expected=guards=over=0
    for (d,b,n),mult in pairs.items():
        p=Fraction(d,q<<b)
        fixed+=mult*(p+n*codec)
        peak=max(peak,p+n*codec)
        if b:
            expected+=mult<<b
            guards+=mult
        if p>Fraction(1,1<<t):over+=mult
    work=expected+int(pcs['field_mean_trials'])+int(pcs['fold_mean_trials'])
    def bits(extra):return round(-log2(fixed+extra*peak),7)
    return dict(case=case,level=t,layout=layout,bound='selected' if selected else 'sum',
        responses=len(chunks),longest=max(map(len,chunks)),over_target_before_codec=over,
        application_guards=guards,application_trials=expected,including_pcs=work,
        max_units128=round(float(peak*(1<<128)),10),fixed_bits=bits(0),mean_bits=bits(work),
        at_20=bits(1<<20),at_24=bits(1<<24),at_28=bits(1<<28),
        queries_at_100=max(-1,(Fraction(1,1<<100)-fixed)//peak))

def main(root,out,areas):
    out.mkdir(exist_ok=True,parents=True)
    for d in areas:capture(d,out)
    ledger,spans,plans=[],[],[]
    for kind,folder in paths.items():
        evidence=out/(folder+'.csv.xz')
        if not evidence.exists():continue
        p=root/folder
        schedule=defaultdict(list)
        receipts=defaultdict(dict)
        records=defaultdict(list)
        for r in get(p/'schedule.csv.xz'):schedule[r['case']].append(r)
        for r in get(p/'nonces.csv.xz'):receipts[r['case']][int(r['index'])]=r
        charges={r['case']:r for r in get(p/'pcs.csv')}
        old={(r['case'],int(r['target'])):r for r in get(p/'rates.csv')}
        with lzma.open(evidence,'rt') as f:
            for line in f:
                case,r=line.strip().split(',',1)
                records[case].append(r)
        assert set(records)==set(schedule)==set(charges)
        template=None
        for case in sorted(records):
            t=int(case.rsplit('-',1)[1])
            data=unpack(records[case],case,schedule[case],receipts[case])
            if 'gt-' not in case:
                normalized=[x[:5]+x[6:] for x in data]
                if template is None:template=normalized
                assert template==normalized
            for layout in ('calls','recorded','replanned'):
                chunks=blocks(data,layout)
                for select in ([False] if layout=='calls' else [False,True]):
                    r=measure(case,t,layout,select,chunks,charges[case])
                    if layout=='calls':
                        assert r['queries_at_100']==int(old[case,t]['queries_at_100'])
                        assert not r['over_target_before_codec']
                    if layout=='replanned':assert not r['over_target_before_codec']
                    ledger.append(r)
                if layout=='calls':continue
                index=0
                for v in chunks:
                    a=v[0]
                    if layout=='recorded' and len(v)>1:
                        spans.append(dict(case=case,index=index,part=a[0],stage=a[1],round=a[2],
                            last_stage=v[-1][1],last_round=v[-1][2],calls=len(v),
                            elements=sum(r[3] for r in v),squeezed_B=sum(r[7] for r in v),
                            preceding_bits=a[5],additive=price(v,False),selected=price(v,True)))
                    if layout=='replanned' and case==f'w1g1-{kind}-120':
                        plans.append(dict(case=case,index=index,part=a[0],stage=a[1],round=a[2],
                            calls=len(v),elements=sum(r[3] for r in v),additive=price(v,False),selected=price(v,True)))
                    index+=len(v)
                assert index==len(data)
    save(out/'rates.csv',ledger)
    save(out/'nontrivial.csv',spans)
    save(out/'plan.csv.xz',plans)
    for r in ledger:
        if 'gt-' not in r['case'] and r['level'] in (120,124,128):
            print(r['case'],r['layout'],r['bound'],r['responses'],r['application_trials'],
                  r['over_target_before_codec'],r['at_24'],r['queries_at_100'])

if __name__=='__main__':
    main(Path(sys.argv[1]),Path(sys.argv[2]),[Path(a).resolve() for a in sys.argv[3:]])
