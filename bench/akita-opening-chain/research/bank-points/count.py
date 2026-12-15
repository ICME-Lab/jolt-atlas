"""I0229. Cost each opening point from the actual bank geometry, without materializing any weights."""
from pathlib import Path
from collections import Counter
import csv, hashlib, subprocess, sys
program, root = map(Path,sys.argv[1:])
out=root/"bank-points"
out.mkdir(exist_ok=True)
folder=program.parent/("bank-"+hashlib.sha256(program.read_bytes()).hexdigest())
folder.mkdir(exist_ok=True)
def save(name,cols,rows):
    with (out/(name+".csv")).open("w",newline="") as f:
        w=csv.writer(f,lineterminator="\n")
        w.writerow(cols.split())
        w.writerows(rows)

def bits(n):
    return [i for i in reversed(range(n.bit_length())) if n>>i&1]

def geometry(down):
    # log2 heights of each member. Use separate gate and up tags and separate vocabulary pieces.
    head=[13]*24+bits(202048-24*8192)
    return dict(qkv=(48*5120,[12,10,10,10]),att_out=(48*5120,[12,10]),
                dense_gu=(24*5120,[13]*4),dense_down=(24*16384,down),
                shared_gu_router=(24*5120,[13,13,7]),shared_down=(24*8192,down),
                routed_gu=(24*128*5120,[13,13]),routed_down=(24*128*8192,down),
                head=(5120,head))

rows,points,runs=[],[],{}
wanted=set()
for kind,down in [("split",[12,10]),("equal",[10]*5)]:
    banks=geometry(down)
    clients=sum(n for n,_ in banks.values())
    members=sum(n*len(a) for n,a in banks.values())
    assert clients==42226688
    assert sum(n*sum(1<<h for h in a) for n,a in banks.values())==399676866560
    for name,(n,a) in banks.items():
        for h,count in sorted(Counter(a).items()):
            rows.append((kind,name,n,h,count,n*count,n*count<<h))
    for cap in [30,31,32,33,34,36,38,28]:
        group=Counter()
        for name,(n,a) in banks.items():
            for q in bits(n):
                for h in a:
                    p=min(cap-h,q)
                    group[h,p]+=1<<(q-p)
        assert sum(m<<(h+p) for (h,p),m in group.items())==399676866560
        for (h,p),m in sorted(group.items()):
            points.append((kind,cap,h,p,m,m<<(h+p)))
        for limit in [0,64]:
            plan=Counter()
            for (h,p),m in group.items():
                k,t=divmod(m,limit or m)
                plan[h,p,limit or m]+=k
                if t:
                    plan[h,p,t]+=1
            runs[kind,cap,limit]=(plan,clients,members)
            wanted.update((h+p,m) for h,p,m in plan)
save("banks","down bank inputs log_height pieces projections coefficients",rows)
save("points","down cap log_height log_columns polynomials coefficients",points)
fields="n m D P B W inner A partials z e t first recursion setup commitment_B payload_B catalog_B S inner_bits t_digits e_digits z_digits ones twos outer_bits".split()
data={}
refused=[]
print("catalogs",len(wanted),flush=True)
for i,(n,m) in enumerate(sorted(wanted,key=lambda x:(x[0]!=30,-x[0],-x[1]))):
    f=folder/f"{n}-{m}.csv"
    if f.exists():
        line=f.read_text()
    else:
        try:
            res=subprocess.run([program,str(n),str(m),"bank"],capture_output=True,text=True,timeout=90)
        except subprocess.TimeoutExpired:
            refused.append((n,m,"local 90 s cutoff"))
            continue
        if res.returncode:
            refused.append((n,m," ".join(res.stderr.split())[:500]))
            continue
        line=res.stdout
    r=list(map(int,line.strip().split(",")))
    assert (n,m)==tuple(r[:2]) and len(r)==len(fields)
    d=dict(zip(fields,r))
    assert d['W']==(2*d['S'] or d['D']) and d['D']*d['P']*d['B']==1<<n
    assert d['partials']==m*d['B']*(d['S'] or d['D'])
    assert d['first']>=d['z']+d['e']+d['t']
    data[n,m]=d
    f.with_suffix(".tmp").write_text(line)
    f.with_suffix(".tmp").replace(f)
    print(i+1,len(wanted),n,m,d['first'],d['S'],flush=True)
save("catalogs"," ".join(fields),[v.values() for _,v in sorted(data.items())])
save("unavailable","n m reason",refused)
results,details=[],[]
for cfg,(plan,clients,members) in runs.items():
    rec=Counter()
    if any((h+p,m) not in data for h,p,m in plan):
        continue
    for (h,p,m),k in sorted(plan.items()):
        d=data[h+p,m]
        for name in "first recursion setup commitment_B payload_B catalog_B partials z e t".split():
            rec[name]+=k*d[name]
        pre=d['D']*d['P']//(d['S'] or d['D'])
        assert pre>0 and pre&(pre-1)==0
        cut=pre.bit_length()-1-h
        # A precomputed inner image stores full residues, before balanced decomposition.
        hint=m*d['B']*d['D']*d['A']
        coeff=d['D']*d['P']*d['inner']
        assert hint*d['t_digits']==d['t'] and coeff*d['z_digits']==d['z']
        rec.update(dict(roots=k,terminals=k*m,early=k*(cut<0),trace=k*(d['S']==0),
                        multi_digit=k*(d['inner']>1),hints=k*hint,response=k*coeff,
                        terms=k*(m<<(h+p))*d['inner']*(d['ones']+d['twos'])))
        for name,v in [('max_first',d['first']),('max_setup',d['setup']),('max_response',coeff)]:
            rec[name]=max(rec[name],v)
        details.append((*cfg,h,p,m,k,cut,hint,coeff,d['first'],d['recursion']))
    names="roots terminals first recursion max_first partials early trace multi_digit hints response max_response terms z e t setup max_setup commitment_B payload_B catalog_B"
    results.append((*cfg,16*24*clients,16*clients,16*members,*(rec[n] for n in names.split())))
save("roots","down cap max_width log_height log_columns width copies column_cut hints response first recursion",details)
save("summary","down cap max_width clients_B mixed_B unmixed_B "+names,results)
print("plans",len(results),"refusals",len(refused),flush=True)
