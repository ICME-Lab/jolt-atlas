"""Audit and archive the split p1001 packets, their schedules and measured rotations."""
from collections import Counter
from fractions import Fraction
from math import log2
from pathlib import Path
from hashlib import sha256
import csv, io, lzma, re, struct, subprocess, sys, tarfile, tempfile
from run import variants, settings, here

q=(2**64-59)**2
parts=['reduction','qa-products','products']
def save(out,name,rows,zip=False,columns=None):
    with lzma.open(out/(name+'.csv.xz'),'wt',preset=3) if zip else (out/(name+'.csv')).open('w') as stream:
        w=csv.DictWriter(stream,columns or rows[0].keys(),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)

def cost(d,t):
    return ((d<<t)//q).bit_length()

def calls(log):
    pattern=r'^(?:shift work (\w+)|extra work (\d+) (\d+)) (\d+) (\d+) (\d+)$'
    return [(g or f'{s}.{j}',int(d),int(b),int(ns)) for g,s,j,d,b,ns in re.findall(pattern,log,re.M)]

def trial(d):
    row,=csv.DictReader((d/'results/compare.csv').open())
    assert row.pop('case')=='p1001'
    return row

def inspect(build,d,v,t,receipts,events):
    case=f'{v}-{t}'
    raw=(d/'events').read_text()
    prover=(d/'p1001/infer.log').read_text()
    row=trial(d)
    packet=d/'p1001/public'
    blobs={f.name:f.read_bytes() for f in packet.iterdir()}
    assert len(blobs)==13
    for name,b in blobs.items():
        if name+'_sha256' in row: assert sha256(b).hexdigest()==row[name+'_sha256']
    assert sum(len(blobs[p]) for p in [*parts,'hints','bits','qa','state','state-opening'])==int(row['packet_B'])
    plans={p:list(struct.iter_unpack('<IIII',(build/'check/src'/(v+'-'+p+'.bin')).read_bytes())) for p in parts}
    used=Counter()
    pos=Counter()
    checked=calls(raw)
    proved=calls(prover)
    assert [x[:3] for x in checked]==[x[:3] for x in proved]
    pending=None
    expected=[]
    total=actual=mean=fields=squeeze=0
    charges=[]
    for line in raw.splitlines():
        a=line.split(',')
        if a[0]=='guard':
            p=a[1]
            at,b,size=map(int,a[2:])
            assert pending is None and pos[p]==at and 0<b<=57
            buf=blobs[p][at:at+size]
            assert len(buf)==size and buf[-1]<128 and (size==1 or buf[-1]) and all(x>=128 for x in buf[:-1])
            value=sum((x&127)<<(7*k) for k,x in enumerate(buf))
            assert value<1<<(b+7) and size<=(b+13)//7
            pending=p,at,b,size,value
            pos[p]+=size
        if a[0]!='context': continue
        p=a[1]
        s,j,kind,atoms,length,compressed,n=map(int,a[2:])
        if kind==3:
            pos[p]+=length
        if kind!=4:
            assert pending is None
            continue
        u,h,count,loss=plans[p][used[p]]
        assert (s,j,n)==(u,h,count)
        used[p]+=1
        fields+=n
        squeeze+=compressed
        b=cost(loss,t)
        label={('qa-products',0,1):'early',('qa-products',12500,2):'lookup'}.get((p,s,j))
        index=len(charges)
        charges.append(loss)
        events.append(dict(case=case,index=index,part=p,stage=s,round=j,elements=n,loss=loss,bits=b,squeezed_B=compressed))
        if label or b:
            expected.append((label or f'{s}.{j}',loss,b))
        if not b:
            assert pending is None
            continue
        assert pending and pending[0]==p and pending[2]==b
        _,start,b,size,val=pending
        pending=None
        m=len(expected)-1
        receipts.append(dict(case=case,index=index,part=p,site=expected[m][0],offset=start,
                             wire_B=size,bits=b,nonce=val,prover_ns=proved[m][3],reader_ns=checked[m][3]))
        mean+=1<<b
        total+=size
        actual+=val+1
    assert pending is None and expected==[x[:3] for x in checked],(case,expected[:3],checked[:3])
    for p in parts:
        assert used[p]==len(plans[p]) and pos[p]==len(blobs[p])
    terms=lambda expr: sum(map(int,re.findall(expr,prover,re.M)))
    return (dict(case=case,**row),dict(case=case,calls=len(charges),fields=fields,squeezed_B=squeeze,
        guards=sum(b!=0 for _,_,b in expected),wire_B=total,expected_trials=mean,real_trials=actual,
        work_ns=sum(x[3] for x in proved),reader_work_ns=sum(x[3] for x in checked),
        count_ns=terms(r'^count forest \d+ (\d+)$'),packet_B=int(row['packet_B']),
        pcs_B=len(blobs['state-opening']),application_ex_work_B=sum(len(blobs[p]) for p in parts)-total),
        charges,blobs)

def rates(case,t,charges,plan):
    prices=Counter(charges)
    unguarded=[Fraction(d,q<<cost(d,t)) for d in prices]
    pcs=Fraction(int(plan['units128_num']),int(plan['units128_den'])<<128)
    fixed=pcs+sum(x*n for x,n in zip(unguarded,prices.values()))
    codec=Fraction(1,1<<160)
    fixed+=codec*(len(charges)+int(plan['field_draws']))
    # Use the conservative cap 2^-128 on each PCS site.
    peak=max(*unguarded,Fraction(1,1<<128))+codec
    app=sum(n<<cost(d,t) for d,n in prices.items() if cost(d,t))
    m=app+int(plan['field_mean_trials'])+int(plan['fold_mean_trials'])
    def bits(h): return round(-log2(fixed+h*peak),5)
    return dict(case=case,target=t,application_guards=sum(n for d,n in prices.items() if cost(d,t)),
        application_trials=app,with_pcs_trials=m,fixed_bits=bits(0),mean_bits=bits(m),
        at_20=bits(1<<20),at_24=bits(1<<24),at_28=bits(1<<28),
        queries_at_100=max(-1,(Fraction(1,1<<100)-fixed)//peak))

def archive(out,manifest,data):
    save(out,'public',manifest)
    with tarfile.open(out/'public.tar.xz','w:xz',preset=4) as tar:
        for h,b in sorted(data.items()):
            f=tarfile.TarInfo(h)
            f.size=len(b)
            tar.addfile(f,io.BytesIO(b))

def replay(build,out):
    reader=build/'check/run'
    with tarfile.open(out/'public.tar.xz') as tar:
        data={m.name:tar.extractfile(m).read() for m in tar}
    assert all(sha256(b).hexdigest()==h for h,b in data.items())
    manifest=list(csv.DictReader((out/'public.csv').open()))
    checked=[]
    rejects=[]
    for case in dict.fromkeys(r['case'] for r in manifest):
        v,t=case.rsplit('-',1)
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)
            for r in manifest:
                if r['case']!=case: continue
                b=data[r['sha256']]
                assert len(b)==int(r['bytes']) and Path(r['file']).name==r['file']
                (p/r['file']).write_bytes(b)
            assert len(list(p.iterdir()))==13
            def check(change='',name=None,other=None,target=None):
                env=settings(other or v,target or t)
                if not change: env['AKITA_CHECK_ORDER']='1'
                if name:
                    f=p/name
                    keep=f.read_bytes()
                    f.write_bytes(keep[:-1] if change.startswith('short') else keep[:-1]+bytes([keep[-1]^1]))
                run=subprocess.run([reader,'verify','six','request'],cwd=p,env=env,
                                   capture_output=True,text=True)
                if name: f.write_bytes(keep)
                msg=run.stdout+run.stderr
                if not change:
                    assert run.returncode==0 and 'accepted 1001 greedy' in msg and 'rejected point, evaluation and order for each of 6 groups' in msg,(case,msg[-480:])
                    checked.append(dict(case=case,files=13,group_checks=18,accepted=1001))
                else:
                    assert run.returncode==1 and 'panicked' not in msg and 'accepted ' not in msg,(case,change,msg[-480:])
                    err=run.stderr.strip().splitlines()[-1]
                    assert err.startswith('Error:'),err
                    rejects.append(dict(case=case,change=change,result=err[:120]))
            check()
            if case in ['w2g1-120','w1g1-120','w2g4-dt-120','w4g4-gt-120','w4g4-dt-120','w4g4-dt-128','w4g28-dt-120']:
                for f in parts+['state-opening','state','state-20.akita']:
                    check('short '+f,f)
                check('changed answer','request')
                check('other layout',other='w1g1' if v!='w1g1' else 'w4g4-dt')
                check('other tag scheme',other=v.split('-')[0]+('-a' if v.endswith('t') else '-t'))
                check('other local target',target=124)
    save(out,'verified',checked)
    if rejects: save(out,'checks',rejects)
    print('archive',len(checked),'groups',18*len(checked),'changed cases',len(rejects))

def summarize(build,area,out,smoke=False):
    out.mkdir(exist_ok=True,parents=True)
    events,receipts,times,measured,manifest=[],[],[],[],[]
    assignments={}
    assets={}
    with tempfile.TemporaryDirectory() as tmp:
        folder=Path(tmp)
        work=folder/'logs'
        work.mkdir()
        for v,t in variants():
            case=f'{v}-{t}'
            d=area/case
            if smoke and not d.exists(): continue
            r,m,ds,blobs=inspect(build,d,v,t,receipts,events)
            times.append(r)
            measured.append(m)
            assignments[case]=ds
            for f,b in sorted(blobs.items()):
                h=sha256(b).hexdigest()
                manifest.append(dict(case=case,file=f,bytes=len(b),sha256=h))
                assets[h]=b
            (work/(case+'.log')).symlink_to(d/'events')
            (folder/case).symlink_to(d/'p1001')
        assert assignments
        subprocess.run([sys.executable,here.parent/'guard-budget/openings.py',work,folder,folder,folder/'pcs',*assignments],check=True)
        for f in (folder/'pcs').iterdir():
            (out/f.name).write_bytes(f.read_bytes())
    pcs={r['case']:r for r in csv.DictReader((out/'pcs.csv').open())}
    estimates=[]
    for r in measured:
        case=r['case']
        p=pcs[case]
        assert int(p['proof_B'])==r['pcs_B']
        for t in [100,108,112,116,118,120,121,122,123,124,125,126,127,128]:
            goal=int(case.rsplit('-',1)[1])
            if goal!=120 and goal!=t:continue
            est=rates(case,t,assignments[case],p)
            if t==goal: assert est['application_trials']==r['expected_trials'] and est['application_guards']==r['guards']
            estimates.append(est)
    save(out,'rates',estimates)
    save(out,'compare',times)
    save(out,'work',measured)
    save(out,'schedule',events,True)
    save(out,'nonces',receipts,True,
         'case index part site offset wire_B bits nonce prover_ns reader_ns'.split())
    if not smoke:
        rotations=[]
        for d in sorted(area.glob('rotation-*')):
            _,i,j,v=d.name.split('-',3)
            r=trial(d)
            rotations.append(dict(block=i,order=j,variant=v,identical_files=13,
                **{k:r[k] for k in ['packet_B','prover_s','online_ns','prover_peak_B','verifier_s',
                                      'verifier_peak_B','bind_ns','application_ns','opening_ns','qa_ranges_ns','qa_fractions_ns']}))
        assert len(rotations)==9
        save(out,'matched',rotations)
        choices=[]
        for kind in ['window','slope']:
            s=(area/('changed-'+kind)/'p1001/infer.log').read_text()
            row,=re.findall(r'^count example '+kind+r' (\d+) (\d+) (\d+) (\d+)$',s,re.M)
            result='multiplicity table product' if kind=='window' else 'qa weighted lookup'
            assert result in s and row[0]!=row[1]
            choices.append(dict(kind=kind,first=row[0],second=row[1],left_mass=row[2],right_mass=row[3],rejected=result))
        save(out,'examples',choices)
    archive(out,manifest,assets)
    replay(build,out)

if __name__=='__main__':
    build,area,out=map(lambda x:Path(x).resolve(),sys.argv[1:4])
    if sys.argv[4:]==['read']: replay(build,out)
    else: summarize(build,area,out,sys.argv[4:]==['smoke'])
