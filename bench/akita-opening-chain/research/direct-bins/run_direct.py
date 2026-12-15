"""Check I0220 on the I0218 requests with the ordinary public reader."""
from pathlib import Path
from tempfile import TemporaryDirectory
import csv,re,sys,time
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'two-point-request'))
import experiment
from experiment import run,audit

def variants():
    for t in (120,124,126,127,128,100):
        yield 'w1g1-direct',t
    yield 'w1g1-directgt',120

def outputs(area,old,out,build,mode,cases):
    checks=[]
    for v,t in cases:
        case=f'{v}-{t}'
        if mode=='first' and t!=120:break
        prior=old/case.replace('direct','twin')
        new=area/case
        def stats(d):
            p=d/'p1001/public'
            m=(d/'events').read_text()
            tree,reduced=re.findall(r'^late commitment \d+ tree (\d+) terminal (\d+) bytes \d+',m,re.M)[0]
            changed=payload=fields=calls=0
            for line in m.splitlines():
                x=line.split(',')
                if x[0]!='context':continue
                s,j,kind,n,size,b,k=map(int,x[2:])
                if kind==3:
                    payload+=size
                    if 12501<=s<=12517 or 12610<=s<=12626:changed+=size
                if kind==4:fields+=k;calls+=1
            proof=audit.trial(d)
            return dict(payload=payload,trees=changed,calls=calls,fields=fields,
                packet=int(proof['packet_B']),opening=len((p/'state-opening').read_bytes()),
                tree_ns=int(tree),terminal_ns=int(reduced))
        a=stats(prior)
        b=stats(new)
        assert a['trees']==8832 and b['trees']==0
        assert a['payload']-b['payload']==8832
        assert a['fields']-b['fields']==a['calls']-b['calls']==274
        assert b['tree_ns']==0 and a['tree_ns']>0
        for f in run.controls+['state-20.akita']:
            assert (prior/'p1001/public'/f).read_bytes()==(new/'p1001/public'/f).read_bytes(),(case,f)
        checks.append(dict(case=case,removed_calls=274,removed_payload_B=8832,
            packet_B=b['packet'],saved_packet_B=a['packet']-b['packet'],
            opening_change_B=b['opening']-a['opening'],previous_tree_ns=a['tree_ns'],
            previous_terminal_ns=a['terminal_ns'],direct_terminal_ns=b['terminal_ns']))
        if mode=='first':break
    audit.save(out,'difference',checks)
    if mode=='checkpoint':return
    # Rotate the same reader on both public directories, including its event recording.
    reader=build/'check/run'
    rows=[]
    for block in range(1,13):
        for place,which in enumerate(['twin','direct'][::1 if block%2 else -1],1):
            name='w1g1-'+which
            p=(area if which=='direct' else old)/(name+'-120')/'p1001/public'
            start=time.perf_counter_ns()
            logs=run.read(reader,p,name,120).decode()
            ns=time.perf_counter_ns()-start
            a,b=re.findall(r'^late commitment \d+ tree (\d+) terminal (\d+) bytes \d+',logs,re.M)[0]
            recip=re.findall(r'^public reciprocal ns (\d+)$',logs,re.M)
            assert len(recip)==int(which=='direct')
            rows.append(dict(block=block,order=place,variant=which,process_ns=ns,
                             table_ns=int(a)+int(b),reciprocal_ns=int(recip[0]) if recip else 0))
    audit.save(out,'reader',rows)
    print('compared',len(checks),'reader trials',len(rows),flush=True)

def main(root,build,profiles,control,area,out,old,mode):
    cases=list(variants())
    if mode=='checkpoint':
        cases=cases[:5]
        for v,t in cases:
            if not (area/f'{v}-{t}/results/compare.csv').is_file():
                raise FileNotFoundError(f'missing completed trial {v}-{t}')
    experiment.variants=lambda:iter(cases)
    experiment.main(root,build,profiles,control,area,out,mode)
    if mode=='read':return
    if mode not in ('first','checkpoint'):
        d=area/'changed-late'
        if not d.exists():run.prove(root,build,profiles,d,'w1g1-direct',120,'late')
        log=(d/'p1001/infer.log').read_text()
        a,b,n,m=re.findall(r'^count example late (\d+) (\d+) (\d+) (\d+)$',log,re.M)[0]
        assert a!=b and n==m=='234881024' and 'qa weighted lookup direct terminal' in log
        audit.save(out,'regenerated',[dict(case='w1g1-direct-120',source=a,target=b,
            before=n,after=m,rejected='qa weighted lookup direct terminal')])
    outputs(area,old,out,build,mode,cases)

if __name__=='__main__':main(*(Path(a).resolve() for a in sys.argv[1:8]),sys.argv[8])
