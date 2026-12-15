"""Rotate three producer policies with a single plain reader and identical public bytes."""
from pathlib import Path
from hashlib import sha256
from statistics import median
import csv,re,sys
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'split-checks'))
import run,audit

def main(root,build,profiles,expected,area,out):
    v='w1g1-direct'
    policies=['keep','top','large']
    rows=[]
    copies=[]
    stages=[]
    out.mkdir(parents=True,exist_ok=True)
    assert len(list(expected.iterdir()))==13
    for block in range(3):
        for pos,name in enumerate(policies[block:]+policies[:block],1):
            d=area/f'{block+1}-{pos}-{name}'
            run.baseenv['AKITA_TWIN_RESTORE']=name
            if not (d/'results/compare.csv').is_file():
                run.prove(root,build,profiles,d,v,120)
            pub=d/'p1001/public'
            assert len(list(pub.iterdir()))==13
            key=dict(block=block+1,order=pos,mode=name)
            for f in sorted(expected.iterdir()):
                b=(pub/f.name).read_bytes()
                assert f.read_bytes()==b,(d,f.name)
                copies.append(dict(**key,file=f.name,bytes=len(b),sha256=sha256(b).hexdigest()))
            # The independent direct reader has no memory-policy option.
            view=run.read(build/'check/run',pub,v,120).decode()
            assert 'public reciprocal ns ' in view
            record=audit.trial(d)
            log=(d/'p1001/infer.log').read_text()
            restored=re.findall(r'^paired restore (\d+) (\d+) (true|false) (\d+) (\d+)$',log,re.M)
            tails=re.findall(r'^paired tail (\d+) (\d+) (\d+) (\d+)$',log,re.M)
            assert len(restored)==len(tails)==16,(d,len(restored),len(tails))
            elapsed={28:0,29:0}
            largest={28:0,29:0}
            for i,((n,depth,on,entries,ns),(m,k,rounds,tail)) in enumerate(zip(restored,tails)):
                assert (n,depth)==(m,k)
                n,depth,entries,ns,rounds,tail=map(int,(n,depth,entries,ns,rounds,tail))
                assert n==(28 if i<14 else 29) and depth==3-i%2
                streaming=name=='large' or name=='top' and n==29
                assert streaming==(on=='true')
                assert rounds==3-depth+int(streaming)
                assert entries==1<<(n-2-int(streaming))
                elapsed[n]+=ns+tail
                largest[n]=max(largest[n],entries*16)
                stages.append(dict(**key,tree=i//2,log_factors=n,keys_per_product=1<<(depth-1),
                    streamed=streaming,preceding_rounds=rounds,restored_B=entries*16,
                    build_ns=ns,remaining_ns=tail,total_ns=ns+tail))
            rows.append(dict(**key,files=13,packet_B=int(record['packet_B']),
                prover_s=float(record['prover_s']),online_ns=int(record['online_ns']),
                peak_B=int(record['prover_peak_B']),verifier_s=float(record['verifier_s']),
                attention_ns=int(record['qa_ranges_ns']),low_attention_ns=elapsed[28],
                low_residual_ns=elapsed[29],largest_attention_B=largest[28],largest_residual_B=largest[29]))
            print('same 13 files',name,elapsed,largest,flush=True)
    for file,data in [('matches',copies),('rotations',rows),('checkpoints',stages)]:audit.save(out,file,data)
    summary=[]
    for name in policies:
        select=[r for r in rows if r['mode']==name]
        assert sorted(r['order'] for r in select)==[1,2,3]
        summary.append(dict(mode=name,runs=len(select),**{k:median(r[k] for r in select)
            for k in list(rows[0])[4:]}))
    audit.save(out,'medians',summary)
    for r in summary: print(r)
    results=[]
    for a,b in zip(summary[1:],summary):
        for field in ('peak_B','online_ns','low_attention_ns','low_residual_ns'):
            ratios=[]
            for order in [1,2,3]:
                prev,=[r[field] for r in rows if r['mode']==b['mode'] and r['block']==order]
                now,=[r[field] for r in rows if r['mode']==a['mode'] and r['block']==order]
                ratios.append(now/prev)
            results.append(dict(control=b['mode'],treatment=a['mode'],quantity=field,
                smaller=sum(r<1 for r in ratios),min_ratio=min(ratios),median_ratio=median(ratios),max_ratio=max(ratios)))
    audit.save(out,'ratios',results)

if __name__=='__main__': main(*(Path(a).resolve() for a in sys.argv[1:]))
