"""Synthetic position and padding controls. No tokenizer or stored user prompts."""
import json,subprocess as sp,sys
from pathlib import Path

if not __debug__:raise RuntimeError("checks need assertions")
reader,model,work=map(Path,sys.argv[1:])
work.mkdir(exist_ok=True)
cases=[]
for i,(t,r,k) in enumerate([(16,3,20),(17,1,1),(33,33,20),(65,13,1),(129,7,20),
                            (257,8,1),(513,17,20),(1024,1024,20)]):
    name='shape'+str(t)
    ids=[(n*9811+n*n*331+i*3701)%151936 for n in range(t+1)]
    policy='greedy' if k==1 else {'sample':{'seed':2**32-1,'key':t}}
    req=dict(prompt=ids[:-r],response=ids[-r:],policy=policy,limit=r)
    request=work/(name+'.json')
    request.write_text(json.dumps(req,separators=(',',':'))+'\n')
    inp=work/(name+'.ids')
    sp.run([reader,'encode',request,inp],check=True)
    assert inp.stat().st_size==(t+8)//2*8
    cases.append(dict(label=name,shape=[t,r,k],method='split',requests=[name,name]))
with (work/'references.jsonl').open('w') as f:
    for case in cases:
        name=case['label']
        raw=sp.check_output([reader,'infer',model,work/(name+'.json')])
        data=json.loads(raw)
        report=data['report']
        assert len(report['predictions'])==case['shape'][1]
        f.write(json.dumps(dict(name=name,report=report))+'\n')
        print(name,report['matches'],len(report['predictions']),flush=True)
(work/'grid.json').write_text(json.dumps(cases,indent=2)+'\n')
