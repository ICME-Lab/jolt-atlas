import json,sys,subprocess as sp
from pathlib import Path
app,work,tool=map(Path,sys.argv[1:])
for label,name in [('tail','history'),('early','sum'),('sample','sum'),('samplelong','history')]:
    a=json.loads((app/'demo'/(name+'.json')).read_bytes())
    if label=='tail': a['response'][-1]+=1
    if label=='early':a['response'].pop()
    if label.startswith('sample'):
        a['policy']={'sample':{'seed':42,'key':17}}
        if label=='sample':
            a['response']=a['response'][:1];a['limit']=1
    f=work/(label+'.json')
    f.write_text(json.dumps(a,separators=(',',':'))+'\n')
    out=f.with_suffix('.ids')
    if not out.exists():sp.run([tool,'encode',f,out],check=True)
