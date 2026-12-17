"""Bundle only public token requests, the pinned registration and author code."""
import csv,hashlib,io,json,sys,tarfile
from pathlib import Path
here=Path(__file__).resolve().parent
work,app,dest=map(Path,sys.argv[1:4])
dest.mkdir(exist_ok=True)
panel={d['item']:d for d in csv.DictReader((work/'panel.csv').open())}
names=['996','525','681']
config=dict(threads=12,pin=(work/'pin').read_text().strip(),
            weights="1abed92325f49c66acfde605328f5688033afe4f70b7a2b3bf543a16d41c93ca",
            constants="dac4a386ac50a606e3bdb29f15ffa4f24faa26759645df708d3ff42e1d083ee0",
            panel=names,expected=[dict(case=i,**{k:panel[i][k]for k in ['h','leaders','predictions']})for i in names],
            jobs=[['short','implicit',['capital','525','996']],['base','explicit',['capital','996','p1001']],['cut','implicit',['p1001']]],
            reports={'996':[151,None,True],'525':[111,3,False],'p1001':[976,39,False],'capital':[2,None,True]})
config['return']=['capital','525','996','p1001']
if len(sys.argv)>4:
    config.update(json.loads(Path(sys.argv[4]).read_bytes()))
files={s:work/(s+'-'+panel[s]['targets']+'.json')for s in names}
files.update({'qwen3-proof':work/'linux','public.reg':work/'public.reg','h100.py':here/'h100.py',
               'prepare.py':app/'prepare.py','capital':work/'smoke/1','p1001':work/'p1001.json'})
assert hashlib.sha256(files['public.reg'].read_bytes()).hexdigest()==config['pin']
(dest/'job.json').write_text(json.dumps(config,indent=2)+'\n')
files['job.json']=dest/'job.json'
checks=''
with tarfile.open(dest/'bundle.tar','w:xz',preset=1) as f:
    def add(name,b):
        obj=tarfile.TarInfo(name)
        obj.mode=0o700 if name=='qwen3-proof' else 0o600
        obj.size=len(b)
        f.addfile(obj,io.BytesIO(b))
    for name,p in files.items():
        b=p.read_bytes()
        if name.endswith('.py'):compile(b,name,'exec')
        checks+=hashlib.sha256(b).hexdigest()+'  '+name+'\n'
        add(name,b)
    (dest/'inputs.sha256').write_text(checks)
    add('inputs.sha256',checks.encode())
print(config['jobs'],(dest/'bundle.tar').stat().st_size)
