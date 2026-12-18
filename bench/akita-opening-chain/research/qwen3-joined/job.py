"""Bundle the joined-column or high-coordinate schedules, controls and optional independent cache transfer."""
import hashlib,io,json,shutil,subprocess as sp,sys,tarfile
from pathlib import Path
here=Path(__file__).resolve().parent
root=here.parents[3]
stage,inputs,dest=[Path(x).resolve() for x in sys.argv[1:4]]
source=dest/'source'
source.mkdir(parents=True)
(source/'plan').symlink_to((inputs/'plan').resolve())
for p in [inputs/'pin',inputs/'device.reg',*inputs.glob('*.ids')]:shutil.copyfile(p,source/p.name)
axes='--axes' in sys.argv
arms=['both','model','trace','joint'] if axes else ['base','tagged','projected','exterior','both']
cases=[]
def add(arm,tag,n,r,k,method,reqs,**opts):
    cases.append(dict(label=arm+'-'+tag,arm=arm,shape=[n,r,k],method=method,requests=reqs,**opts))
for j,order in enumerate((arms,arms[::-1])):
    for a in order:add(a,'v'+str(j),1024,1001,1,'vectors-split',['vfresh']*9)
for a in arms:
    add(a,'solo',1024,1001,1,'split',['basefresh']*7)
    add(a,'pair',1024,1001,1,'pair-split',['fresh']*6+['p1001','constant','last','badlast','fresh'])
    for req,n,r,k in [('sample',244,151,20),('shape129',129,7,20),('shape257',257,8,1),
                      ('shape513',513,17,20),('shape1024',1024,1024,20),('mini',13,3,1)]:
        add(a,'test-'+req,n,r,k,'pair-'+('single' if n<=256 else 'split'),[req],short=n<129 and a!='base')
add('fault','clean',129,7,20,'pair-single',['shape129'])
for i in range(1,15 if axes else 9):add('fault','probe'+str(i),129,7,20,'pair-single',['shape129'],fault=i)
(source/'bench.json').write_text(json.dumps(cases,indent=1)+'\n')
sp.run([sys.executable,'-B',here.parent/'qwen3-device/pack.py',root/'qwen3-proof',source/'plan',
        dest,*map(str,range(23,31)),'--author','--cache'],check=True)
with tarfile.open(dest/'bundle.tar') as tar:
    files={p.name:tar.extractfile(p).read() for p in tar if p.name!='inputs.sha256' and not p.name.startswith('app/')}
for arm in arms+['fault']:
    d=stage/(arms[-1] if arm=='fault' else arm)/'device'
    for p in [*d.glob('*.cuh'),d/'main.cu']:files[arm+'/'+p.name]=p.read_bytes()
def inject(path,anchor,extra):
    k='fault/'+path
    assert files[k].count(anchor.encode())==1
    files[k]=files[k].replace(anchor.encode(),(anchor+extra).encode())
inject('core.cuh','struct Shape{','\n    int fault{};')
inject('main.cu','h.grid=!std::getenv("Q3_FIXED");','\n    h.fault=std::atoi(std::getenv("Q3_FAULT"));')
inject('advice.cuh','word[i+DICT]=W(b>>16);','\n        if(i==0&&h.fault==1)word[i]^=1;')
inject('advice.cuh','word[36*SL+j]=W(8191-d);',r'''
            if(j==SL-1&&h.fault==2)word[33*SL+j]^=1;
            if(j==0&&h.fault>=3&&h.fault<=5)word[(31+h.fault)*SL+j]^=1;
            if(j==SL-1&&h.fault==6)word[32*SL+j]^=1;''')
inject('lookup.cuh','sites[2*i+1]=col.alpha[i/DICT]*col.unit[1]*eq[i%DICT];',r'''
        if(i==25*DICT+NEG&&h.fault==7)addto(sites[2*i],ONE);
        if(i==25*DICT+NEG&&h.fault==8)addto(sites[2*i+1],ONE);''')
if axes:
    anchor='inline Projection matrix('
    assert files['fault/linear.cuh'].count(anchor.encode())==1
    files['fault/linear.cuh']=files['fault/linear.cuh'].replace(anchor.encode(),
        ('G void perturb(E* v){addto(*v,ONE);}\n'+anchor).encode())
    for index,anchor,ptr in [
        (9,'slot_products<<<4,256,0,s>>>(slots,p.model,q,a,table,physical_values);','slots+2*EMB+1'),
        (10,'slot_dot<<<1,256,0,s>>>(v,physical_values,weights,M);','v'),
        (11,'slot_tags<<<blocks(READS),256,0,s>>>(q,a,table,p.draw(),weights,slots);','q.tags+2*VALUE'),
        (12,'GPU(cudaMemsetAsync(table+2*h.width(),0,2*(512-h.width())*sizeof(E),s));','table'),
        (13,'auto slots=batch<2>(p,table,1,9,false);','slots.point'),
        (14,'slot_dot<<<1,256,0,s>>>(y,physical_values,weights,h.width());','y')]:
        inject('linear.cuh',anchor,f'\n    if(p.h.fault=={index})perturb<<<1,1,0,s>>>({ptr});')
files['h100.py']=files['h100.py'].split(b'    if release:\n')[0]+(here/'worker.py.in').read_bytes()
if '--cache-four' in sys.argv:
    stored=(here.parent/'qwen35-transfer/four_data.py').read_text()
    files['pinned.py']=stored[stored.index("model='"):stored.index('def assemble')].encode()
    files['cache.py']=(here/'cache.py').read_bytes()
def write(tar,name,payload):
    item=tarfile.TarInfo(name)
    item.size=len(payload)
    item.mode=0o600
    tar.addfile(item,io.BytesIO(payload))
with tarfile.open(dest/'bundle.tar','w:xz',preset=0) as tar:
    checks=''
    for name,payload in sorted(files.items()):
        if name.endswith('.py'):compile(payload,name,'exec')
        checks+=hashlib.sha256(payload).hexdigest()+'  '+name+'\n'
        write(tar,name,payload)
    write(tar,'inputs.sha256',checks.encode())
    (dest/'inputs.sha256').write_text(checks)
print(len(cases),sum(len(c['requests']) for c in cases),(dest/'bundle.tar').stat().st_size)
