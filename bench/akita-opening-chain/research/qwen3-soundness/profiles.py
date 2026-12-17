"""Prepare identical controls for original, vector and ordered two-lane GPU replay."""
import json, shutil, struct, sys
from pathlib import Path
if not __debug__: raise RuntimeError('enable assertions')
src,out=map(Path,sys.argv[1:])
out.mkdir(exist_ok=True,parents=True)
cases=[]
def item(label,shape,method,*requests):
    cases.append(dict(label=label,shape=shape,method=method,requests=requests))
large=[1024,1001,1]
names=[('base','split','basefresh'),('vector','vectors-split','vfresh'),('pair','pair-split','fresh')]
for block in range(2):
    for label,method,key in (names if not block else names[::-1]):
        item(label+str(block),large,method,*([key]*8))
    if block==0:
        item('tiny',[1,1,1],'pair-single','demo','demo')
        item('small',[13,3,1],'pair-single','mini','other','badid','badtarget','badseed',
             'badlimit','badsplit','badpolicy','other','mini')
        item('sample',[244,151,20],'pair-single','sample','sample')
        item('changed',large,'pair-split','p1001','fresh','constant','last','badlast',
             'fresh','constant','last','p1001')
        for t,r,k in [(16,3,20),(17,1,1),(33,33,20),(65,13,1),(129,7,20),
                      (257,8,1),(513,17,20),(1024,1024,20)]:
            key=f'shape{t}'
            item(key,[t,r,k],'pair-split',key,key)
for f in ['pin','device.reg']:
    shutil.copyfile(src/f, out/f)
for name in sorted({r for c in cases for r in c['requests']}):
    f='fresh' if name in ('basefresh','vfresh') else name
    shutil.copyfile(src/(f+'.ids'),out/(name+'.ids'))
for case in cases:
    for key in case['requests']:
        if key.startswith('bad'):continue
        b=(out/(key+'.ids')).read_bytes()
        a,r,limit,policy=struct.unpack_from('<4I',b)
        assert case['shape']==[a+r-1,r,1 if policy==0 else 20]
        assert len(b)==(a+r+7)//2*8 and 0<r<=limit<=1024 and policy in (0,1)
(out/'bench.json').write_text(json.dumps(cases,indent=2)+'\n')
print(len(cases),sum(len(c['requests']) for c in cases))
