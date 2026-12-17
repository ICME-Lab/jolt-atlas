"""Generate an otherwise identical mounted worker for I0567."""
from pathlib import Path
import sys
here=Path(__file__).resolve().parent
prev=here.parent/'cuda-readout'
dst=Path(sys.argv[3])
def change(s,a,b):
    assert s.count(a)==1,a
    return s.replace(a,b)
s=(prev/'h100.py').read_text().split('for r in range(3):')[0]
s=change(s,"    if profile and op=='prove':env['CUDA_PROFILE']='1'","    env['AKITA_ROOT']=str(kind)")
s=change(s,"        for line in stderr.splitlines():",'''        calls={'packing':[],'sparse':[]}
        for line in stderr.splitlines():''')
s=change(s,"            else:print('diagnostic'",'''            elif tag in calls:calls[tag].append(values)
            else:print('diagnostic' ''')
s=change(s,"        assert int(d['launches'])>0",'''        assert int(d['launches'])>0
        for name,v in calls.items():
            assert v and len({x[0] for x in v})==1,(name,v)
            d[name+'_parameter']=int(v[0][0])
            d[name+'_calls']=len(v)
            d[name+'_s']=round(sum(float(x[1]) for x in v),9)''')
s=change(s,'def pair(i,j,r,pos):','def pair(i,j,r,pos,setting):\n    global kind\n    kind=setting')
s=change(s,"print('start',i,j,r","print('start',kind,i,j,r")
s=change(s,"print('pass',i,j,r","print('pass',kind,i,j,r")
s=change(s,"and r==0) or digest","and r==0 and kind==2) or digest")
s=change(s,'row=dict(item=i','row=dict(setting=kind,item=i')
s=change(s,"note('profiles' if profile else 'trials',row)","note(('audit' if profile else 'trials' if kind==2 else 'controls'),row)")
s+="""
pair('996',1,-1,0,3)
pair('1245',0,-1,1,3)
for r in range(3):
    for a,i in enumerate(data['items']):
        v=list(range(len(data['modes'])));k=(a+2*r)%len(v);v=v[k:]+v[:k]
        if (a+r)%2:v.reverse()
        for pos,j in enumerate(v):
            opt=[2]
            if i in ('525','1245') and j in (0,1):
                q=(a+j+r)%3
                opt=[0,1,2]
                opt=opt[q:]+opt[:q]
            for order,choice in enumerate(opt):pair(i,j,r,pos*3+order,choice)
print('complete',flush=True)
"""
compile(s,'h100.py','exec')
(dst/'h100.py').write_text(s)
assert sys.argv[4]=='reuse'
pack=change((prev/'pack.py').read_text(),"(here/'h100.py').read_bytes()","(dst/'h100.py').read_bytes()")
exec(compile(pack,str(prev/'pack.py'),'exec'))
