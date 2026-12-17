"""Fresh inconsistent witnesses and changed public statements, in separate scratch."""
from pathlib import Path
import sys
root=Path(sys.argv[1])
scratch=root/'controls'
scratch.mkdir(exist_ok=True)
for f in ('public','build'):
    if f=='build':
        if not (scratch/f).exists():(scratch/f).symlink_to(root/f)
    else:(scratch/f).mkdir(exist_ok=True)
sys.argv[1]=str(scratch)
code=Path(__file__).with_name('panel.py').read_text()
exec(code[:code.index('base=work.parent/')]+code[code.index('base=work.parent/'):code.index('assert len(src)')].replace('base=work.parent/','base=root.parent/'))
item='525'
row=next(r for r in src if r['item']==item)
raw=(root/'public'/item).read_bytes()
_,p,n=struct.unpack_from('<III',raw)
l=p+n-1
ds=12+4*(p+n);xs=ds+8*l;us=xs+8192*l
def change(offset,value):
    a=bytearray(raw);a[offset]^=value;return a
order=bytearray(raw)
i=next(i for i in range(16,12+4*p,4) if raw[i:i+4]!=raw[12:16])
order[12:16],order[i:i+4]=raw[i:i+4],raw[12:16]
results=[]
for mode,arm in [(0,'stars'),(1,'edges')]:
    (work/'public'/item).write_bytes(raw)
    valid=prove(row,mode,arm)
    panel=load('tied-terminal/panel') if (out/'panel.csv').exists() else []
    for r in panel:
        if (r['item'],r['mode'],r['arm'])==(item,names[mode],arm):assert r['packet_sha256']==valid['packet_sha256']
    def reject(case,op='verify',other=arm):
        reason=run(item,mode,other,op,True)
        results.append(dict(item=item,mode=names[mode],arm=arm,case=case,op=op,reason=reason))
    packet=reader/'packet';wire=packet.read_bytes()
    reject('switch',other='edges' if arm=='stars' else 'stars')
    for label,data in [('stop',change(ds-4,1)),('truncated',raw[:-1]),('trailing',raw+b'0'),
                       ('divisor',change(ds,1)),('lift',change(us,1)),('order',order),
                       ('last_update',change(len(raw)-5,1)),('state',change(xs+7,128))]:
        (reader/'public'/item).write_bytes(data);reject(label)
    (reader/'public'/item).write_bytes(raw)
    for label,k in [('reduction',len(wire)-valid['opening_bytes']-6),('opening',-1)]:
        a=bytearray(wire);a[k]^=1;packet.write_bytes(a);reject(label)
    for label,data in [('fresh_order',order),('fresh_update',change(us+3,1)),('fresh_last',change(len(raw)-5,1))]:
        for loc in (work,reader):(loc/'public'/item).write_bytes(data)
        reject(label,'prove')
        assert results[-1]['reason']=='joint model'
save('checks',results)
