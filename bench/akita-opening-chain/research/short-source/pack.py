"""I0579. Send no W. Preserve the original executable, PTX and trusted digests."""
from pathlib import Path
import sys,json,csv
here=Path(__file__).resolve().parent
dst=Path(sys.argv[3])
src=dst.parent/'split-opening'
s=(src/'h100.py').read_text().split("pair('996'")[0]
def change(a,b):
    global s
    assert s.count(a)==1,a
    s=s.replace(a,b)
change("str(root/'readout'),op","str(root/('control' if bits==12 else 'readout')),op")
change("    global kind\n    kind=setting",'''    global kind,catalog,pin,bits
    bits,kind=setting
    os.environ['AKITA_WIDTH']=str(bits)
    row=data['statements'][str(bits)]
    catalog,pin=row['catpin'],row['pin']
    for name in ['offsets','catalog','grid.ptx']:
        path=Path(name)
        path.write_bytes(Path(str(bits)+'-'+name).read_bytes())
    if not (reader/'offsets').is_symlink():(reader/'offsets').symlink_to(root/'offsets')''')
a=s.index("    if (i=='996'")
b=s.index('item=i,targets=ref',a)
change(s[a:b],'''    if bits==12:assert digest==ref['packet_sha256'] and wire==int(ref['wire'])
    if profile:
        if bits!=12:assert digest==row['packet_sha256'] and wire==int(row['wire'])
        (out/('packet'+str(bits))).write_bytes(packet)
    assert seen.setdefault((i,j,bits),digest)==digest
    row=dict(bits=bits,setting=kind,''')
s+="""
from itertools import permutations
seen={}
for pos,b in enumerate([8,10,12]):pair('996',1,-1,pos,(b,3))
orders=list(permutations([8,10,12]))
for r in range(6):
    for h in range(4):
        j=(h+r)%4
        i,m=[('525',0),('1245',1),('525',1),('1245',0)][j]
        for pos,b in enumerate(orders[(r+j)%6]):pair(i,m,r,pos,(b,2))
print('complete',flush=True)
"""
compile(s,'h100.py','exec')
(dst/'h100.py').write_text(s)
pack=(here.parent/'cuda-readout/pack.py').read_text()
pack=pack.replace("(here/'h100.py').read_bytes()","(dst/'h100.py').read_bytes()")
pack=pack.replace("if name=='readout'","if name in ('readout','control')")
pack=pack.replace("files['cases.json']=",'''files['control']=(src/'build/readout').read_bytes()
files['12-grid.ptx']=(src/'build/grid.ptx').read_bytes()
files['12-catalog']=files['catalog']
files['12-offsets']=b''
data['statements']={'12':dict(catpin=files['catpin'].decode().strip(),pin=files['registered'].decode().split(',')[0])}
for r in rows('../short-source/local'):
    w=r['bits']
    data['statements'][w]=r
    files[w+'-grid.ptx']=files['grid.ptx']
    for name in ['offsets','catalog']:files[w+'-'+name]=(dst/w/name).read_bytes()
files['cases.json'] =''')
assert sys.argv[4]=='reuse'
exec(compile(pack,'pack.py','exec'))
