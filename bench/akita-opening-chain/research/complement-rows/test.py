"""I0582. Check actual tied shapes, derive the interface ledger and stream original model tiles."""
import csv,hashlib,sys,subprocess
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'folded-prefix'))
import registered as reg
if not __debug__: raise RuntimeError('enable assertions')
checkpoint,work,out=map(Path,sys.argv[1:])
def read(name):
    with (out.parent/(name+'.csv')).open() as f:return list(csv.DictReader(f))
def sha(a):return hashlib.sha256(a).hexdigest()
def check(f,s):
    with f.open('rb') as r:assert hashlib.file_digest(r,'sha256').hexdigest()==s
ledger=[]
idx={(x['item'],int(x['scale'])):x for x in read('star-opening/items') if x['arm']=='tied'}
groups={}
for row in read('tied-terminal/panel'):
    if row['arm']!='stars':continue
    g=int(row['mode']=='dyadic')
    star=idx.pop((row['item'],524288 if g else 786432))
    n,a,t=int(row['centers']),(int(row['centers'])-1).bit_length(),(int(row['targets'])-1).bit_length()
    assert a in (7,8,9) and (1<<a)==int(row['slots'])==int(star['padded_stars'])
    assert int(star['match'])==n and row['targets']==star['targets']
    # All costs in extension elements, including the 20 channel scalars.
    carry=g*(3*(8+t)+1)
    core=2*a+20+carry
    rows=20+8*g
    cubic=core+30
    panels=1<<max(0,8-a)
    groups.setdefault((g,a),[]).append((n,t))
    ledger.append(dict(item=row['item'],mode=row['mode'],targets=row['targets'],owners=n,bits=a,time_bits=t,
        two_row_control=core+20+rows,merged_control=core+rows,individual=cubic+140,
        cubic_late=cubic+1+16*(1-g),cubic_early=cubic+1+2*max(0,8-a),cubic_panels=cubic+panels,
        aligned_late=cubic-10*(1-g)+1+16*(1-g),aligned_panels=cubic-10*(1-g)+panels,
        late_tile_pairs=255,early_tile_pairs=1024*(256-panels)))
assert not idx and len(ledger)==128 and len(groups)==6
reg.save(out,'ledger',ledger)
a=read('deferred-updates/model')[0]
w=work.parent/'vocabulary-proof/private/W'
tail=work.parent/'deferred-updates/weights'
check(w,a['vocabulary']);check(tail,a['tail'])
prior={(int(r['layer']),r['op']):r['sha256'] for r in read('deferred-updates/inner')}
raw=reg.read(checkpoint)
f=work/'left'
with f.open('wb') as dst:
    for l in range(28):
        def get(k):return raw(f'model.layers.{l}.'+k)
        gain=get('post_attention_layernorm')
        gate=reg.pack(get('mlp.gate_proj')*gain,10)[0]
        u=reg.grid(get('mlp.up_proj')*gain,12)
        for k,v in [('G',gate),('U0',(u+4)>>3),('U1',u-8*((u+4)>>3))]:
            assert sha(v)==prior[l,k] and v.shape==(3072,1024) and (l==27 or max(abs(int(v.min())),int(v.max()))<32768)
            v.astype('<i4' if l==27 else '<i2').tofile(dst)
assert f.stat().st_size==261*(2<<20)
cases=''.join(f'{g} {a} {n} {t}\n' for (g,a),items in sorted(groups.items()) for n,t in [max(items)])
with (out/'field.csv').open('w') as dst:
    subprocess.run([work/'check',w,tail,f],text=True,input=cases,stdout=dst,check=True)
cases=read('complement-rows/field')
assert len(cases)==27
for row in cases:
    for k in ['g','a','t','bad','late','sent','mutated']:row[k]=int(row[k])
    g=row['g']
    expected=2*row['a']+20+10*g+(1-g)*row['bad']+g*(3*(8+row['t'])+1)+20
    if row['late']:expected+=1+(1-g)*16
    else:expected+=1<<max(0,8-row['a'])
    assert row['sent']==row['mutated']==expected,row
for g,a in sorted(groups):
    sel=[x for x in ledger if x['bits']==a and int(x['mode']=='dyadic')==g]
    print('dyadic' if g else 'direct',a,len(sel),*(sum(i[k] for i in sel) for k in
        ['two_row_control','merged_control','individual','aligned_late','aligned_panels']))
print('checked',len(cases),'perturbations',sum(x['mutated'] for x in cases))
