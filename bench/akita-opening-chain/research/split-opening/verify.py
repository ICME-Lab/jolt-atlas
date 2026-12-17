"""Replay the transferred proof and compare three schedules on one host."""
import statistics as st
from pathlib import Path
here=Path(__file__).resolve().parent
original=(here.parent/'cuda-readout/verify.py').read_text()
a=original.index('profiles=rows(')
b=original.index('summary=[]')
c=original.index('for m in modes:')
d=original.index('machine=json.loads')
e=original.index("print('all 78")
script=original[:a]+'''
controls=rows(remote,'controls')
audit=rows(remote,'audit')
assert len(trials)==72 and len(audit)==2 and len(controls)==24
assert {(r['setting'],r['item'],r['mode']) for r in audit}=={('3','996','dyadic'),('3','1245','direct')}
assert {(r['setting'],r['item'],r['mode'],int(r['trial'])) for r in controls}=={
    (j,i,m,k) for j in ['0','1'] for i in ['525','1245'] for m in ['direct','dyadic'] for k in range(3)}
assert all(r['setting']=='2' for r in trials)
for r in trials+controls+audit:
    q=ref[r['item'],r['mode']]
    for k in 'targets packet_sha256 wire mismatch first_or_end live padded groups changes negative original'.split():
        assert r[k]==q[k],k
    assert int(r['author_packing_parameter'])==3 and int(r['author_sparse_parameter'])==31
    assert int(r['author_packing_calls'])>=1 and int(r['author_sparse_calls'])>=1
    assert 0<float(r['author_device_setup'])<=float(r['author_model'])
    assert int(r['author_resident'])<int(r['author_peak_alloc'])
    assert 0<float(r['author_packing_s'])+float(r['author_sparse_s'])<=float(r['author_opening'])<float(r['author_warm'])<float(r['author_wall'])
for k in ['trials','controls','audit','volume']:write(k,rows(remote,k))
''' +original[b:c]+original[d:e]
exec(compile(script,'independent.py','exec'))
assert rows(out,'volume')[0]['first_fill']=='0'
paired=[]
def nums(v,k):
    return [float(q['author_'+k]) for q in v]
def med(x):return round(st.median(x),9)
for i in ['525','1245']:
    for m in ['direct','dyadic']:
        cases=[]
        for j in ('0','1','2'):
            v=sorted([r for r in trials+controls if (r['setting'],r['item'],r['mode'])==(j,i,m)],key=lambda x:x['trial'])
            assert len(v)==3 and len({int(r['position'])%3 for r in v})==3
            cases.append(v)
        for j,v in enumerate(cases):
            q=dict(item=i,mode=m,setting=j,targets=v[0]['targets'])
            for k in ('warm','project','product','layout','edges','sumcheck','rows','opening','packing_s','sparse_s','wall'):
                q[k]=med(nums(v,k))
            q['remainder']=med([a-b-c for a,b,c in zip(nums(v,'opening'),nums(v,'packing_s'),nums(v,'sparse_s'))])
            q['min']=min(nums(v,'warm'));q['max']=max(nums(v,'warm'))
            q['relative']=med([a/b for a,b in zip(nums(v,'warm'),nums(cases[0],'warm'))])
            q['speedup']=med([b/a for a,b in zip(nums(v,'warm'),nums(cases[0],'warm'))])
            q['peak_gpu_bytes']=int(max(nums(v,'peak_alloc')))
            q['peak_host_bytes']=int(max(nums(v,'rss')))
            paired.append(q)
            print(i,m,j,*(round(q[k],5) for k in ('warm','min','max','opening','packing_s','sparse_s','remainder','speedup')))
write('paired',paired)
print('98 signed packets independently matched. Both array controls passed.')
