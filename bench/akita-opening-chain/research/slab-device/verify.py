"""Reconcile returned results with external timings, packets and the launch manifest."""
import csv,hashlib,json,shutil,statistics,sys
from collections import Counter
from pathlib import Path
h,remote,out=map(Path,sys.argv[1:])
def records(p):
    with p.open() as f:return list(csv.DictReader(f))
def save(name,rows):
    with (out/name).open('w') as f:
        w=csv.DictWriter(f,rows[0],lineterminator='\n');w.writeheader();w.writerows(rows)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
info=json.loads((remote/'machine.json').read_text())
assert 'H100' in info['device'] and info['threads']==4 and info['sgemm']
for k,n in [('executable','readout'),('ptx','grid.ptx'),('cpu','cpu'),('meter','meter'),('slabs','slabs'),('bundle_manifest','inputs.sha256')]:
    assert info[k]==sha(h/n)
vol,=records(remote/'volume.csv')
assert vol['first_fill']=='0' and vol['sha256']==records(out.parent/'vocabulary-blocks/weights.csv')[0]['embedding']
prior={(r['item'],r['mode']):r for r in records(out.parent/'split-opening/trials.csv')}
reference={(r['item'],r['mode']):r for r in records(out.parent/'opening-transcript/times.csv')}
caps={(r['item'],r['mode'],r['arm'],r['cap']):r for r in records(out.parent/'product-slabs/panel.csv')}
trials=records(remote/'control.csv');timed=records(remote/'times.csv')
slabs=records(remote/'slabs.csv');kernels=records(remote/'kernels.csv')
assert len(trials)==43 and len(timed)==29 and len(slabs)==8
def key(r):return r['item'],r['mode']
def check(x,y,fields):
    for k in fields.split():assert x[k]==y[k],(key(x),k,x[k],y[k])
for r in trials:
    check(r,prior[key(r)],'packet_sha256 wire live padded groups changes negative original')
for r in slabs:
    check(r,caps[(*key(r),r['arm'],r['cap'])],'packet_sha256 wire local slots centers draws tree_bytes')
    assert r['readbacks']==caps[(*key(r),r['arm'],r['cap'])]['device_rounds']
def identify(r):return (r['exe'],*key(r),r['rep'],r['detail'])
by={identify(r):r for r in trials}
assert len(by)==len(trials)
for r in timed:
    check(r,reference[key(r)],'packet_sha256 sumcheck_calls sumcheck_candidates all_calls all_candidates rejected_folds')
    for name in ['app','opening','work']:
        for k in ['absorb','bytes_in','in_perm','squeeze','bytes_out','out_perm']:
            check(r,reference[key(r)],name+'_'+k)
    t=by[identify(r)]
    for k in ['packing','sparse']:assert abs(float(r[k])-float(t[k]))<1e-8
    if r['detail']=='1':
        for name in ['app','opening']:
            same=[a for a in records(out.parent/'opening-transcript/messages.csv') if key(a)==key(r) and a['interval']==name and a['rep']=='0' and a['detail']=='1' and a['direction']=='out' and a['size']=='32']
            assert sum(int(a['count']) for a in same)==int(r[name+'_32_calls'])
            assert sum(int(a['count'])*int(a['permutations']) for a in same)==int(r[name+'_32_perm'])
    t.update({k:r[k] for k in ['native','rest','prepare_fold','opening_rows','grind','commit_w_level','ring_finalize','stage1_sumcheck','stage2_prepare','stage2_sumcheck','stage3_sumcheck','all_s','sumcheck_s']})
    partition=['prepare_fold','commit_w_level','ring_finalize','stage1_sumcheck','stage2_prepare','stage2_sumcheck','stage3_sumcheck']
    t['other']=float(t['native'])-sum(float(t[k]) for k in partition)
    assert t['other']>=0,(r['item'],t['other'])
    t['warm_share']=float(t['opening'])/float(t['warm'])
    t['work_share']=float(t['all_s'])/float(t['native'])
    t['round_share']=float(t['sumcheck_s'])/float(t['native'])
assert Counter(r['exe'] for r in timed)=={'cpu':12,'meter':17}
assert {key(r) for r in kernels}=={('1245','direct'),('1245','dyadic')}
def med(r,k):return statistics.median(float(x[k]) for x in r)
rows=[]
for item in ['525','1245']:
    for mode in ['direct','dyadic']:
        for name,flag in [('cpu','0'),('meter','0'),('readout','-1')]:
            group=[by[name,item,mode,str(i),flag] for i in range(3)]
            for x in group:x['application']=float(x['warm'])-float(x['opening'])
            d=dict(item=item,targets=prior[item,mode]['targets'],mode=mode,exe=name)
            fields='model warm wall application query project layout product edges coefficients sumcheck rows opening packing sparse native rest prepare_fold opening_rows grind commit_w_level ring_finalize stage1_sumcheck stage2_prepare stage2_sumcheck stage3_sumcheck other all_s sumcheck_s warm_share work_share round_share reader_s'
            for k in fields.split():d[k]=med(group,k) if k in group[0] else ''
            d['warm_min']=min(float(x['warm']) for x in group)
            d['warm_max']=max(float(x['warm']) for x in group)
            rows.append(d)
for f in ['machine.json','volume.csv','slabs.csv','times.csv','messages.csv','control.csv','kernels.csv','work.csv']:
    shutil.copyfile(remote/f,out/f)
save('summary.csv',rows)
print('verified',len(trials)+len(slabs),'measurements')
for x in rows:
    print(x['item'],x['mode'],x['exe'],*(round(x[k]*1000,2) for k in ['model','warm','product','sumcheck','opening','packing','sparse']))
