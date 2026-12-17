"""I0561. Change the mass but keep the registered cap at the same input scale."""
from pathlib import Path
folder=Path(__file__).resolve().parents[1]
original=(folder/'grid-prefix/quality.py').read_text()
src=original[:original.index("if __name__")]
for a,b in [
    ('nt,tag,check):','nt,tag,check,mass):'),
    ('np.int64)<<22','np.int64)<<24'),
    ('v=x<<(2 if k else 6)','v=x if k else x<<4'),
    ('m.mass_bits,m.A,m.exp=10,1024,exp','m.mass_bits,m.A,m.exp=mass,1<<mass,exps[mass]'),
    ('x+=np.array(a,np.int64)','x+=np.array(a,np.int64)<<(12-mass)'),
    ('x+=out0','x+=out0<<2'),
    ('max()<=1024<logs','max()<=(1<<mass)<logs')]:
    assert src.count(a)==1,a
    src=src.replace(a,b)
exec(src)
stamp=sha(original.encode()+stamp.encode())
old={(r['rule'],int(r['item'])):r for r in read('grid-prefix/items.csv')}
refmodel,init,_=run.build('base')
m,_,_=cm.make('r20')
tables=labels()
data,gammas=prepare(m)
for file in ('registration.csv','caps.csv','tables.csv'):
    assert (out/file).read_bytes()==(out.parent/'grid-prefix'/file).read_bytes()
    (out/file).unlink()
exps={i:mx.array(table(i)) for i in (10,11,12)}
starts={p[0] for item,p,s in fixed}
assert len(starts)==1
isolated=[]
for tag in cases:
    _,x=inference(m,data,list(starts),1,tag,False,10)
    for k in ('extra','wide'):
        assert all(x[k]==int(old[tag,item][k]) for item,p,s in fixed)
    isolated.append(dict(rule=tag,**x))
write(out/'first.csv',isolated)
plan=[('split61',12),('small61',12),('base61',12),('trim61',12),('small61',11)]
rows=[]
audit=[]
for i,(item,p,s) in enumerate(fixed):
    seq=(p+s)[:-1]
    path=work/f'case-{i}.json'
    group=[]
    if path.exists():
        prior=json.loads(path.read_bytes())
        if prior['stamp']==stamp:group=prior['rows']
    if len(group)<len(plan) or i==0 or item==675:
        ref=lp(refmodel(seq,init(),len(s)))
        mx.eval(ref)
        for j,(tag,mass) in enumerate(plan+([(t,10) for t in cases] if i==0 or item==675 else [])):
            if j<len(group):continue
            logits,x=inference(m,data,seq,len(s),tag,i==0,mass)
            key=f'{tag}p{mass}'
            row=dict(rule=key,index=i,item=item,inputs=len(seq),targets=len(s))
            z=lp(logits)
            row.update(score(ref,z,s,ref0[item]))
            row.update(x)
            if mass==10:
                for k in list(row)[5:]:
                    assert str(row[k])==old[tag,item][k],(item,key,k,row[k],old[tag,item][k])
                audit.append(row)
            else:
                group.append(row)
                tmp=path.with_suffix('.part')
                tmp.write_text(json.dumps(dict(stamp=stamp,rows=group)))
                tmp.replace(path)
            del z,logits
        del ref
    assert all(r['rule']==f'{tag}p{mass}' and r['item']==item for r,(tag,mass) in zip(group,plan,strict=True))
    rows.extend(group)
    print('complete',i+1,[(x['rule'],x['changed'],x['strong_changed'],x['overflow']) for x in group],flush=True)
    mx.clear_cache()
    gc.collect()
write(out/'audit.csv',audit)
write(out/'items.csv',rows)
controls=[r for r in read('level-history/items.csv') if r['rule']=='once24']
draws=np.random.default_rng(3570).integers(0,64,(30000,64))
totals=[]
paired=[]
for tag,mass in plan:
    key=f'{tag}p{mass}'
    rr=[r for r in rows if r['rule']==key]
    n=np.array([r['targets'] for r in rr])
    t=dict(rule=key)
    for k in list(rr[0])[3:]:
        if k in ('digest','pred_sha256'):continue
        if k in ('kl','nll','bf_nll'):
            t[k]=sum(r[k]*r['targets'] for r in rr)/17375
        else:
            fn=max if k.endswith(('peak','_max','gap')) else min if k.endswith('_min') else sum
            t[k]=fn(r[k] for r in rr)
    totals.append(t)
    for label,refs in [('once24',controls),(tag+'p10',[old[tag,r['item']] for r in rr]),
                     ('split61p12',[x for x in rows if x['rule']=='split61p12']),
                     ('small61p12',[x for x in rows if x['rule']=='small61p12'])]:
        if label==key:continue
        assert all(x['item']==int(y['item']) and x['targets']==int(y['targets']) for x,y in zip(rr,refs,strict=True))
        rec=dict(rule=key,reference=label)
        for k in ('kl','nll','correct','changed','strong_changed'):
            diff=np.array([x[k]-float(y[k]) for x,y in zip(rr,refs)])
            diff*=n if k in ('nll','kl') else 100
            rec[k]=diff.sum()/n.sum()
            rec[k+'_lo'],rec[k+'_hi']=np.percentile(diff[draws].sum(1)/n[draws].sum(1),[2.5,97.5])
        paired.append(rec)
write(out/'summary.csv',totals)
write(out/'paired.csv',paired)
