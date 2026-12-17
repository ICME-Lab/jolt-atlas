"""I0576. Change one integer in a copy. Keep the request and policy tapes fixed."""
from pathlib import Path
import gc, hashlib, json, sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'short-prefix'))
import generate as f
from generate import g,mx,out,work,read,write,sha
if not __debug__:raise RuntimeError('enable assertions')
choices={'once24':-2432,'clip':-2048,'omit':-384,'zero':0}
name='model.layers.5.self_attn.o_proj.weight'
src=work.parent/'short-prefix'
stamp=sha(Path(__file__).read_bytes()+f.stamp.encode())
m=f.build()
rope=m.rope_tables
base=np.array(m.weights[name])
assert base.shape==(1024,2048) and int(base[13,700])==-2432
assert np.count_nonzero((base< -2048)|(base>2047))==1
ref=next(r for r in read('deferred-updates/tiles.csv') if r['index']=='189')
assert sha(base[:,:1024].T.astype('<i2',order='C'))==ref['weight_sha256']
def switch(arm):
    w=base.copy()
    w[13,700]=choices[arm]
    if arm!='once24':
        assert np.array_equal(np.argwhere(w!=base),[[13,700]])
        assert w.min()>=-2048 and w.max()<=2047
    m.weights[name]=mx.array(w)
    assert np.array_equal(np.array(m.weights[name]),w)
    m.rope_tables=rope
    return sha(w.astype('<i2'))

def trace(arm,item,p,s):
    n=len(s)
    xs=(p+s)[:-1]
    mat,stage=f.mat,f.direction
    ys,at,state=[],[],[]
    def watch(y,w):
        if w is m.weights[name]:ys.append(y[:,700])
        return mat(y,w)
    def follow(x,b):
        h,a=stage(x,b)
        if len(at)==11:state.extend([x,h,a[:,0]])
        if len(at)==56:state.append(h)
        at.append(b)
        return h,a
    f.mat,f.direction=watch,follow
    sig=hashlib.sha256()
    w=switch(arm)
    try:
        y,e,a=f.forward(m,mx.array([xs]),[f.BatchKVCache([0]) for _ in range(28)],0,mx.array([0]),rope,n,sig)
    finally:f.mat,f.direction=mat,stage
    assert len(at)==57 and len(ys)==1 and len(state)==4
    lp=f.lp(y)
    loss=-lp[mx.arange(n),mx.array(s)]
    mx.eval(y,e,a,lp,loss,*state,*ys)
    assert int(e[5])==0 and int(e[2])<1<<48
    ids,val=g.top20(y)
    dec=np.array([g.sample(j,z,item,k,2979) for k,(j,z) in enumerate(zip(ids,val,strict=True))],'<i4')
    pred=ids[:,0].astype('<i4')
    row=dict(arm=arm,item=item,inputs=len(xs),targets=n,weight=choices[arm],coefficient_sha256=w,
             gap=int(mx.max(a)),trace_sha256=sig.hexdigest(),policy_sha256=sha(dec),pred_sha256=sha(pred),
             mismatch=int(np.sum(dec!=s)),correct=int(np.sum(pred==s)),nll=np.array(loss).mean(dtype=float))
    return row,lp,pred,dec,[np.array(z) for z in [*state,*ys]],val[:,0]-val[:,1]
def vector(x):return np.asarray(x,dtype=float)
def fixed_panel():
    bf,init,_=f.run.build('base')
    controls=[t for t in read('level-history/items.csv') if t['rule']=='once24']
    checks=read('connected-claim/items.csv')
    allrows,values=[],[]
    for i,((item,p,s),ref,check) in enumerate(zip(f.fixed,controls,checks,strict=True)):
        assert item==int(ref['item'])==int(check['item'])
        path=work/f'fixed-{item}.json'
        if path.exists():
            sign,group,nums=json.loads(path.read_bytes())
            assert sign==stamp
        else:
            n=len(s)
            b=f.lp(bf((p+s)[:-1],init(),n))
            mx.eval(b)
            group,nums=[],{}
            for arm,z in choices.items():
                row,lp,pr,dec,state,margin=trace(arm,item,p,s)
                x,h,d,last,v=state
                if arm=='once24':
                    ref0,orig,op,od,initial,mg=row,lp,pr,dec,state,margin
                    assert row['trace_sha256']==ref['digest'] and row['pred_sha256']==ref['pred_sha256']
                    assert int(ref['gap'])==row['gap'] and abs(row['nll']-float(ref['nll']))<1e-7
                    assert row['policy_sha256']==check['policy_sha256']
                x0,h0,d0,l0,v0=initial
                delta=(z+2432)*v0.astype('<i8')
                expected=x0.copy()
                expected[:,13]+=delta
                assert np.array_equal(x,expected) and np.array_equal(v0,v)
                # The unchanged coordinates at the next normalization depend on the divisor alone.
                other=h!=h0
                other[:,13]=False
                assert not other[d0==d].any()
                a0,a1=mx.exp(orig),mx.exp(lp)
                kl=mx.sum(a0*(orig-lp),axis=1)
                tv=.5*mx.sum(mx.abs(a0-a1),axis=1)
                kbf=mx.sum(mx.exp(b)*(b-lp),axis=1)
                changed=mx.argmax(b,axis=1)!=mx.array(pr)
                mx.eval(kl,tv,kbf,changed)
                kl,tv,kbf,changed=map(vector,(kl,tv,kbf,changed))
                assert np.isfinite(kl+tv+kbf).all() and min(kl)>-1e-4
                if arm=='once24':
                    assert int(changed.sum())==int(ref['changed']) and abs(kbf.mean()-float(ref['kl']))<1e-6
                y=abs(v.astype('<i8'))
                msk=op!=pr
                row.update(value_nonzero=int(np.count_nonzero(y)),
                    v_sum=int(y.sum()),v_peak=int(y.max()),delta_sum=int(abs(delta).sum()),delta_peak=int(abs(delta).max()),
                    divisor=int(np.sum(d0!=d)),direct_h=int(np.sum(h0[:,13]!=h[:,13])),other_h=int(other.sum()),
                    next_rows=int(np.sum((h0!=h).any(1))),last_rows=int(np.sum((l0!=last).any(1))),last_cells=int(np.sum(l0!=last)),
                    nll_delta=row['nll']-ref0['nll'],kl=kl.mean(),kl_max=kl.max(),tv=tv.mean(),tv_max=tv.max(),
                    greedy_change=int(msk.sum()),strong=int(np.sum(mg>=1)),strong_change=int(np.sum(msk&(mg>=1))),
                    decisions=int(np.sum(od!=dec)),gains=int(np.sum((pr==s)&(op!=s))),losses=int(np.sum((pr!=s)&(op==s))),
                    bf_changed=int(changed.sum()),bf_kl=kbf.mean(),bf_nll=float(ref['bf_nll']))
                group.append(row)
                nums[arm]=[kl.tolist(),tv.tolist(),abs(delta).tolist()]
            tmp=path.with_suffix('.part')
            tmp.write_text(json.dumps([stamp,group,nums]))
            tmp.replace(path)
            del b,orig,a0,a1,lp
        allrows.extend(group);values.append(nums)
        if i%8==7:
            print('fixed',i+1,[(a,sum(t['greedy_change'] for t in allrows if t['arm']==a),
                                sum(t['decisions'] for t in allrows if t['arm']==a)) for a in choices],flush=True)
            mx.clear_cache();gc.collect()
    write(out/'fixed.csv',allrows)
    summary=[]
    for arm in choices:
        a=[t for t in allrows if t['arm']==arm]
        total=lambda k:sum(x[k] for x in a)
        assert len(a)==64 and total('targets')==17375 and total('inputs')==22956
        r=dict(arm=arm,weight=choices[arm],histories=len(a),unchanged_policy=sum(x['decisions']==0 for x in a),
               accepted=sum(x['mismatch']==0 for x in a),gap=max(x['gap'] for x in a))
        for k in 'inputs targets value_nonzero divisor direct_h other_h next_rows last_rows last_cells greedy_change strong strong_change decisions gains losses mismatch correct bf_changed'.split():
            r[k]=total(k)
        for k in 'nll nll_delta kl tv bf_kl bf_nll'.split():
            r[k]=sum(x[k]*x['targets'] for x in a)/r['targets']
        r['v_mean']=total('v_sum')/r['inputs']
        r['v_peak']=max(x['v_peak'] for x in a)
        for j,k in enumerate(['kl','tv','absolute_local']):
            u=np.concatenate([vector(t[arm][j]) for t in values])
            if j==2:u/=1<<34
            r[k+'_mean']=u.mean()
            for pct in [50,95,99,100]:r[k+str(pct)]=np.percentile(u,pct)
        print('fixed total',arm,r['kl'],r['nll_delta'],r['correct'],r['decisions'],r['bf_kl'],flush=True)
        summary.append(r)
    write(out/'panel.csv',summary)

def old_records(arm):
    records=[r for r in read('short-prefix/items.csv') if r['mode']==arm]
    seqs=[]
    for j in range(0,len(f.tasks),g.batch):
        file=work/f'{arm}-{j}.json'
        if not file.exists():file.symlink_to(src/file.name)
        key,tag,x,p=json.loads(file.read_bytes())
        assert key==f.key and tag==arm
        for r,s,v in zip(records[j:j+g.batch],x,p,strict=True):
            assert sha(np.array(s,'<i4'))==r['token_sha256'] and r['gap']==('' if v is None else str(v))
        seqs.extend(x)
    assert len(seqs)==len(records)==len(f.tasks)==1063
    return records,seqs

def compare(groups):
    summary,stats=[],[]
    for arm,group in groups.items():
        assert [int(t['item']) for t in group]==[t[0] for t in f.tasks]
        r=dict(mode=arm,n=len(group))
        for k in ('stop','correct','last','eligible','overflow','same'):r[k]=sum(int(t[k]) for t in group)
        r['max_gap']=max(int(t['gap'] or 0) for t in group)
        r['same_once']=sum(t['token_sha256']==v['token_sha256'] for t,v in zip(group,groups['once24'],strict=True))
        summary.append(r)
        for ref in ('once24','base'):
            if arm==ref or arm=='base':continue
            for judge in ('eligible','correct','last','stop'):
                d=[int(x[judge])-int(y[judge]) for x,y in zip(group,groups[ref],strict=True)]
                n=len(d)
                w,l=d.count(1),d.count(-1)
                lo,hi=f.interval(n,w,l)
                rec=dict(mode=arm,reference=ref,judge=judge,n=n,gain=w,loss=l,pp=(w-l)*100/n,lo=lo,hi=hi,
                         d_upper='',u_lower='',joint_lower='')
                if judge=='eligible':
                    a=f.upper(n,w+l,1)
                    b=f.D-f.upper(w+l,l,49)
                    rec.update(d_upper=a/f.D,u_lower=b/f.D,joint_lower=100*a*min(0,2*b-f.D)/f.D**2)
                    print('paired',rec,flush=True)
                stats.append(rec)
    write(out/'summary.csv',summary)
    write(out/'quality.csv',stats)
    write(out/'items.csv',[t for group in groups.values() for t in group])

def sample_panel():
    base0,streams=old_records('base')
    prior,_=old_records('once24')
    groups={'base':base0,'once24':prior}
    batches=[]
    g.batched=f.collect
    for arm in choices:
        if arm=='once24':continue
        switch(arm)
        f.tag=arm
        f.stamp=sha((stamp+arm).encode())
        home=work/arm
        home.mkdir(exist_ok=True)
        f.work=home
        outputs,gaps=[],[]
        for j in range(0,len(f.tasks),g.batch):
            x,p,info=f.run_batch(j,m,list)
            path=work/f'{arm}-{j}.json'
            if not path.exists():path.symlink_to(arm+'/'+path.name)
            assert path.resolve()==(home/path.name).resolve()
            outputs.extend(x);gaps.extend(p)
            batches.append(dict(mode=arm,start=j,n=len(p),maximum=info[0],minimum=-info[1],x=info[2],
                                code=info[3],second=info[4],error=info[5],address=max(p)))
            print('complete',arm,len(outputs),'gap',max(gaps),'stats',info,flush=True)
        group=g.stats(arm,f.tasks,outputs,streams)
        for row,gap in zip(group,gaps,strict=True):
            row.update(gap=gap,overflow=int(gap>=131072),eligible=int(gap<131072)*row['correct'])
        groups[arm]=group
        write(out/'batches.csv',batches)
        compare(groups)

if __name__=='__main__':
    fixed_panel()
    gc.collect();mx.clear_cache()
    sample_panel()
