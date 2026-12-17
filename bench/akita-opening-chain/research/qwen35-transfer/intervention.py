"""I0628. Reproduce the frozen directions and prepare the pre-MLP intervention."""
from pathlib import Path
src=Path(__file__).with_name('column.py').read_text()
exec(src[:src.index('for name,(n,ids) in cases.items():')])
store=work.parent/'decoder'
store.mkdir(exist_ok=True)
chosen={int(r['head']):r['arm'] for r in manifest('column-plan') if int(r['selected'])}
reference={(r['history'],int(r['head']),r['arm']):r['digest'] for r in manifest('column-heads')}
controls={(r['history'],r['arm']):r for r in manifest('column-summary')}
modes=['q10w9','previous','common896','columns512']
assert len(chosen)==16
for i,p in enumerate(plans):
    plans[i]={k:p[k] for k in dict.fromkeys([*modes,chosen[i]])}
for name,(_,ids) in cases.items():
    if not name.startswith(('wiki','math')):continue
    assert sha(ids)==controls[name,'fixed']['ids']
    x=inputs(ids)
    drives=prepare(x)
    ref=np.empty_like(drives[3])
    dest={k:np.empty_like(ref) for k in [*modes,'fixed']}
    for i in range(16):
        ref[:,i],arms=calculate(name,i,*(np.ascontiguousarray(a[:,i]) for a in drives))
        for key,a in arms.items():
            assert sha(np.rint(a*2048).astype('<i8'))==reference[name,i,key]
        for k in dest:
            dest[k][:,i]=arms[chosen[i] if k=='fixed' else k]
    def transform(u):
        return (drives[3]*u).reshape(T,-1)@proj['out_proj.weight'].T
    full=transform(ref)
    values=dict(ids=ids,continuous=(x+full).astype('f4'))
    for k,d in dest.items():
        cand=transform(d)
        error=rms(cand-full)/rms(x+full)
        assert abs(error-float(controls[name,k]['residual_rel']))<1e-11
        values[k]=(x+cand).astype('f4')
    np.savez(store/(name+'.npz'),**values)
    print(name,len(rows),int(ids.size),flush=True)
