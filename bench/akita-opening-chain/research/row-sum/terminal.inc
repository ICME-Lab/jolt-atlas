    assert n==1024
    stamp=clock()
    terminal=d.elems(a[:(2*L+2)*n])
    slices=[terminal[i:i+n] for i in range(0,len(terminal),n)]
    u,w=slices[-2:]
    alpha=j.multiplier0(j.origin,point)
    assert u==[mul(alpha,z) for z in r.eq(j.oldtime)]
    assert w==j.multiplier1(j.origin,tuple(point))
    assert claims==[add(r.dot(u,slices[i]),r.dot(w,slices[i+L])) for i in range(L)]
    j.install(state,point,alpha,w)
    reduction=clock()
    v,held=kept.finish(alpha,w)
    drawn=clock()
    d.save('prefix.json',dict(inputs=inputs,rounds=messages))
    d.save('transition.json',dict(alpha=alpha,weight_hash=j.H(r.little(w)).hex(),point=point,claims=claims,
           sites=59265515520,rotated_or_scaled=7247757312,planes_B=2*L*N*16,
           public_s=setup-ticks,rounds_s=stamp-setup,control_s=reduction-stamp,late_s=drawn-reduction,
           elapsed_s=drawn-ticks,**held,**fixed.memory()))
    d.log("all row terminals passed",len(point),len(claims),round(drawn-ticks,3))
    return v,claims
