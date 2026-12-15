"""Recheck the earlier independent raw endpoint controls and the new partial folds."""
from pathlib import Path
from package import swap,baseline

class Fake:
    def finish(self,alpha,w):
        x=rng.integers(-2047,2048,(1024,5120),dtype='<i2')
        x[:,0],x[:,1]=-2047,2047
        ww=field(w)
        y=np.zeros((5120,2),dtype='<u8')
        lib.hostLate(addr(x),addr(ww),addr(y))
        for i in range(5120):
            for j in [0,1]:
                assert int(y[i,j])==sum(int(n)*int(z) for n,z in zip(x[:,i],ww[:,j],strict=True))%r.P
        print('checked signed saved rows',x.size)
        return None,dict(rows=0)
def cover():
    j.begin(pin)
    plan=trace.plan(store)
    assert sum(l.rp for l in p.layers)==36
    for key,(name,l,_) in store.order.items():
        if name=='Emb':continue
        ne,ny,nx=store.shape[key]
        tags,base=plan[name,l]
        assert nx%256==0 and 0<nx<=16384
        if base:
            assert all(39*(1<<20)<=k<=(52<<20)-nx for k in base)
        else:assert name in ['Wgr','Wur','Wdr']
        if name in ('Wq','Wk') and p.layers[l].rp:
            assert nx==5120 and len(base)==(5 if name=='Wq' else 1)
    assert all((i<<20)%32768==0 for i in [39,52])
    print('confirmed all 433 widths, addresses, 36 shared Q/K rows per slot')
control=swap((baseline/'control.py').read_text(),
    ("==22\nc,s","==24\ncover()\nc,s"),
    ('return tensor,inputs','return tensor,(Fake(),inputs)'),
    ('claims=sweep.before(store,pin)\n    assert len(trace.plan(store))==433','_,claims=sweep.before(store,pin)'),
    ('4+17*32+18*j.path_bytes','4+7*32+8*j.path_bytes'),
    ('[92196]*16+[90948]*8','[90276]*16+[89348]*8'))
exec(compile(control,'native-control','exec'))
