"""Redistribute large folded weights at input coordinates before integer rounding."""
from pathlib import Path
from hashlib import sha256
import numpy as np

# Each setting specifies row bits, raw Gate bits, raw Up bits, Down bits, and label bits.
families=[(6,15,18,12,10),(6,16,20,12,10),(7,17,20,12,10),(8,18,20,12,10),
          (7,16,18,10,8),(7,18,18,12,10),(8,20,20,12,10)]

def needed(X):
    e=np.zeros(X.shape[1],dtype='<i4')
    lo,hi=X.min(axis=0),X.max(axis=0)
    while True:
        a=np.ldexp(1.,e)
        mask=(hi>=32767.5*a)|(lo< -32768.5*a)
        if not mask.any():return e
        e[mask]+=1

def narrow(X,e):
    q=np.floor(np.ldexp(X,-e)+.5)
    assert abs(q).max()<=32768 and q.max()<=32767
    return q.astype('<i2')

def scale(g,u,h,p,v):
    G,U=np.ldexp(g,p-h),np.ldexp(u,v-h)
    x,y=needed(G),needed(U)
    pre=np.minimum(9-h,np.maximum(x,y))
    ge,ue=np.maximum(pre,x),np.maximum(pre,y)
    return pre,ge,ue,narrow(G,ge),narrow(U,ue)

if __name__=='__main__':
    # Keep a single checkpoint reader and the original static audit conventions.
    exec(Path(__file__).with_name('certify.py').read_text().split('\nrows=[]')[0])
    rows=[]
    for layer in range(28):
        gain=read('post_attention_layernorm')
        g=read('mlp.gate_proj')*gain
        u=read('mlp.up_proj')*gain
        d=read('mlp.down_proj')
        for h,p,v,b,f in families:
            z,x,y,G,U=scale(g,u,h,p,v)
            gi,ui=G.astype('<i4')<<x,U.astype('<i4')<<y
            down=code(d,b)
            assert abs(down).max()<=32767
            L=(32<<h)+16
            a=lengths(gi,L)
            m=lengths(ui,L)
            assert int(m.max())*int(abs(down).max())*3072<2**63
            upper=int((abs(down)@m).max())
            digest=sha256()
            for w in (z,x-z,y-z,G,U,down.astype('<i2')):digest.update(w)
            rows.append(dict(layer=layer,h=h,gate=p,up=v,down=b,label=f,shift=v+b+f-10,L=L,
                             pre=int(np.count_nonzero(z)),pre_bits=int(z.max()),
                             post_g=int(np.count_nonzero(x-z)),post_u=int(np.count_nonzero(y-z)),
                             post_bits=int(max((x-z).max(),(y-z).max())),
                             gate_before=int(np.count_nonzero(abs(code(g,p-h))>32767)),
                             up_before=int(np.count_nonzero(abs(code(u,v-h))>32767)),
                             gate_changed=int(np.count_nonzero(gi!=code(g,p-h))),
                             up_changed=int(np.count_nonzero(ui!=code(u,v-h))),
                             gate_max=int(abs(G.astype(int)).max()),up_max=int(abs(U.astype(int)).max()),
                             down_max=int(abs(down).max()),relative_gate=rel(g,gi,p-h),relative_up=rel(u,ui,v-h),
                             gate_bound=int(a.max()),up_bound=int(m.max()),max_coefficient=upper,
                             limit=((1<<62)//upper)/(1<<f),sha256=digest.hexdigest()))
        if layer%4==3:print(layer+1,flush=True)
    save('diagonal.csv',rows)
    for family in families:
        sub=[r for r in rows if tuple(r[x] for x in ('h','gate','up','down','label'))==family]
        assert len(sub)==28
        print(family,'pre+post G,U,excess G,U,delta G,U',
              *(sum(r[x] for r in sub) for x in ('pre','post_g','post_u','gate_before','up_before','gate_changed','up_changed')),
              'clip',min(r['limit'] for r in sub),'max code',max(max(r['gate_max'],r['up_max']) for r in sub))
