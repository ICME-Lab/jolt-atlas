"""I0530. Select a raw exponent solely from a registered BF16 head."""
from pathlib import Path
import csv
prev=Path(__file__).resolve().parents[1]/'oblique-pair'
code=(prev/'scan.py').read_text()
exec(code[:code.index('def layer(')].replace('lo=4295<<15','lo=4295<<7'))
import cells as old
big=list(old.cells(list(old.good())))
hb,kb,pb=[np.array([r[key] for r in big],d) for key,d in [('hi','<u8'),('k','<i8'),('q','<i8')]]
dll.heads.argtypes=[i,a,a,a,a,i,i,c0,a,a,i,u,a,b,a]
dll.heads.restype=None
initial=out.parent/'oblique-pair'
prior={(r['h'],r['mode']):r for r in csv.DictReader((initial/'summary.csv').open())}
plans,choices=[],[]
def layer(l,role,h,Y,Y0):
    gains=g[l,int(role=='k')].astype(np.int64)
    A=np.concatenate([co*gains[0],co*gains[1]],axis=1)
    C=np.concatenate([-si*gains[1],si*gains[0]],axis=1)
    W=get(l,f'self_attn.{role}_proj')*get(l,'input_layernorm')
    answers=[]
    yf=Y.astype(float)
    full={v:reg.pack(W,v-h)[0] for v in range(16,27)}
    for j,w in enumerate(W.reshape(-1,128,1024)):
        norm=(w*w).sum()
        S=norm+4295/2**25
        def part(v):return full[v][128*j:128*j+128]
        def product(v):
            wi=part(v)
            assert int(abs(wi).max())*int(abs(Y).max())*1024<2**53
            return np.ascontiguousarray(yf@wi.astype(float).T,dtype='<i8')
        pool={}
        for v in full:
            wi=part(v).astype('<i8')
            cap=int(iterate.caps(wi,4)[-1])*reg.limit(h)**2+(4295<<(2*v-25))
            wh=np.ldexp(wi.astype(float),h-v)
            e=((wh-w)**2).sum(axis=1)
            cost=gains.ravel()**2@e/(8*S)
            scale=4**v*(2*256**2+11**2+9**2)/(12*Q**4)
            approx=scale*norm
            actual=scale*(wh**2).sum()
            valid=bool(cap<P and e.sum()<.01*norm)
            row=dict(layer=l,role=role,head=j,h=h,v=v,cap=cap,norm=norm,relative=math.sqrt(e.sum()/norm),
                     weight=cost,coefficient=approx,registered=actual,ok=int(valid))
            plans.append(row)
            if valid:pool[v]=row
        assert pool
        def pick(name,beta):return min(pool,key=lambda v:pool[v]['weight']+beta*pool[v][name])
        use={'balance':('dense',pick('coefficient',1)),'actual':('dense',pick('registered',1)),
            'power':('naf',pick('coefficient',8)),'actual_power':('naf',pick('registered',8)),
            'dyadic':('dynamic',pick('coefficient',1))}
        for v in (18,20):
            for mode in ('dense','naf'):use[mode+str(v)]=(mode,v)
        v22=max(v for v in full if v<=22 and plans[v-27]['cap']<P)
        use.update({'nearest22':('nearest',v22),'dense22':('dense',v22)})
        choices.append(dict(layer=l,role=role,head=j,h=h,**{k:v for k,(_,v) in use.items()}))
        ideal=rotate(Y0@w.T,0,A,C)
        eff=rotate(yf@w.T,h,A,C)
        cases={}
        def emit(tag,ref,t):
            err=t-ideal
            local=t-ref
            shift=ref-eff
            coords.append(dict(layer=l,role=role,head=j,h=h,mode=tag,sites=t.size,
              sse=float((err*err).sum()),peak=float(abs(err).max()),SSE_weight=float((shift*shift).sum()),
              local_sse=float((local*local).sum()),local_peak=float(abs(local).max()),
              changed=int(np.count_nonzero(t!=np.floor(ref+.5))),peak_code=int(abs(t).max())))
            cases[tag]=t.astype(float)
        z=product(26)
        emit('control',rotate(z,26,A,C),shaped(z,A,C))
        for v in sorted({v for _,v in use.values()}):
            info=plans[v-27]
            assert info['v']==v and info['cap']<P
            cap=info['cap']
            z=product(v)
            nu=max(0,int(ks[np.searchsorted(hi,cap)]))
            ans=np.empty((len(names),n,128),'<i8')
            meta=np.zeros((n,12),'<i8')
            dll.calc(n,z,A,C,v,cap,hi,ks,pr,len(hi),nu,ans,meta)
            at=(331*j+279*l+int(role=='k')*409)%n
            verify(z[at],v,A[at],C[at],ans[:,at],meta[at])
            ref=rotate(z,v,A,C)
            assert abs(ref-ans[0]).max()<.5000001
            if v==v22:
                assert v in (21,22)
                high=np.empty((7,n,128),'<i8')
                aux=np.empty((n,6),'<i8')
                u0=max(0,int(kb[np.searchsorted(hb,cap)]))
                y0=np.empty((n,128),float)
                dll.heads(n,z<<(22-v),z,A,C,v-10,u0,hb,kb,pb,len(hb),
                    cap-(4295<<(2*v-25)),high,y0,aux)
                assert np.array_equal(high[2],ans[0]) and abs(y0-ref).max()<1e-8
                emit('wide22',ref,high[4])
            for tag,(mode,t) in use.items():
                if t==v:
                    emit(tag,ref,ans[names.index(mode)])
                    heads.append(dict(layer=l,role=role,head=j,h=h,mode=tag,v=v,
                         cross=int(meta[:,6 if mode=='dense' else 7].sum()) if mode in ('dense','naf') else ''))
        answers.append((ideal,cases))
    return answers

exec(code[code.index('def measure('):code.index("save('summary'")])
for row in summary:
    if row['mode'] in ('control','nearest22','dense22'):
        oldrow=prior[str(row['h']),row['mode']]
        for k in row:
            if k!='mode':assert float(oldrow[k])==float(row[k]),(k,row[k],oldrow[k])
save('registration',plans)
save('choices',choices)
save('summary',summary)
print('done',len(plans),len(choices),len(summary))
