"""I0629, I0632. Price matched vocabularies at every recorded decision."""
import csv,hashlib,lzma,sys
import numpy as np
import tie_quality as data
from decoder_data import out,read,save,sha
from tie_quality import work,tag,model,n,v,names,T
if not __debug__:raise RuntimeError('enable checks')
bits=int(sys.argv[3])
# The previous exact step and ceiling functions check the original proof on import.
sys.argv[1:]=[str(work/'ffn'),'-',sys.argv[4]]
from cover import ceilroot,ceildiv,roots,norm,rn
from ceiling import lower
from tails import choose
assert bits in data.bits
meta=next(r for r in read('cover-summary') if r['model']==model and int(r['bits'])==bits)
data.traces={(r['history'],int(r['b'])):r for r in read('inputs'+tag+'-trace') if r['depth']==('24' if tag=='08' else '36')}
data.maxword=max(int(r['word']) for r in read('cover-summary') if r['model']==model)
M,E,peak=[int(meta[k]) for k in ('M','E','word')]
U=2**(bits+10);unit=8192
e0=ceilroot(ceildiv(n,12))
D=ceilroot(n)
W=np.empty((v,n),dtype='<i2');R=np.empty(v,dtype='<i8')
end=0
for r in read('cover-ranges'):
    if r['model']!=model:continue
    i,j=int(r['first']),int(r['first'])+int(r['rows'])
    assert i==end
    p=work/'ffn/embedding'/f"{model}-{r['offset']}-{r['stop']}.bf16"
    raw=p.read_bytes()
    assert sha(raw)==r['sha256']
    buf=(np.frombuffer(raw,'<u2').astype('<u4')<<16).view('<f4').reshape(j-i,n)
    w=rn(buf.astype(float),bits)
    assert abs(w).max()<=peak and (abs(2*w-4*(w//2)-1)==1).all()
    W[i:j]=w;R[i:j]=roots(np.sum(w*w,axis=1))
    end=j
del raw,buf,w
assert end==v and max(R)==int(meta['radius'])
B=(R+1)//2
def project(C,mode):
    t=len(C)
    result=np.empty((t,v),dtype='<i8' if mode=='score' else '<i4')
    assert n*peak*int(abs(C).max())<(2**53 if mode=='score' else 2**31)
    x=C.astype(float)
    for i in range(0,v,4096):
        j=min(v,i+4096)
        block=W[i:j]
        if mode=='center':block=block//2
        y=x@block.astype(float).T
        assert np.array_equal(y[:,[0,-1]],C@block[[0,-1]].astype('i8').T)
        result[:,i:j]=y
    return result
def stable(score):
    lim=np.partition(score,-20)[-20]
    selected=np.flatnonzero(score>=lim)
    return selected[np.argsort(-score[selected],kind='stable')[:20]]
def forecast(g,r,low,k,control):
    g0=g//unit
    def h(div):
        a=g0//np.maximum(1,div)
        a[(div==0)&(g0>=0)]=256
        return np.bincount(a.clip(0,256),minlength=257)
    pos=h(65536+e0*r)[::-1].cumsum()[::-1][1:]
    neg=h(e0*r).cumsum()[:-1]
    j=low+int(np.argmin((5*pos+13*neg)[low-1:]))
    if control:
        assert j==next(x for name,x,*_ in choose(g,r,low,k,e0,E) if name=='both')
    return j
def price(p,F,k,lo=0):
    assert p.min()>-2**28 and p.max()<2**28
    p=p.astype('i4')
    pos=np.count_nonzero(p<=F-65536)
    neg=np.count_nonzero(p>F)
    assert neg>=k
    if pos==0 or F<=lo:return (5*pos+13*neg-8*k,pos,neg,F)
    cost,a,b,x=lower(p-lo,F-lo,k)[1]
    return cost,a,b,x+lo
def scan(key):
    ids,_,allY=data.inputs(key)
    Y=allY[data.bits.index(bits)+1].copy()
    del allY,_
    check=np.load(data.home/(key+'.quality.npz'))
    assert np.array_equal(ids,check['target'])
    best=check['choice'][data.arms.index('both'+str(bits))]
    rows=[]
    for start in range(0,T,128):
        end=min(T,start+128)
        scores=project(Y[start:end],'score')
        for center in (False,True):
            plans=[];queries=[];ix={}
            for i,val in enumerate(scores):
                t=start+i;y=Y[t];z=(val+U//2)//U
                leaders=stable(z)
                assert leaders[0]==best[t]
                a=norm(y)
                low=max(1,ceildiv(a,(M-E)*unit))
                assert low<=256
                for k in (1,20):
                    top=leaders[:k]
                    cut=int(z[top[-1]])*U-U//2-1
                    g=cut-val
                    tick=forecast((2*g-D*a)//4 if center else g,B if center else R,low,k,i==0)
                    s=tick*unit
                    if (t,tick) not in ix:
                        ix[t,tick]=len(queries)
                        queries.append((y+s//2)//s)
                    plans.append((t,top,cut,tick,ix[t,tick]))
            C=np.stack(queries)
            assert abs(C).max()<=M
            prod=project(C,'center' if center else 'original')
            for t,top,cut,tick,u in plans:
                y=Y[t];k=len(top);q=C[u];s=tick*unit
                e=ceildiv(norm(y-s*q),s);m=norm(q)
                assert e<=E and m<=M
                val=scores[t-start]
                z=prod[u].astype('<i8')
                l1=int(abs(q).sum())
                assert l1<=D*m and l1<=n*65535
                c=int(q.sum())%4 if center else 0
                if center:
                    h=4*z+int(q.sum())
                    assert np.max(abs(h))<=2*6963200
                    assert np.all(abs(2*val-s*h)<=s*(4*e*B+l1))
                    p=(h-c)//4+e*B
                    F=(2*cut-s*(D*m+c))//(4*s)
                    A=(2*cut-s*(l1+c))//(4*s)
                    Z=min((2*cut-s*c)//(4*s),int(p[top].min())-1)
                    assert F<=A<=Z
                    tests=[('center',F),('absolute',A),('relaxed',Z)]
                else:
                    p=z+e*R
                    F=cut//s
                    tests=[('original',F)]
                for arm,f in tests:
                    assert np.all(p[top]>f)
                    if arm!='relaxed':assert not np.any((p<=f)&(val>cut))
                    cost,high,neg,L=price(p,f,k,min(0,F) if arm=='relaxed' else 0)
                    if arm!='relaxed':
                        assert min(0,f)<=L<=f and max(abs(f-int(p.min())),abs(L-int(p.max())))<2**23
                    if arm=='center':base=cost
                    if arm=='relaxed':assert cost<=base
                    rows.append(dict(history=key,t=t,k=k,arm=arm,step=tick,e=e,m=m,l1=l1,c=c,upper=f,ceiling=L,
                        high=high,outsiders=neg-k,bytes=cost))
            del prod
        del scores
    return rows
def summarize(key,rows):
    for k in (1,20):
        for arm in ('original','center','absolute','relaxed'):
            a=sorted([r for r in rows if r['arm']==arm and r['k']==k],key=lambda r:(r['history'],r['t']))
            assert len(a)==T*(len(names) if key=='all' else 1)
            b=np.array([r['bytes'] for r in a])
            if arm=='original':old=b
            if arm=='center':ctr=b
            height=4*len(a)
            residue=ceildiv(len(a),4) if arm!='original' else 0
            extra=height if arm=='absolute' else 0
            yield dict(model=model,b=bits,subset=key,k=k,arm=arm,n=len(a),positive=sum(r['high'] for r in a),
                outsiders=sum(r['outsiders'] for r in a),smaller=(b<old).sum(),tie=(b==old).sum(),median=np.median(b),
                p95=np.quantile(b,.95),p99=np.quantile(b,.99),peak=b.max(),list_B=b.sum(),ceiling_B=height,
                residue_B=residue,absolute_B=extra,total_B=b.sum()+height+residue+extra,
                from_center=(ctr-b).sum()-extra if arm!='original' else 0)
stem=f'price{tag}-q{bits}'
if __name__=='__main__':
    allrows=[];reports=[]
    for key in names:
        new=scan(key)
        allrows.extend(new)
        reports.extend(summarize(key,new))
        print(stem,key,*[r['total_B'] for r in reports[-8:]],flush=True)
    reports.extend(summarize('all',allrows))
    save(stem,reports)
    with lzma.open(out/(stem+'.csv.xz'),'wt',preset=3) as f:
        writer=csv.DictWriter(f,allrows[0],lineterminator='\n')
        writer.writeheader();writer.writerows(allrows)
    print(stem,'all',*[r['total_B'] for r in reports[-8:]],flush=True)
