"""Round-aware absolute product bound, using the same registered binary words."""
from registered import *
import ctypes as ct
root,out,lib=map(Path,sys.argv[1:])
raw=read(root)
packed=ct.CDLL(str(lib)).packed
packed.argtypes=[ct.c_int]*3+[ct.c_void_p]*4
packed.restype=None
pins={(int(r['layer']),r['op'],int(r['h']),int(r['v'])):r['sha256']
      for r in csv.DictReader((out/'weights.csv').open())}
P=2**64-59
room=P-2**60-1
signed=2**63-1
B=1<<16
rows=[]
selected=[]
down=[]
def weighted(D,k):
    assert int(D.sum(1).max())<1<<26 and k.min()>=0 and k.max()<1<<62
    v=D.astype(float)
    terms=[]
    for j in (0,26,52):
        z=v@((k>>j)&((1<<26)-1)).astype(float)
        assert z.max()<1<<53
        terms.append(z.astype(int))
    return [int(x)+(int(y)<<26)+(int(z)<<52) for x,y,z in zip(*terms)]

def mixed(D,u,g,L):
    def gram(x):
        # Absolute partial sums bounded by Cauchy on the full row norms.
        a=x.astype(float)
        y=(a@a.T).astype(np.int64)
        sq=(x.astype(np.int64)**2).sum(1)
        assert max(abs(int(t)) for t in sq)<1<<53
        assert np.array_equal(y.diagonal(),sq) and np.array_equal(y,y.T)
        s=[0,10,327,965,1197,2054,3071]
        assert np.array_equal(y[np.ix_(s,s)],x[s].astype(np.int64)@x[s].astype(np.int64).T)
        return y
    a,b=gram(u),gram(g)
    peak=int(abs(a).max())*int(abs(b).max())
    m=int(D.sum(1).max())
    shift=max(0,(peak*m).bit_length()-52)
    while m*((peak+(1<<shift)-1)>>shift)>=2**53:shift+=1
    w=np.empty(a.shape,float)
    packed(3072,3,shift,*(x.ctypes.data for x in (a,b,a,w)))
    assert int(w.max())*m<2**53 and w.min()>=0
    q=np.ix_([0,255,1971,2789,3071],[10,800,1576,2847])
    assert np.array_equal(w[q],(abs(a[q].astype(object)*b[q])+(1<<shift)-1)//(1<<shift))
    v=(D.astype(float)@w).astype(np.int64)
    assert v.min()>=0 and v.max()<1<<53
    out=[]
    for d,y in zip(D,v):
        z=sum(map(int,d.astype(object)*y))<<shift
        out.append(math.isqrt(z*L**4))
    return out,shift

def audit(layer,h,gp,v,f,mode,p,D,G,U):
    gate,gb=G
    up,ub=U
    q=1<<(gp-f)
    assert int(ub.max())*((int(gb.max())+q//2)//q)<1<<62
    a=(gb+q//2)//q
    if mode=='direct':
        assert gp==24 and f==8 and v==26
        t=(((ub+B//2)//B)*a+128)//256
    else:
        assert v+f+2==p+12
        t=ub*a
    shift=p if mode=='direct' else 0
    naive=[z<<shift for z in weighted(D,t)]
    use=[j for j,z in enumerate(naive) if z>signed]
    actual=naive.copy()
    if use:
        amps,k=mixed(D[use],up,gate,limit(h))
        for j,amp in zip(use,amps):
            d=D[j].astype(np.int64)
            c=int(d@ub)
            if mode=='direct':
                e=int(d@gb)
                z=(amp+32768*(c+e)+(2**30+2**39)*int(d.sum()))>>40
            else:
                z=(amp+(q//2)*c)//q
            actual[j]=min(naive[j],z<<shift)
            selected.append(dict(layer=layer,h=h,gp=gp,v=v,f=f,mode=mode,p=p,j=j,shift=k,
                naive=naive[j],gram=amp,upper=z<<shift,best=actual[j],
                base_ok=int(actual[j]<=room),signed_ok=int(actual[j]<=signed)))
    val=max(actual)
    rows.append(dict(layer=layer,h=h,gp=gp,v=v,f=f,mode=mode,p=p,scaled_mass=shift,
        naive=max(naive),try_rows=len(use),best=val,worst=actual.index(val),
        fail=sum(z>room for z in actual),beyond_signed=sum(z>signed for z in actual),
        before_scale=val>>shift,max_product=int(t.max()),
        digest=hashlib.sha256((','.join(map(str,actual))+'\n').encode()).hexdigest()))

for layer in range(28):
    def get(key):return raw(f'model.layers.{layer}.'+key)
    gain=get('post_attention_layernorm')
    D=abs(grid(get('mlp.down_proj'),12))
    assert int(D.max())<32768 and int(D.sum(1).max())<2**26
    table={}
    for name in names[3:]:
        w=get(name)*gain
        for h,v in ([(8,16),(8,18),(8,24),(10,24)] if 'gate' in name else
                    [(8,18),(8,20),(8,22),(8,26),(10,26)]):
            a,_,_,digest=pack(w,v-h)
            assert digest==pins[layer,name,h,v]
            table[name,h,v]=a,envelope(a,h)
    for h in (8,10):
        audit(layer,h,24,26,8,'direct',20,D,table[names[3],h,24],table[names[4],h,26])
    for v,f in [(18,8),(20,8),(20,10),(22,8)]:
        for gp in (16,18):
            audit(layer,8,gp,v,f,'virtual',v+f-10,D,table[names[3],8,gp],table[names[4],8,v])
    if layer%4==3:print('layers',layer+1,'gram',len(selected),flush=True)
save(out,'uncapped',rows)
save(out,'refined',selected)
for key in dict.fromkeys((r['h'],r['gp'],r['v'],r['f']) for r in rows):
    s=[r for r in rows if (r['h'],r['gp'],r['v'],r['f'])==key]
    a=max(s,key=lambda r:r['best'])
    print(key,a['layer'],a['worst'],a['best'],sum(r['fail'] for r in s),sum(r['beyond_signed'] for r in s))
