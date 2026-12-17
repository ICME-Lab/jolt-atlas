"""I0575. Check all O and Down tiles, pointwise lifts and the earlier public inputs."""
from pathlib import Path
import csv, hashlib, math, struct, sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'folded-prefix'))
import registered as reg
if not __debug__: raise RuntimeError('enable assertions')
checkpoint,work,out=map(Path,sys.argv[1:])
def read(name):
    with (out.parent/(name+'.csv')).open() as f:return list(csv.DictReader(f))
def sha(a):return hashlib.sha256(a).hexdigest()
def peak(x):return max(-int(x.min()),int(x.max()))
def signed(x):return max(-int(x.min())-1,int(x.max())).bit_length()+1
def split(x):
    a=reg.grid(x,12)
    q=(a+4)>>3
    r=a-8*q
    assert r.min()>=-4 and r.max()<=3 and peak(q)<1<<25
    return q,r
def absolute(w,a):
    # Absolute dot products with exact nonnegative limbs, one per output coordinate.
    w=abs(w).astype(float)
    k=25
    assert int(w.sum(axis=1).max())*max(peak(a)>>k,1<<k)<1<<53
    h=w@(a>>k).astype(float)
    l=w@(a%(1<<k)).astype(float)
    r=[(int(x)<<k)+int(y) for x,y in zip(h,l,strict=True)]
    return np.array(r,dtype='<i8')
def integer_sums(a):
    v=[int(x) for x in a]
    return sum(v),sum(x*x for x in v)
def measure(a):
    r=dict(lo=int(a.min()),hi=int(a.max()),bits=signed(a),nnz=np.count_nonzero(a))
    for k in (4,6,8,9,10,11,12):
        z=1<<(k-1)
        r['outside'+str(k)]=int(np.count_nonzero((a< -z)|(a>=z)))
    return r
prior={(int(t['layer']),t['op'],int(t['b'])):t['sha256'] for t in read('level-history/digests')}
heads=[t for t in read('folded-prefix/heads') if t['h']=='10']
ffn=[t for t in read('level-ffn/layers') if tuple(t[k] for k in 'EudfsL')==('24','9','9','5','3','1')]
proof=read('vocabulary-blocks/weights')[0]
raw=reg.read(checkpoint)
W=np.memmap(work.parent/'vocabulary-proof/private/W','<i2','r',shape=(151936,1024))
assert sha(W)==proof['embedding']
em=raw('model.embed_tokens')
for j in range(0,len(W),1024):assert np.array_equal(W[j:j+1024],reg.grid(em[j:j+1024],10))
del em
cap0=abs(W.astype('<i4')).max(axis=0).astype('<i8')<<24
cap=cap0.copy()
rows,tiles,sizes,inner=[],[],[],[]
allcaps=[]
hashes=hashlib.sha256()
assert len(heads)==len(ffn)==28
def max_at(t):return int(t.max())
def tile(l,op,w,u):
    assert w.shape==(1024,len(u)) and peak(w)<1<<15 and u.min()>=0
    for i in range(0,len(u),1024):
        a=w[:,i:i+1024].T.copy(order='C').astype('<i2')
        v=u[i:i+1024]
        tiles.append(dict(index=149+len(tiles),layer=l,op=op,piece=i//1024,
            **measure(a),u_cap=max_at(v),u_bits=signed(v),weight_sha256=sha(a),cap_sha256=sha(v)))
        hashes.update(a)
        a.tofile(file)
    allcaps.append(u)
with (work/'weights').open('wb') as file:
    for l,(att,ff) in enumerate(zip(heads,ffn,strict=True)):
        assert l==int(att['layer'])==int(ff['layer'])
        def get(op):return raw(f'model.layers.{l}.'+op)
        def checked(op,x,b=0):
            assert sha(x)==prior[l,op,b]
            return x
        gain=get('post_attention_layernorm')
        a,b,g,u,d='self_attn.v_proj','self_attn.o_proj','mlp.gate_proj','mlp.up_proj','mlp.down_proj'
        V=checked(a,reg.pack(get(a)*get('input_layernorm'),16)[0],16)
        O=reg.grid(checked(b,get(b)),12)
        G=checked(g,reg.pack(get(g)*gain,10)[0],10)
        U0,U1=split(checked(u,get(u)*gain))
        D0,D1=split(checked(d,get(d)))
        assert (signed(U0),signed(D0))==(int(ff['base_up']),int(ff['base_down']))
        for name,z in [('V',V),('G',G),('U0',U0),('U1',U1)]:
            inner.append(dict(layer=l,op=name,**measure(z),sha256=sha(z)))
        v=(reg.envelope(V,10)+32768)>>16
        assert max_at(v)==int(att['v'])
        y=np.repeat(v.reshape(8,128),2,axis=0).reshape(-1)<<12
        gm=reg.envelope(G,8)
        f8=(gm+512)>>10
        f5=(gm+4096)>>13
        u0,u1=reg.envelope(U0,8),reg.envelope(U1,8)
        assert max_at(u0)*max_at(f8)+max_at(u1)*max_at(f5)<1<<53
        s,t=u0*f8+u1*f5,u0*f5
        tile(l,'O',O,y)
        tile(l,'D0',D0,s)
        tile(l,'D1',D1,t)
        A=absolute(O,y)
        B,C=absolute(D0,s),absolute(D1,t)
        assert max_at(B)+max_at(C)<1<<62
        assert max_at(A)==int(att['max_sum'])<<12 and max_at(B+C)==int(ff['cap'])
        assert max_at(cap)+max_at(A)+max_at(B+C)<1<<62
        cap+=A+B+C
        l1,sq=integer_sums(cap)
        rows.append(dict(layer=l,V=max_at(v),gate=max_at(gm),up0=max_at(u0),up1=max_at(u1),
              up0_bits=signed(U0),up1_bits=signed(U1),O=max_at(A),D0=max_at(B),D1=max_at(C),
              FFN=max_at(B+C),prefix_max=max_at(cap),prefix_l1=l1,prefix_l2_squared=sq,
              prefix_l2_floor=math.isqrt(sq),prefix_sha256=sha(cap)))
        if l%7==6:print(l+1,max_at(cap),hashes.hexdigest(),flush=True)
ucap=np.concatenate(allcaps)
assert ucap.shape==(224*1024,) and len(tiles)==224 and (work/'weights').stat().st_size==224*1024*1024*2
ucap.tofile(work/'bounds')
upper=sum(t['O']+t['FFN'] for t in rows)+(2048<<24)
P=(1<<64)-59
assert int(cap.max())<=upper==300305610814952319<1<<59
assert upper+(1<<56)<P and (1<<59)+32786*(1<<48)+(1<<47)<P
words=[dict(vocabulary=sha(W),tail=hashes.hexdigest(),tail_bytes=(work/'weights').stat().st_size,
        caps=sha(ucap),coarse=upper,coordinate=max_at(cap),embedding=max_at(cap0),unmasked_words=ucap.size,
        source_bits=sum(int(z).bit_length()+1 for z in ucap),source_bytes_per_time=ucap.size*8)]
for t in read('tied-terminal/sources'):
    src=(work.parent/'tied-terminal/public'/t['item']).read_bytes()
    assert sha(src)==t['source_sha256']
    i,p,n=struct.unpack_from('<III',src)
    live=p+n-1
    assert i==int(t['item']) and live==int(t['inputs']) and n==int(t['targets'])
    ids=np.frombuffer(src,'<u4',live,12)
    offset=12+4*(live+1)
    vs=np.frombuffer(src,'<i8',live,offset)
    X,D=np.frombuffer(src,'<i8',offset=offset+8*live).reshape(2,live,1024)
    assert int(vs.min())>=1<<16 and max_at(vs)<=1<<48
    assert peak(X)<1<<56 and peak(D)<1<<59 and (abs(D)<=cap-cap0).all()
    assert np.array_equal(X-D,W[ids].astype('<i8')<<24)
    short=src[:-D.nbytes]
    sizes.append(dict(item=i,live=live,targets=n,before=len(src),without_D=len(short),removed=D.nbytes,
           input_i64=live*ucap.size*8,X=peak(X),D=peak(D),short_sha256=sha(short)))
assert len(sizes)==64 and sum(t['live'] for t in sizes)==22956 and sum(t['targets'] for t in sizes)==17375
for name,data in [('model',words),('inner',inner),('tiles',tiles),('prefix',rows),('histories',sizes)]:reg.save(out,name,data)
print(words[0])
for op in ('O','D0','D1'):
    part=[t for t in tiles if t['op']==op]
    print(op,len(part),min(t['lo'] for t in part),max(t['hi'] for t in part),
          max(t['u_bits'] for t in part),*[sum(t['outside'+str(b)] for t in part) for b in (6,8,9,10,11,12)])
print('histories',*(sum(t[k] for t in sizes) for k in ('before','without_D','removed','input_i64')))
