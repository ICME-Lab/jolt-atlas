"""Exact I0273 code and storage counts. No candidate model is built."""
import csv, functools, math, sys, io, subprocess, os
from pathlib import Path
here=Path(__file__).resolve().parent
out,work,akita=map(lambda s:Path(s).resolve(),sys.argv[1:])
out.mkdir(exist_ok=True,parents=True)
base=here.parent.parent
if not __debug__: raise RuntimeError("checks required")
def save(file,header):
    w=csv.writer((out/(file+'.csv')).open('w',buffering=1),lineterminator='\n')
    w.writerow(header.split())
    return w.writerow
def bits(a,b=1):
    if not a:return "infinite"
    assert a>0 and b>0
    return round(math.log2(b)-math.log2(a),4)
@functools.lru_cache(None)
def bound(n,p,q):
    if q==0:return 1,n-1,'exact'
    def ok(b):
        return (math.comb(n+p,n-1+b)<<144) <= q**b
    lo,hi=0,p+1
    while lo+1<hi:
        t=(lo+hi)//2
        if ok(t):hi=t
        else:lo=t
    b=hi
    assert ok(b) and not ok(b-1) and b<=p
    return b,n-2+b,bits(math.comb(n+p,n-1+b),q**b)
def check(n,m,p,q,k0,k1):
    k=k0+k1
    assert n*k1==p*k0 and n%k0==0
    b,z,setup=bound(n,p,q)
    den=(n+p)**k
    if (z**k <<128)>den:return
    # Maximize the product over integer bucket zero counts by balancing.
    a,r=divmod(z,k)
    tight=a**(k-r)*(a+1)**r
    assert tight*k**k<=z**k
    t=2 if q else 4
    assert q!=512 or p*m<2**40
    return [b,z,setup,bits(z**k,den),bits(tight,(n//k0)**k),k0,k1,n//k0,
            k0+t*k1,(k0+t*k1)*m*2,p*m*t*2,p*n*m,k1*n*m]
rows=save('rates','shape n m Q P b max_zeros setup_bits sample_bits tight_bits systematic parity bucket symbols selected_B parity_B dense_register_terms dense_regenerate_terms')
best=save('comparison','shape n m Q mode P b max_zeros setup_bits sample_bits tight_bits systematic parity bucket symbols selected_B parity_B dense_register_terms dense_regenerate_terms')
for name,n,m in [('maverick-gu',16384,24*128*5120),('maverick-down',5120,24*128*8192),
                 ('qwen-gu',6144,28*1024),('qwen-down',1024,28*3072)]:
    for q in (64,512,0):
        for a,d in [(1,2),(1,1),(2,1)]:
            p=a*n//d
            live=[]
            for k0 in range(1,n+1):
                if n%k0 or k0% d:continue
                ans=check(n,m,p,q,k0,k0*a//d)
                if ans:
                    live.append(ans)
                    break
            if not live:continue
            rows([name,n,m,q,p]+live[0])
            if p==n:
                k=128 if q else 64
                fixed=check(n,m,n,q,k,k)
                assert fixed
                best([name,n,m,q,'equal',p]+fixed)
                best([name,n,m,q,'least',p]+live[0])
print("Integer bounds checked for both models.")
src=work/'src/bin'
src.mkdir(parents=True,exist_ok=True)
cargo=(base/'Cargo.toml').read_text().replace('path = "akita/',f'path = "{akita}/').replace('opt-level = 1','opt-level = 3')
(work/'Cargo.toml').write_text('\n'.join(x for x in cargo.splitlines() if 'default-run' not in x)+'\n')
(work/'Cargo.lock').write_bytes((base/'Cargo.lock').read_bytes())
config=(here.parent/'causal/layouts.rs').read_text().split('fn measure<')[0].replace('use std::fs;','')
body=(here.parent/'layer-groups/plan.inc').read_text()
for w in [13,16]:
    (src/f'coded{w}.rs').write_text(config.replace('atlas_state_s16',f'atlas_coded_w{w}')+
        body.replace('type C = Signed<13>',f'type C = Signed<{w}>'))
env=dict(os.environ,RAYON_NUM_THREADS='1',RUST_MIN_STACK='67108864')
target=Path(env.get('CARGO_TARGET_DIR',work/'target'))
subprocess.run(['cargo','+1.99.1','build','--manifest-path',str(work/'Cargo.toml'),'--bins',
                '--release','--locked','--jobs','2'],env=env,check=True)
plans=save('plans','case width group count log polys digits partials packed images responses first recursive setup commit_B payload_B catalog_B geometry')
mapped=save('cuts','case log polys block_basis inner_digits block_words first payload_B terminal_B global_split_B global_read_B layer_split_B layer_read_B')
fail=save('rejections','case width log polys error')
def run(name,w,n,m,c=1):
    r=subprocess.run([str(target/'release'/f'coded{w}'),str(n),str(m),str(m),str(c)],
                     env=env,capture_output=True,text=True,timeout=300)
    rec=list(csv.reader(io.StringIO(r.stdout)))
    if r.returncode:
        fail([name,w,n,m,' '.join(r.stderr.split())[:200]])
        print('refused',name,n,m,flush=True)
        return
    for row in rec:plans([name,w]+row)
    last=rec[-1]
    assert len(last)==16
    if name not in ['six','rs']:return
    width,D,S,P,B,h,basis,rank,_,_=map(int,last[-1].split('/'))
    assert D*P*B==2**n and width==m
    # Contiguous inner fragments. Always charge the full A image per
    # nonempty intersection with a slot, even if a full block is covered.
    k,t=(128,2) if name=='six' else (64,4)
    def charge(layers):
        full=live=0
        for N,A in [(16384,5120),(5120,8192)]:
            count=24//layers
            size=layers*128*A
            blocks=2**n//B
            period=math.lcm(size,blocks)
            assert (1+t)*k*size*count%period==0
            # If the block straddles staggered rows, charge both pieces.
            hits=(period//size + period//blocks-1)*((1+t)*k*size*count//period)
            live+=hits*D*rank*8
            full+=hits*(N//k)*D*rank*8
        return full,live
    mapped([name,n,m,basis,h,D*P,last[9],last[13],16*m]+list(charge(24))+list(charge(1)))
run('full',13,30,373)
run('other',13,30,13)
run('Y',16,18,1)
run('U',16,18,1,24)
run('U1',16,18,1)
for name,k,t in [('six',128,2),('rs',64,4)]:
    amount=(1+t)*k*39*2**20
    for n in range(27 if k==128 else 26,16,-1):
        assert amount%2**n==0
        run(name,16,n,amount//2**n)
    print('done',name,flush=True)
