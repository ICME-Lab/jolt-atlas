"""I0523. Original BF16 folded into each projection. No inference samples."""
from pathlib import Path
import csv,sys,hashlib,math,json
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'virtual-mlp'))
from diagonal import needed,narrow
model_id='f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b'
names=['self_attn.q_proj','self_attn.k_proj','self_attn.v_proj','mlp.gate_proj','mlp.up_proj']
def read(root):
    f=root/'model.safetensors'
    with f.open('rb') as r:
        assert hashlib.file_digest(r,'sha256').hexdigest()==model_id
        r.seek(0)
        n=int.from_bytes(r.read(8),'little')
        h=json.loads(r.read(n))
    def raw(key):
        a=h[key+'.weight']
        assert a['dtype']=='BF16'
        x=np.memmap(f,'<u2','r',offset=8+n+a['data_offsets'][0],shape=tuple(a['shape']))
        return (x.astype('<u4')<<16).view('<f4')
    return raw

def pack(raw,e):
    q=np.ldexp(raw,e)
    shifts=needed(q)
    # Products of two BF16 values and powers of two are exact here.
    s=narrow(q.astype(float),shifts)
    a=s.astype('<i4')<<shifts
    assert int(abs(a).max())<(1<<25) and shifts.max()<=15
    h=hashlib.sha256()
    h.update(shifts)
    h.update(s)
    return a,s,shifts,h.hexdigest()

def grid(raw,b):return np.floor(np.ldexp(raw.astype(float),b)+.5).astype('<i4')
def limit(h):
    R=32<<h
    return R+16+(R+16383)//16384

def envelope(a,h):
    assert a.shape[1]==1024 and int(abs(a).max())<1<<25
    sq=(a.astype('<i8')**2).sum(axis=1)
    return np.fromiter((math.isqrt(limit(h)**2*int(x)) for x in sq),'<i8')

def save(out,name,data):
    with (out/(name+'.csv')).open('w') as f:
        w=csv.DictWriter(f,data[0],lineterminator='\n')
        w.writeheader()
        w.writerows(data)

def audit(root,out):
    raw=read(root)
    weights,heads,virtual,direct=[],[],[],[]
    for i in range(28):
        def get(s):return raw(f'model.layers.{i}.'+s)
        op=abs(grid(get('self_attn.o_proj'),12))
        down=abs(grid(get('mlp.down_proj'),12))
        assert max(op.max(),down.max())<32768
        cap={}
        for name in names:
            g=get('input_layernorm' if name.startswith('self') else 'post_attention_layernorm')
            w=get(name)*g
            shape=([(h,26) for h in (8,9,10)] if name.startswith('self') else
                  [(8,16),(8,18),(8,20),(8,24),(10,24)] if 'gate' in name else
                  [(8,18),(8,20),(8,22),(8,26),(10,26)])
            for h,v in shape:
                a,s,e,digest=pack(w,v-h)
                z=cap[name,h,v]=envelope(a,h)
                diff=w.astype(float)-np.ldexp(a.astype(float),h-v)
                err=math.sqrt(np.square(diff).sum()/np.square(w.astype(float)).sum())
                weights.append(dict(layer=i,op=name,h=h,v=v,bits=v-h,count=a.size,nonzero=np.count_nonzero(a),
                          after=int(abs(s.astype(np.int32)).max()),max_effective=int(abs(a).max()),
                          shifted=int(np.count_nonzero(e)),shift_peak=int(e.max()),bound=int(z.max()),
                          relative=err,sha256=digest))
        def bound(name,h,v,b):
            return (cap[name,h,v]+(1<<(b-1)))>>b
        def against(a,z):
            assert int(a.max())*len(z)*int(z.max())<2**63
            return int((a@z).max())
        for h in (8,9,10):
            q,k,v=[bound(n,h,26,16) for n in names[:3]]
            # Every KV group serves two consecutive query heads.
            peaks=np.repeat(v.reshape(8,128),2,axis=0).reshape(2048)
            M=against(op,peaks)
            rad=max(sum(int(t)**2 for t in y) for y in np.concatenate([q,k]).reshape(-1,128))
            heads.append(dict(layer=i,h=h,L=limit(h),q=q.max(),k=k.max(),v=v.max(),
                         head=rad,scaled=32*rad+4295,max_sum=M,
                         max_mass_bits=((1<<63)//M).bit_length()-1,
                         **{f'p{p}':M<<p for p in (14,16,18,20)}))
        for h in (8,10):
            b=bound(names[3],h,24,16)
            u=bound(names[4],h,26,16)
            z=np.array([(int(x)*int(y)+128)//256 for x,y in zip(b,u)],dtype=np.int64)
            M=against(down,z)
            direct.append(dict(layer=i,h=h,gate=b.max(),up=u.max(),product=z.max(),max_sum=M,
                    max_mass_bits=((1<<63)//M).bit_length()-1,
                    **{f'p{p}':M<<p for p in (14,16,18,20)}))
        for v,f in [(18,8),(20,8),(20,10),(22,8)]:
            z=cap[names[4],8,v]
            M=against(down,z)
            virtual.append(dict(layer=i,h=8,v=v,f=f,p=v+f-10,L=limit(8),up=z.max(),
                   M=M,label_limit=(1<<63)//M,real_limit=((1<<63)//M)/(1<<f),
                   cap32=M*(32<<f),cap16=M*(16<<f)))
        if i%4==3:print(i+1,flush=True)
    for name,rows in [('weights',weights),('heads',heads),('direct',direct),('virtual',virtual)]:
        save(out,name,rows)
    # The last gain stays diagonal and the tied matrix unchanged.
    g=grid(raw('model.norm'),10)
    W=raw('model.embed_tokens')
    peak=0
    for offset in range(0,len(W),1024):
        chunk=grid(W[offset:offset+1024],10)
        peak=max(peak,int(abs(chunk).max()))
    save(out,'tied',[dict(h=h,L=limit(h),gain=abs(g).max(),embedding=peak,
        product=int(abs(g).max())*limit(h),cap=int(abs(g).max())*limit(h)*peak*32) for h in (8,9,10)])
    print('weights',len(weights),'heads',len(heads),'ffn',len(direct),len(virtual))
if __name__=='__main__':audit(*map(Path,sys.argv[1:]))
