"""Check tied output scales with final BF16 gains and small slices of the same embedding."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import csv,hashlib,json,math,sys,urllib.request
import numpy as np
if not __debug__:raise RuntimeError('enable checks')
cache,local=map(Path,sys.argv[1:])
out=Path(__file__).resolve().parents[2]/'results/qwen35-transfer'
def read(name):return list(csv.DictReader((out/(name+'.csv')).open()))
def save(name,rows):
    with (out/(name+'.csv')).open('w') as f:
        w=csv.DictWriter(f,rows[0],lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
def sha(b):return hashlib.sha256(b).hexdigest()
def fetch(shape):
    name=shape['model'];n=int(shape['H']);v=int(shape['vocab'])
    offset=int(name.startswith('Qwen3.5-'))
    base='model.'+('language_model.' if offset else '')
    headers={}
    records=[]
    for row in read('ranges'):
        if row['model']!=name or row['tensor']!='header_prefix':continue
        file=row['shard'];rev=row['revision']
        if file=='model.safetensors':
            with (local/file).open('rb') as f:buf=f.read(262144)
        else:buf=(cache/f'{rev}-{file}-0-262144.bin').read_bytes()
        assert sha(buf)==row['sha256']
        end=8+int.from_bytes(buf[:8],'little')
        assert end<=len(buf)
        for key,d in json.loads(buf[8:end]).items():headers[key]=file,end,d
    def bf(key,rows,begin=0):
        file,end,d=headers[base+key+'.weight']
        assert d['dtype']=='BF16' and d['shape']==([n] if key=='norm' else [v,n])
        start=end+d['data_offsets'][0]+2*n*begin
        stop=start+2*n*rows
        assert start<stop<=end+d['data_offsets'][1] and stop-start<=2**21
        url=f'https://huggingface.co/Qwen/{name}/resolve/{rev}/{file}'
        if file=='model.safetensors':
            with (local/file).open('rb') as f:
                f.seek(start)
                data=f.read(stop-start)
        else:
            path=cache/f'{rev}-{file}-{start}-{stop}.bin'
            if not path.exists():
                req=urllib.request.Request(url,headers={'Range':f'bytes={start}-{stop-1}','Accept-Encoding':'identity'})
                with urllib.request.urlopen(req,timeout=90) as f:
                    assert f.status==206 and f.headers['Content-Range'].startswith(f'bytes {start}-{stop-1}/')
                    data=f.read(stop-start+1)
                assert len(data)==stop-start
                path.write_bytes(data)
            data=path.read_bytes()
        assert len(data)==stop-start
        records.append(dict(model=name,tensor=base+key+'.weight',first=begin,rows=rows,
                            offset=start,stop=stop,sha256=sha(data),url=url))
        return (np.frombuffer(data,'<u2').astype('<u4')<<16).view('<f4').astype(float).reshape(rows,n)
    gamma=bf('norm',1)[0]+offset
    emb=np.concatenate([bf('embed_tokens',256,i) for i in [0,v//2-128,v-256]])
    assert np.isfinite(gamma).all() and np.isfinite(emb).all()
    np.savez(cache/f'{name}-tied.npz',gain=gamma,embed=emb)
    return records
shapes=[s for s in read('shape') if s['tied']=='1']
with ThreadPoolExecutor(3) as pool:
    save('tied-ranges',[u for a in pool.map(fetch,shapes) for u in a])
def ceilroot(k):return 1+math.isqrt(int(k)-1)
def grid(x,p):return np.floor(np.ldexp(x,p)+.5).astype('<i8')
res=[]
for shape in shapes:
    m=shape['model'];n=int(shape['H'])
    with np.load(cache/f'{m}-tied.npz') as data:
        y=data['gain']
        w=data['embed']
    # F4091 strict tangent. 4*e^2 >= n. No measured norms enter the universal floor.
    a=(n*(2*1024**2+2*1024+1)-1)//2
    radius=ceilroot(a)
    e=(ceilroot(n)+1)//2
    for bits in range(8,14):
        g=grid(y,bits)
        G=int(abs(g).max())
        W=grid(w,bits)
        err=np.linalg.norm(g/2**bits-y)/np.linalg.norm(y)
        ew=np.linalg.norm(W/2**bits-w)/np.linalg.norm(w)
        step=(G*radius+(1024-e)*8192-1)//((1024-e)*8192)
        w2=np.sum(W**2,axis=1)
        cap=(G*radius+(1<<21)*1024)**2
        res.append(dict(model=m,width=n,bits=bits,gain_max=float(abs(y).max()),gain_word_max=G,
                        gain_escape=int(np.sum((g< -32768)|(g>32767))),gain_error=err,
                        H_bound=radius,E_bound=e,max_step_units=step,residual_cap=cap,
                        nonnegative_lift=int(cap<(1<<64)-59),sample_rows=len(w),sample_embed_abs=int(abs(W).max()),
                        sample_W_radius=ceilroot(w2.max()),sample_W_gt2048=int(np.sum(w2>2048**2)),
                        sample_embedding_error=ew,prefix_saving_per_target=2*n-12))
        if bits==10:print(m,res[-1],flush=True)
save('tied-gains',res)
