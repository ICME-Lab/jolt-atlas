"""I0610. Fetch only model headers, three norm vectors and thin matched FFN panels."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import csv,hashlib,json,sys,urllib.request,urllib.error
import numpy as np
cache=Path(sys.argv[1])
cache.mkdir(parents=True,exist_ok=True)
local=Path(sys.argv[2])
out=Path(__file__).resolve().parents[2]/'results/qwen35-transfer'
out.mkdir(parents=True,exist_ok=True)
def sha(b):return hashlib.sha256(b).hexdigest()
def get(row):
    m,rev,n,h,layers,stem=row
    records=[]
    base=f'https://huggingface.co/Qwen/{m}/'
    if m=='Qwen3-0.6B':
        idx=None
        assert hashlib.file_digest((local/'model.safetensors').open('rb'),'sha256').hexdigest()=='f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b'
    else:
        with urllib.request.urlopen(base+f'raw/{rev}/model.safetensors.index.json',timeout=20) as r:
            idx=json.load(r)['weight_map']
    def read(file,start,end,key):
        assert 0<=start<end<=6*2**30 and end-start<=50*10**6
        if idx is None:
            with (local/file).open('rb') as stream:
                stream.seek(start)
                b=stream.read(end-start)
        else:
            f=cache/f'{rev}-{file}-{start}-{end}.bin'
            if not f.exists():
                url=base+f'resolve/{rev}/{file}'
                request=urllib.request.Request(url,headers={'Range':f'bytes={start}-{end-1}','Accept-Encoding':'identity'})
                with urllib.request.urlopen(request,timeout=120) as r:
                    assert r.status==206 and r.headers['Content-Range'].startswith(f'bytes {start}-{end-1}/'), (r.status,r.headers.get('Content-Range'))
                    b=r.read(end-start+1)
                assert len(b)==end-start
                f.write_bytes(b)
            b=f.read_bytes()
        assert len(b)==end-start
        records.append(dict(model=m,revision=rev,shard=file,tensor=key,start=start,end=end,sha256=sha(b)))
        return b
    headers={}
    def data(key,shape,rows=None):
        file='model.safetensors' if idx is None else idx[key]
        if file not in headers:
            b=read(file,0,262144,'header_prefix')
            z=8+int.from_bytes(b[:8],'little')
            assert 8<z<2**20
            if z>len(b):b+=read(file,len(b),z,'header_tail')
            headers[file]=(z,json.loads(b[8:z]))
        z,t=headers[file]
        d=t[key]
        assert d['dtype']=='BF16' and d['shape']==shape
        lo,hi=d['data_offsets']
        assert hi-lo==2*int(np.prod(shape))
        if rows:
            a,b=rows
            hi=lo+2*b*n
            lo+=2*a*n
            shape=[b-a,n]
        raw=read(file,z+lo,z+hi,key)
        bf=(np.frombuffer(raw,'<u2').reshape(shape).astype('<u4')<<16).view('<f4')
        assert np.isfinite(bf).all()
        return bf
    for i,L in enumerate((0,layers//2,layers-1)):
        prefix=f'{stem}.layers.{L}.'
        a=[0,(h-64)//2,h-64][i]
        b=a+64
        norm=data(prefix+'post_attention_layernorm.weight',[n]).astype(float)
        if m=='Qwen3.5-0.8B':norm+=1
        x=data(prefix+'mlp.up_proj.weight',[h,n],(a,b))*norm
        y=data(prefix+'mlp.down_proj.weight',[n,h])[:,a:b].astype(float).T.copy()
        np.savez(cache/f'{m}-{L}.npz',X=x,Y=y,layer=L,offset=a)
        print(m,L,a,round(abs(x).max(),5),round(abs(y).max(),5),flush=True)
    return records
models=[
    ('Qwen3-0.6B','c1899de289a04d12100db370d81485cdf75e47ca',1024,3072,28,'model'),
    ('Qwen3-4B-Instruct-2507','cdbee75f17c01a7cc42f958dc650907174af0554',2560,9728,36,'model'),
    ('Qwen3.5-0.8B','2fc06364715b967f1860aea9cf38778875588b17',1024,3584,24,'model.language_model')]
with ThreadPoolExecutor(3) as pool:
    records=[v for part in pool.map(get,models) for v in part]
with (out/'ranges.csv').open('w') as f:
    w=csv.DictWriter(f,records[0].keys(),lineterminator='\n')
    w.writeheader()
    w.writerows(records)
