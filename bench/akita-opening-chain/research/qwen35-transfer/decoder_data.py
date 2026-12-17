"""I0628. Fill only missing language tensor spans after the first-layer study."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import csv,hashlib,json,sys,time,urllib.request
if not __debug__:raise RuntimeError('enable checks')
model='Qwen3.5-0.8B'
rev='2fc06364715b967f1860aea9cf38778875588b17'
out=Path(__file__).resolve().parents[2]/'results/qwen35-transfer'
def read(name):return list(csv.DictReader((out/(name+'.csv')).open()))
def save(name,rows):
    with (out/(name+'.csv')).open('w') as f:
        w=csv.DictWriter(f,rows[0],lineterminator='\n')
        w.writeheader();w.writerows(rows)
def sha(x):return hashlib.sha256(x).hexdigest()
def decoder(work,fetch=False):
    cache=work/'ffn'
    store=work/'decoder'
    store.mkdir(exist_ok=True)
    train=read('trained-sources')[0]
    url=train['url']
    assert url.startswith('https://huggingface.co/Qwen/'+model+'/resolve/'+rev+'/')
    shard=url.rsplit('/',1)[-1]
    def path(i,j):return cache/f'{rev}-{shard}-{i}-{j}.bin'
    known={}
    def add(i,j,file,digest):
        i,j=int(i),int(j)
        assert i<j and j-i==file.stat().st_size
        assert known.setdefault(i,(j,file,digest))==(j,file,digest)
    for r in read('ranges'):
        if r['model']==model:add(r['start'],r['end'],path(r['start'],r['end']),r['sha256'])
    for r in read('cover-ranges'):
        if r['model']==model:
            i,j=r['offset'],r['stop']
            assert r['url']==url
            add(i,j,cache/'embedding'/f'{model}-{i}-{j}.bf16',r['sha256'])
    add(train['start'],train['stop'],work/'first-layer'/train['name'],train['sha256'])
    tail=next(r for r in read('tied-ranges') if r['model']==model and r['tensor'].endswith('model.norm.weight'))
    hi=int(tail['stop'])
    add(tail['offset'],hi,path(tail['offset'],hi),tail['sha256'])
    prefix=known[0][1].read_bytes()
    assert sha(prefix)==known[0][2]
    origin=8+int.from_bytes(prefix[:8],'little')
    header=json.loads(prefix[8:origin])
    items=sorted((origin+r['data_offsets'][0],origin+r['data_offsets'][1],k,r)
        for k,r in header.items() if k.startswith('model.language_model.'))
    assert len(items)==320 and items[0][0]==origin and items[-1][1]==hi
    assert all(a[1]==b[0] for a,b in zip(items,items[1:]))
    spans=[];end=0
    for i,(j,file,digest) in sorted(known.items()):
        while end<i:
            stop=min(i,end+24*1024**2)
            spans.append((end,stop,store/f'{end}-{stop}.bin',None))
            end=stop
        if end<j:
            spans.append((i,j,file,digest))
            end=j
    assert end==hi
    expected=read('decoder-ranges') if (out/'decoder-ranges.csv').is_file() else None
    def get(entry):
        i,j,file,digest=entry
        if not file.exists():
            assert fetch and digest is None
            for t in range(5):
                try:
                    req=urllib.request.Request(url+('','?download=true')[t%2],
                        headers={'Accept-Encoding':'identity','Range':f'bytes={i}-{j-1}'})
                    with urllib.request.urlopen(req,timeout=80) as response:
                        assert response.status==206 and response.headers['Content-Range'].startswith(f'bytes {i}-{j-1}/')
                        data=response.read(j-i+1)
                    assert len(data)==j-i
                    temp=file.with_suffix('.part')
                    temp.write_bytes(data);temp.replace(file)
                    break
                except Exception:
                    if t==4:raise
                    time.sleep(2**t)
        body=file.read_bytes()
        assert len(body)==j-i
        h=sha(body)
        if digest:assert digest==h
        return dict(start=i,stop=j,source='prior' if digest else 'decoder',sha256=h)
    with ThreadPoolExecutor(3) as pool:receipts=list(pool.map(get,spans))
    if expected is not None:
        assert [{k:str(v) for k,v in r.items()} for r in receipts]==expected
    else:
        assert fetch
        save('decoder-ranges',receipts)
    def tensors(keys=None):
        if keys is not None:
            for start,stop,key,info in items:
                if not keys(key):continue
                cursor=start
                buf=[]
                for i,j,file,_ in spans:
                    if not i<=cursor<j:continue
                    bound=min(stop,j)
                    with file.open('rb') as f:
                        f.seek(cursor-i)
                        buf.append(f.read(bound-cursor))
                    cursor=bound
                    if cursor==stop:break
                b=b''.join(buf)
                assert len(b)==stop-start
                yield key,info,b
            return
        # Verify the overlap between the header slice and the first embedding slice.
        parts=iter(spans)
        left,right,file,_=next(parts)
        chunk=file.read_bytes()
        for start,stop,key,info in items:
            cursor=start
            blocks=[]
            while cursor<stop:
                if cursor==right:
                    left,right,file,_=next(parts)
                    assert left<=cursor<right
                    nxt=file.read_bytes()
                    if left<cursor:assert nxt[:cursor-left]==chunk[-(cursor-left):]
                    chunk=nxt
                bound=min(stop,right)
                blocks.append(chunk[cursor-left:bound-left])
                cursor=bound
            b=b''.join(blocks)
            assert len(b)==stop-start
            yield key,info,b
    return tensors,receipts
if __name__=='__main__':
    tensors,rows=decoder(Path(sys.argv[1]),True)
    h=hashlib.sha256()
    for key,info,raw in tensors():h.update(raw)
    print(len(rows),sum(r['stop']-r['start'] for r in rows if r['source']=='decoder'),h.hexdigest())
