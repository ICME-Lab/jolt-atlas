"""I0629. Assemble the three pinned 4B shards without copying the earlier spans."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys,hashlib,json,time,urllib.request
from decoder_data import read,save,sha,out
if not __debug__:raise RuntimeError('enable checks')
model='Qwen3-4B-Instruct-2507'
rev='cdbee75f17c01a7cc42f958dc650907174af0554'
url=f'https://huggingface.co/Qwen/{model}/resolve/{rev}/'
# https://huggingface.co/api/models/Qwen/Qwen3-4B-Instruct-2507/revision/cdbee75f17c01a7cc42f958dc650907174af0554?blobs=true
files={
'model-00001-of-00003.safetensors':(3957900840,'75311d91bb08cf0b882913da464a1e722a31fb44db35208663487efb7a3d8ed6'),
'model-00002-of-00003.safetensors':(3987450520,'0b48adbb1f60e901153d91907ba11ce63bd4b8b584482e730f48808d055dfba1'),
'model-00003-of-00003.safetensors':(99630640,'7dd39ccca5e4de123c74c14af44c9bf2eb75df33b4614382af0134528e060d5d'),
'tokenizer.json':(11422654,'aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4')}
def assemble(work,fetch=False):
    cache=work/'ffn';home=work/'four'
    home.mkdir(exist_ok=True)
    items={}
    ranges=[]
    for shard,(size,digest) in files.items():
        if shard=='tokenizer.json':
            ranges.append((shard,0,size,home/shard,None))
            continue
        spans=[]
        for table in ('ranges','cover-ranges','tied-ranges'):
            for r in read(table):
                if r['model']!=model:continue
                if table=='ranges':
                    if r['shard']!=shard:continue
                    assert r['revision']==rev
                    i,j=int(r['start']),int(r['end'])
                else:
                    if r['url']!=url+shard:continue
                    if table=='tied-ranges' and r['tensor']!='model.norm.weight':continue
                    i,j=int(r['offset']),int(r['stop'])
                p=cache/'embedding'/f'{model}-{i}-{j}.bf16' if table=='cover-ranges' else cache/f'{rev}-{shard}-{i}-{j}.bin'
                assert p.stat().st_size==j-i
                spans.append((i,j,p,r['sha256']))
        spans.sort()
        assert spans[0][0]==0
        prefix=spans[0][2].read_bytes()
        assert sha(prefix)==spans[0][3]
        origin=8+int.from_bytes(prefix[:8],'little')
        header=json.loads(prefix[8:origin])
        pos=origin
        for (a,b),k in sorted((meta['data_offsets'],k) for k,meta in header.items() if k!='__metadata__'):
            assert k.startswith('model.') and origin+a==pos and k not in items
            assert header[k]['dtype']=='BF16'
            pos=origin+b
            items[k]=(shard,origin+a,pos,header[k]['shape'])
        assert pos==size
        end=0
        for i,j,p,h in [*spans,(size,size,None,None)]:
            while end<i:
                stop=min(i,end+24*1024**2)
                ranges.append((shard,end,stop,home/f'{shard}-{end}-{stop}.bin',None))
                end=stop
            if end<j:
                ranges.append((shard,i,j,p,h))
                end=j
        assert end==size
    assert len(items)==398
    def get(span):
        shard,i,j,p,h=span
        if not p.is_file():
            assert fetch and h is None
            for attempt in range(7):
                try:
                    req=urllib.request.Request(url+shard+('','?download=true')[attempt%2],
                        headers={'Accept-Encoding':'identity','Range':f'bytes={i}-{j-1}'})
                    with urllib.request.urlopen(req,timeout=80) as res:
                        if res.status==206:
                            assert res.headers['Content-Range']==f'bytes {i}-{j-1}/{files[shard][0]}'
                        else:assert res.status==200 and i==0 and j==files[shard][0]
                        data=res.read(j-i+1)
                    assert len(data)==j-i
                    tmp=p.with_suffix('.part')
                    tmp.write_bytes(data);tmp.replace(p)
                    break
                except Exception as e:
                    print(shard,i,attempt,type(e).__name__,getattr(e,'code',''),flush=True)
                    if attempt==6:raise
                    time.sleep(2**attempt)
        raw=p.read_bytes()
        assert len(raw)==j-i
        d=sha(raw)
        if h:assert d==h
        return dict(shard=shard,start=i,stop=j,source='prior' if h else 'four',sha256=d)
    receipts=[]
    with ThreadPoolExecutor(4) as pool:
        for i,r in enumerate(pool.map(get,ranges)):
            receipts.append(r)
            if i%32==0:print(i,len(ranges),flush=True)
    for shard,(size,digest) in files.items():
        total=hashlib.sha256()
        end=0
        for f,i,j,p,_ in ranges:
            if f!=shard:continue
            data=p.read_bytes()
            assert i<=end<j
            if i<end:assert data[:end-i]==prev[i-end:]
            total.update(data[end-i:])
            end=j;prev=data
        assert end==size and total.hexdigest()==digest
    if (out/'four-ranges.csv').is_file():
        assert [{k:str(v) for k,v in r.items()} for r in receipts]==read('four-ranges')
    else:
        assert fetch
        save('four-ranges',receipts)
    def weights(prefix):
        for key,(shard,lo,hi,shape) in items.items():
            if not key.startswith(prefix):continue
            chunks=[]
            pos=lo
            for f,i,j,p,_ in ranges:
                if f!=shard or not i<=pos<j:continue
                with p.open('rb') as handle:
                    handle.seek(pos-i)
                    chunks.append(handle.read(min(j,hi)-pos))
                pos=min(j,hi)
                if pos==hi:break
            data=b''.join(chunks)
            assert len(data)==hi-lo
            yield key[len(prefix):],shape,data
    return weights,receipts
if __name__=='__main__':
    _,rows=assemble(Path(sys.argv[1]),True)
    print(len(rows),sum(r['stop']-r['start'] for r in rows if r['source']=='four'),'new bytes')
