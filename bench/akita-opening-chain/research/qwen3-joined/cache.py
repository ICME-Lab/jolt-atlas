"""Stage the pinned BF16 checkpoint on the existing volume alongside the comparison."""
import concurrent.futures, hashlib, json, os, shutil, sys, time, urllib.request
from pathlib import Path
from pinned import model,rev,url,files
def stage(mount):
    folder=mount/(model+'-'+rev)
    folder.mkdir(exist_ok=True)
    def fetch(name):
        t=time.perf_counter()
        length,key=files[name]
        path=folder/name
        tmp=folder/(name+'.incoming')
        if path.is_file() and path.stat().st_size==length:
            with path.open('rb') as f:
                if hashlib.file_digest(f,'sha256').hexdigest()==key:
                    return ['reused',length,time.perf_counter()-t]
        if shutil.disk_usage(mount).free<length+6*2**30:return ['space']
        for retry in range(2):
            try:
                hasher=hashlib.sha256()
                with urllib.request.urlopen(url+name,timeout=30) as resp,tmp.open('wb') as sink:
                    assert resp.status==200
                    while b:=resp.read(4*2**20):
                        sink.write(b)
                        assert sink.tell()<=length
                        hasher.update(b)
                        if time.perf_counter()-t>260:raise TimeoutError()
                    assert sink.tell()==length and hasher.hexdigest()==key
                tmp.replace(path)
                return ['cached',length,time.perf_counter()-t]
            except Exception as e:
                tmp.unlink(missing_ok=True)
                if retry or time.perf_counter()-t>200:return [type(e).__name__]
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        return dict(zip(files,pool.map(fetch,files)))
if __name__=='__main__':
    assert __debug__ and os.geteuid()!=0
    result=stage(Path('/workspace/akita-qwen3-v1'))
    Path('results/shards.json').write_text(json.dumps(result,indent=2)+'\n')
