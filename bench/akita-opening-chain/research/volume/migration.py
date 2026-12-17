"""Restore the measured Qwen manifest on the new mount and read it back."""
from pathlib import Path
import hashlib,json,os,shutil,subprocess as sp,tarfile,tempfile,time
import prepare

def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,"sha256").hexdigest()
def migrate(mount,out):
    if not __debug__ or os.geteuid()==0:raise RuntimeError('unprivileged worker required')
    origin=json.loads(Path('objects.json').read_bytes())
    files=origin['files']
    assert set(origin['names'])=={'akita-qwen3-v1','akita-maverick-v1'}
    assert len(files)==12 and sum(p['size'] for p in files.values())==3436771091
    assert mount.is_dir() and not mount.is_symlink()
    slots={}
    for k in files:
        path=Path(k)
        assert not path.is_absolute() and '..' not in path.parts and path.as_posix()==k
        slots[k]=mount/k
        assert not any((mount/p).is_symlink() for p in (path,*path.parents))
    def match(k,p):
        return p.is_file() and not p.is_symlink() and p.stat().st_size==files[k]['size'] and digest(p)==files[k]['sha256']
    def put(k,p):
        assert match(k,p),k
        dst=slots[k];dst.parent.mkdir(exist_ok=True,parents=True)
        if dst.exists():
            assert match(k,dst),k
            return
        tmp=mount/('import-'+str(time.time_ns()))
        shutil.copyfile(p,tmp)
        assert match(k,tmp),k
        tmp.rename(dst)
    start=time.monotonic()
    bf,=[k for k in files if k.endswith('.safetensors')]
    weights,=[k for k in files if k.endswith('/tiles.bin')]
    embed,=[k for k in files if k.startswith('q10-embedding-')]
    with tempfile.TemporaryDirectory(dir=Path.cwd()) as folder:
        root=Path(folder)
        with tarfile.open('cache.tar') as cache:
            assert sorted(cache.getnames())==sorted(origin['saved'])
            for k in origin['saved']:
                assert cache.getmember(k).isfile()
                p=root/'cache-entry'
                with cache.extractfile(k) as src,p.open('wb') as dst:shutil.copyfileobj(src,dst)
                put(k,p)
        plans={digest(p):p for p in Path('.').glob('*.setup')}
        for k in files:
            if k.startswith('stack-word-v1/'):put(k,plans[files[k]['sha256']])
        raw=slots[bf]
        if not raw.exists():
            rev='c1899de289a04d12100db370d81485cdf75e47ca'
            url=f'https://huggingface.co/Qwen/Qwen3-0.6B/resolve/{rev}/model.safetensors'
            tmp=root/'model.safetensors'
            with tmp.open('xb') as f:
                sp.run(['curl','-fsSL','--proto','=https','--retry','2','--max-time','120',url],
                       stdout=f,timeout=210,check=True)
            assert digest(tmp)==prepare.CHECKPOINT
            put(bf,tmp)
            raw=tmp
        print("restored BF16 and cache",round(time.monotonic()-start,4),flush=True)
        if not slots[weights].exists():
            prepare.convert(raw,root/'model')
            put(weights,root/'model/tiles.bin')
        if not slots[embed].exists():
            with slots[weights].open('rb') as f:(root/'embedding').write_bytes(f.read(files[embed]['size']))
            put(embed,root/'embedding')
    rows=[]
    for k,p in slots.items():
        t=time.monotonic()
        assert match(k,p),k
        rows.append(dict(name=k,bytes=files[k]['size'],sha256=files[k]['sha256'],
                         old_s=files[k]['s'],new_s=round(time.monotonic()-t,6)))
    assert {p.relative_to(mount).as_posix() for p in mount.rglob('*') if p.is_file()}==set(files)
    (out/'copied.json').write_text(json.dumps(rows,indent=2)+'\n')
    print("restored and verified",len(rows),sum(r['bytes'] for r in rows),round(time.monotonic()-start,4),flush=True)
