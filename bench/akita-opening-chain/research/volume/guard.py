"""Stop one study worker after collection, delete only after 20 minutes stopped."""
import contextlib, datetime as dt, fcntl, json, os, re, subprocess as sp, sys, time
from pathlib import Path

if not __debug__:raise RuntimeError("assertions required")
IDLE = 1200

def stamp():
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds')

def cli(*args):
    proc = sp.run(['runpodctl', *args], capture_output=True, timeout=22)
    if proc.returncode:
        raise RuntimeError("RunPod request failed")
    if args[1] in ('list','get'):
        return json.loads(proc.stdout)

@contextlib.contextmanager
def locked(p):
    with (p/'hold.lock').open('a') as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        yield

def read(p):
    return json.loads((p/'lease.json').read_text())

def save(p,r):
    tmp=p/'lease.tmp'
    tmp.write_text(json.dumps(r))
    tmp.replace(p/'lease.json')

def owned(p,r):
    assert re.fullmatch(r'grid-[a-f0-9]{12}',p.name)
    old=json.loads((p/'before').read_text())
    ids=[v['id'] for v in cli('pod','list','--all') or [] if v['name']==p.name]
    if not ids:return None
    ident,=ids
    assert ident not in old
    if (p/'id').exists():assert ident==(p/'id').read_text().strip()
    v=cli('pod','get',ident)
    assert (v['id'],v['name'])==(ident,p.name)
    assert v['networkVolumeId']==r['volume'] and v['volumeInGb']==0
    if not (p/'id').exists():(p/'id').write_text(ident)
    return v

def exited(v):
    return v['desiredStatus']=='EXITED' and v['runtimeStatus']=='stopped'

def arm(p,run,volume,work,prev=None):
    # Start independent observation before exposing the new generation to a launcher.
    with locked(p):
        prior=read(p) if (p/'lease.json').exists() else None
        if prior:
            assert prior['state']=='idle' and prior['run']!=run
            assert exited(owned(p,prior)) and prior['volume']==volume
        now=time.time()
        r=dict(run=run,volume=volume,work=str(work.resolve()),state='busy',
               start=now,until=now+1200)
        if prev is not None:
            assert prior['since']==prev
            r.update(state='idle',since=prev)
        elif prior:
            assert now<prior['since']+IDLE
            r.update(resumed_from=prior['since'])
        assert re.fullmatch('[a-z0-9-]+',run)
        with (p/f'guard-{run}.log').open('xb') as log:
            proc=sp.Popen([sys.executable,'-Bu',str(Path(__file__).resolve()),str(p.resolve()),run],
                          stdin=sp.DEVNULL,stdout=log,stderr=sp.STDOUT,start_new_session=True)
            for _ in range(80):
                if proc.poll() is not None:raise RuntimeError('guard failed')
                if log.tell()>0:break
                time.sleep(.05)
            assert log.tell()>0
            save(p,r)
        return r

def tick(p,run):
    # Hold this same lock until a stop/delete request has returned. A reuser must
    # still see its own Pod stopped after acquiring the lock in arm().
    with locked(p):
        r=read(p)
        if r['run']!=run or r['state'] in ('absent','released'):return None
        now=time.time()
        observe=False
        if r['state']=='busy':
            work=Path(r['work'])
            done=work/'fetch.done'
            if now<r['until'] and not (done.exists() and done.stat().st_mtime>=r['start']):
                # A lost controller may leave a stopped Pod before the active deadline.
                # The current run's output rules out stale status during startup.
                log=work/'driver.log'
                if not log.is_file() or log.stat().st_mtime<r['start']:return 2
                if now<r.get('probe',0):return 2
                r['probe']=now+30
                save(p,r)
                observe=True
        v=owned(p,r)
        if observe and (v is None or not exited(v)):return 2
        if v is None:
            r.update(state='absent',end=now)
            (p/'key').unlink(missing_ok=True)
            save(p,r)
            print(stamp(),'absent',flush=True)
            return None
        if r['state']=='busy':
            if not exited(v):
                if v['desiredStatus']!='EXITED':
                    print(stamp(),'stop requested',flush=True)
                    cli('pod','stop',v['id'])
                return 2
            since=r.get('resumed_from',time.time()) if not (Path(r['work'])/'started').exists() else time.time()
            r.update(state='idle',since=since)
            save(p,r)
            print(stamp(),'stopped',flush=True)
        elif not exited(v):
            # An uncoordinated external start revokes the previous owner's authority.
            r['state']='released'
            save(p,r)
            print(stamp(),'external state change',flush=True)
            return None
        remaining=r['since']+IDLE-time.time()
        if remaining>0:return min(30,remaining)
        assert r['state']=='idle' and exited(v)
        print(stamp(),'delete after idle',int(time.time()-r['since']),flush=True)
        cli('pod','delete',v['id'])
        return 3

def collected(p,run,work):
    (work/'fetch.done').touch()
    for _ in range(36):
        r=read(p)
        assert r['run']==run
        if r['state'] in ('idle','absent'):return r['state']
        if _ in (4,14,24):tick(p,run)
        time.sleep(1)
    raise RuntimeError('stop pending under guard')

if __name__=='__main__':
    print(stamp(),'watching',flush=True)
    while True:
        try:
            delay=tick(Path(sys.argv[1]),sys.argv[2])
            if delay is None:break
        except Exception as exc:
            print(stamp(),'retry',type(exc).__name__,flush=True)
            delay=10
        time.sleep(max(.25,delay))
