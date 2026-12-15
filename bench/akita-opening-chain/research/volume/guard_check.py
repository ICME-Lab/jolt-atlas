"""Offline checks with a simulated RunPod client. No cloud calls."""
from pathlib import Path
import tempfile
import guard as g

assert __debug__
with tempfile.TemporaryDirectory() as name:
    p=Path(name)/'grid-000000000000'
    p.mkdir()
    (p/'before').write_text('["prior"]')
    (p/'id').write_text('ours')
    running=dict(desiredStatus='RUNNING',runtimeStatus='running')
    stopped=dict(desiredStatus='EXITED',runtimeStatus='stopped')
    vm=dict(id='ours',name=p.name,networkVolumeId='storage',volumeInGb=0,**running)
    calls=[]
    def fake(*a):
        if a[1]=='list':return [vm] if vm else []
        assert a[2]=='ours'
        if a[1]=='get':return vm
        calls.append(a[1])
        if a[1]=='stop':vm.update(stopped)
        elif a[1]=='delete':vm.clear()
        else:raise ValueError
    g.cli=fake
    t=1
    g.time.time=lambda:t
    r=dict(run='a',volume='storage',state='busy',work=str(p),start=t,until=t+1200)
    g.save(p,r)
    (p/'started').touch()
    check=lambda:g.tick(p,'a')
    t=1200
    assert check() and not calls
    t=1201
    assert check() and calls==['stop']
    assert check() and g.read(p)['state']=='idle'
    t=2400.999
    assert check() and calls==['stop']
    t=2401
    assert g.tick(p,'old') is None and calls==['stop']
    vm.update(running)
    assert check() is None and g.read(p)['state']=='released'
    assert calls==['stop']
    g.save(p,r|dict(run='b',start=t,until=t+1200))
    (p/'fetch.done').touch()
    assert check() is None
    check=lambda:g.tick(p,'b')
    for key,bad in [('id','wrong'),('id','prior'),('networkVolumeId','wrong'),('volumeInGb',1)]:
        good=vm[key]
        vm[key]=bad
        try:check()
        except AssertionError:pass
        else:raise RuntimeError(key)
        vm[key]=good
    assert calls==['stop']
    assert check() and check() and calls==['stop','stop']
    t+=1199
    assert check() and len(calls)==2
    t+=1
    assert check() and calls==['stop','stop','delete']
    assert check() is None and g.read(p)['state']=='absent'
    print('passed timeout, fetch, 1199.999 s hold, 1200 s expiry, stale owner, external restart, identity checks, deletion confirmation')

    # After an independent early stop, the owner never reports collection.
    vm.update(id='ours',name=p.name,networkVolumeId='storage',volumeInGb=0,**running)
    (p/'fetch.done').unlink()
    (p/'driver.log').write_text('active')
    calls.clear()
    g.save(p,r|dict(run='c',start=t,until=t+1200))
    check=lambda:g.tick(p,'c')
    assert check() and not calls
    t+=121
    assert check() and not calls and g.read(p)['state']=='busy'
    vm.update(stopped)
    t+=30
    assert check() and not calls and g.read(p)['since']==t
    prior=t
    t+=300
    # A refused restart has no startup or collection artifacts from a previous run.
    (p/'started').unlink()
    (p/'driver.log').unlink()
    (p/'fetch.done').touch()
    g.save(p,r|dict(run='d',start=t,until=t+1200,resumed_from=prior))
    assert check() is None
    check=lambda:g.tick(p,'d')
    assert check() and g.read(p)['since']==prior and not calls
    t=prior+1199
    assert check() and not calls
    t+=1
    assert check() and calls==['delete']
    assert check() is None and g.read(p)['state']=='absent'
    print('passed silent active Pod, independent early stop, missing controller, refused restart and expiry on original clock')
