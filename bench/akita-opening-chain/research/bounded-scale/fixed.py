"""I0513. Price and cross-check the new kernels at all original Q10 states."""
from pathlib import Path
import ctypes as ct,csv,math,sys,struct
import numpy as np
root,lib=map(Path,sys.argv[1:])
here=Path(__file__).resolve().parent
out=here.parents[1]/'results/bounded-scale'
sys.path.insert(0,str(here.parent/'attention'))
from measure import tensor
code=(here/'scan.py').read_text()
env={'ct':ct,'np':np,'math':math}
exec(code[code.index('pointer='):code.index('call.argtypes')],env)
call=ct.CDLL(str(lib.resolve())).forward
call.restype=None
call.argtypes=[ct.c_int]*3+[env['pointer']]*4+[env['longs']]
exec(code[code.index('fields='):code.index('stamp=')],env)
exec(code[code.index('def reference'):code.index('def build')],env)
old={(r['case'],int(r['step']),r['mode']):r for r in csv.DictReader(
    (out.parent/'reverse-scale/steps.csv').open()) if r['v']=='64'}
def save(name,rows):
    with (out/f'{name}.csv').open('w') as f:
        w=csv.DictWriter(f,rows[0],lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
rows=[]
for case in dict.fromkeys(k[0] for k in old):
    home=root/case if case.startswith('p') else root/'pnext'/case
    model=home/'model' if case.startswith('p') else home.parent/'model'
    p,r=struct.unpack_from('<II',(home/'request').read_bytes())
    t=p+r-1
    gain=np.fromfile(model,'<i4',28*2304+1024)
    data=np.memmap(home/'hints',mode='r',dtype='<i2')
    x=data[:t*1024].astype(np.int32).reshape(t,1024)
    data=data[t*1024:]
    prev=np.zeros_like(x)
    for i in range(57):
        start=(i//2)*2304+(i%2)*1280
        g=gain[start:start+1024]
        s=(x.astype(np.int64)**2).sum(1)
        j=int(s.argmax())
        target=x.astype(float)*g*(64/np.sqrt(4*s+4295))[:,None]
        for k,mode in enumerate(env['modes']):
            if k==0:continue
            buf=np.empty_like(x)
            tmp=prev.copy()
            info=np.zeros(len(env['fields']),np.int64)
            call(k,16,t,g,x,buf,tmp,info)
            rec=dict(zip(env['fields'],map(int,info),strict=True))
            assert np.array_equal(buf[j],env['reference'](k,x[j],g,16))
            err=buf-target
            score=float(np.sum(err*err))
            if mode in ('upper','dense','naf','mixed'):
                a=old[case,i,'reverse' if mode=='upper' else mode]
                assert abs(score-float(a['sse']))<1e-6
                for tag,key in [('energy','smax'),('y','peak_y'),('numerator','peak_num'),
                                ('high_q','shift_rows'),('forced','forced'),('index_bits','bits')]:
                    assert rec[tag]==int(a[key]),(case,i,mode,tag,rec[tag],a[key])
            rows.append(dict(case=case,step=i,mode=mode,rows=t,sites=x.size,**rec,sse=score,peak=float(abs(err).max())))
        prev=tmp
        if i<56:
            for _ in range(5 if i%2==0 else 1):w,data,_=tensor(data,t*1024)
            x+=w.astype(np.int32)
    print(case,len(rows),flush=True)
save('fixed',rows)
totals=[]
for case in [*dict.fromkeys(r['case'] for r in rows),'all']:
    for mode in env['modes'][1:]:
        sub=[r for r in rows if r['mode']==mode and case in ('all',r['case'])]
        a=dict(case=case,mode=mode)
        for f in ['rows','sites']+env['fields'][10:]:a[f]=sum(r[f] for r in sub)
        for f in ['peak']+env['fields'][:10]:a[f]=max(r[f] for r in sub)
        a['bytes']=a['index_bits']//8
        a['rms']=math.sqrt(sum(r['sse'] for r in sub)/a['sites'])
        totals.append(a)
save('fixed-summary',totals)
