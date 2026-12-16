"""I0422. Replay a two-word fractional clock against the I0421 probe."""
from pathlib import Path
import sys, csv
import numpy as np

src, out = map(Path,sys.argv[1:])
F,S = 2**32,2**31

def dump(name, items):
    with (out / (name+'.csv')).open('w') as f:
        w = csv.DictWriter(f,items[0],lineterminator='\n')
        w.writeheader()
        w.writerows(items)

def pair(x):
    f,e = np.frexp(x)
    m = np.floor(f*65536+.5).astype('int64')
    return np.where(m==65536,32768,m),e-1+(m==65536)

def code(C,e,B,T,u):
    E = e+u
    p = C*T
    mark = T>=B
    assert np.all(mark==(p>=S))
    cap = (E>=4) | ((E==3)&mark)
    d = np.clip(-E-2,0,33)
    ds = np.clip(d,1,31)
    N = (p << (31-ds)) + (1<<30)
    assert np.all((N>=59)&(N<=2**62))
    U = N >> 31
    r = N-S*U
    assert np.all((0<=r)&(r<S))
    inc = np.select([cap,d==0,d==32,d>32],[16*F,p << np.clip(E+2,0,5),mark,0],U)
    expect = np.minimum(16*F,np.floor(np.ldexp(p,E+2)+.5))
    assert np.all(inc==expect)
    return inc,d,cap

def points():
    X = np.arange(-32768,32768)
    y = np.logaddexp(0, X/1024)
    yield 'table',y,*pair(y)
    for j in range(7):
        a = np.arange(32768,65536)<<j
        x = np.union1d(a,a+(1<<j)-1)
        yield 'tail',np.logaddexp(0,x/1024),x>>j,np.full(len(x),j+5)

axes = list(points())
def sweep(C,e,B,c):
    result = {}
    for zone,y,T,u in axes:
        inc,d,sat = code(C,e,B,T,u)
        err = np.abs(inc/F-np.minimum(16,c*y))
        assert np.all(err <= c*y/21000 + 2**-36+2**-33)
        for k,v in dict(total=len(y),shift=((0<d)&(d<=31)).sum(),use_mark=(d==32).sum(),
                        tiny=(d>32).sum(),zero=(inc==0).sum(),sat=sat.sum()).items():
            key=zone+'_'+k
            result[key]=result.get(key,0)+int(v)
        result[zone+'_max']=max(result.get(zone+'_max',0),float(err.max()))
    return result

rates = list(csv.DictReader((src/'rates.csv').open()))
biases = [a for a in csv.DictReader((src/'bias.csv').open()) if a['p']=='59']
assert len(rates)==len(biases)==1728
R = np.arange(4096,dtype='int64') * (F//4096)
def table(b):
    return np.floor(32*np.exp2((np.arange(2**b)+.5)/2**b)+.5).astype('int64')
t11,t16=table(11),table(16)
assert np.all((t11[0]==32)&(t11[-1]==64)) and t16[0]==32 and t16[-1]==64
def sim(inc,n,table):
    z = int(inc)*n + R
    jump,rem = np.divmod(z,F)
    step = F//len(table)
    return np.where(jump<=12,np.ldexp(table[R//step]/table[rem//step],-jump),0.)

memo,heads,probe,summary = {},[],[],[]
for row,b in zip(rates,biases):
    hdr = {k:row[k] for k in ('model','layer','head')}
    assert all(b[k]==v for k,v in hdr.items())
    C,e,B,c = int(row['C']),int(row['e']),int(row['B']),float(row['c'])
    if c not in memo:
        memo[c]=sweep(C,e,B,c)
    heads.append(hdr|memo[c])
    x = int(b['x'])+32768
    _,_,T,u = axes[0]
    inc = int(code(C,e,B,T[x:x+1],u[x:x+1])[0][0])
    z = hdr | dict(inc=inc,diff=abs(inc/F-float(b['inc'])))
    for tag,n in [('one',int(b['n'])),('long',2**20)]:
        ref = float(b[tag+'_ref'])
        for bits,t in [(11,t11),(16,t16)]:
            y = sim(inc,n,t)
            err = np.abs(y-ref)
            pre = tag+str(bits)
            z |= {pre+'_start':err[0],pre+'_changed':int(y[0]!=float(b[tag+'_state'])),
                  pre+'_mean':np.mean(err),pre+'_max':np.max(err)}
    probe.append(z)

for model in sorted({a['model'] for a in heads}):
    rows=[a for a in heads if a['model']==model]
    trial=[a for a in probe if a['model']==model]
    diag = dict(model=model,n=len(rows))
    for k in rows[0]:
        if k not in hdr:
            diag[k]=(max if k.endswith('_max') else sum)(r[k] for r in rows)
    diag['frozen']=sum(a['inc']==0 for a in trial)
    diag['diff']=max(a['diff'] for a in trial)
    for k in trial[0]:
        if k not in hdr and k not in ('inc','diff'):
            fn = max if k.endswith(('_start','_max')) else sum if k.endswith('_changed') else np.mean
            diag[k]=fn([r[k] for r in trial])
    summary.append(diag)
    print(model,diag['table_zero'],diag['tail_zero'],diag['frozen'],diag['diff'])
    for key in ['one11','one16','long11','long16']:
        print(key,*[diag[key+'_'+p] for p in ('start','changed','mean','max')])
dump('range',heads)
dump('bias',probe)
dump('summary',summary)
