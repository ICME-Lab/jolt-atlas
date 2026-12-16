"""I0421. Exhaust the central logit table and test both endpoints of every tail bin."""
import csv, math, sys
from pathlib import Path
import numpy as np

src, out = map(Path, sys.argv[1:])
F = 2**59
M = 2**20
H = 32
S = np.floor(H * np.exp2((np.arange(2048) + .5) / 2048) + .5).astype(int)
assert S[0] == H and S[-1] == 2*H and np.all(np.diff(S) >= 0)
assert np.all(np.abs(S - H * np.exp2((np.arange(2048)+.5)/2048)) < .5)
def dump(name, rows):
    with (out / (name + '.csv')).open('w') as f:
        w = csv.DictWriter(f, rows[0], lineterminator='\n')
        w.writeheader()
        w.writerows(rows)

def pair(x):
    f, e = np.frexp(x)
    m = np.floor(f * 65536 + .5).astype('int64')
    return np.where(m == 65536, 32768, m), e - 1 + (m == 65536)

def probes():
    yield 'table', np.arange(-32768, 32768), None
    for j in range(7):
        a = np.arange(32768,65536) << j
        yield 'tail', np.union1d(a,a+(1 << j)-1), j

tables = []
for zone, X, j in probes():
    y = np.logaddexp(0, X/1024)
    if j is None:
        T, u = pair(y)
    else:
        T, u = X >> j, np.full(len(X),5+j)
    y1 = np.ldexp(T.astype(float), u-15)
    assert np.all((32768 <= T) & (T < 65536))
    assert np.all(np.abs(y1-y) <= y/(65536 if j is None else 32768) + 2**-46)
    tables.append((zone, X, y, T, u))

def tick(C, e, B, T, u):
    E = e+u
    mark = T >= B
    assert np.all(mark == (C*T >= 2**31))
    key = T-B+65536*(1-mark)
    assert np.all((0 <= key) & (key < 65536))
    sat = (E >= 4) | ((E == 3) & mark)
    d = np.clip(-29-E,0,17)
    U = (T + ((1 << d) >> 1)) >> d
    if (d > 0).any():
        ok = (d > 0) & (d <= 16)
        v = ((T+(1 << d)//2) << np.maximum(16-d,0)) - (U << 16)
        assert np.all((0 <= v[ok]) & (v[ok] < 65536)) and not U[d==17].any()
    # C*U has at most 32 bits of significance. Integer-valued ldexp is exact.
    z = np.ldexp(C*U, np.maximum(E+29,0))
    assert np.all(sat == (z >= 16*F))
    return np.minimum(z,16*F)/F, E, sat

def sweep(c):
    C, e = map(int,pair(c))
    B = (2**31 + C-1)//C
    assert -8 <= e <= 8 and 32769 <= B <= 65536
    assert abs(math.ldexp(C, e-15)-c) <= c/65536
    assert c*np.logaddexp(0.,-32769/1024) < 2**-36 and c*4096 > 16
    rec = dict(c=c,C=C,e=e,B=B)
    for zone, X, y, T, u in tables:
        z, E, sat = tick(C,e,B,T,u)
        diff = np.abs(z-np.minimum(16,c*y))
        uncapped = (c*y < 16) & ~sat
        live = (c*y < 13) | (z < 13)
        assert np.all(diff <= c*y/21000 + 2**-36)
        assert np.all((c*y)[sat] > 15.99)
        counts = dict(n=len(X),tiny=(E < -29).sum(),zero=(z == 0).sum(),
                      cap=sat.sum(),e3=(E==3).sum(),extra=((E==3)&sat).sum(),
                      cap_diff=(sat != (c*y>=16)).sum())
        for k, v in counts.items():
            r = zone+'_'+k
            rec[r] = rec.get(r,0)+int(v)
        for k, err in [('abs', diff),('live', diff*live),
                       ('rel',(uncapped & (c*y >= 2**-20))*diff/(c*y))]:
            r = zone+'_'+k
            i = int(err.argmax())
            if rec.get(r,-1) < err[i]:
                rec[r] = err[i]
                rec[r+'_x'] = X[i]
    return rec

def sim(rate, n):
    w, f = divmod(round(rate*F)*n,F)
    if w > 12:
        return 0.
    return math.ldexp(H / int(S[f >> 48]),-w)

rows, held, summary = [], [], []
memo = {}
for srcrow in csv.DictReader(src.open()):
    r = {k:srcrow[k] for k in ('model','layer','head')}
    c = math.exp(float(srcrow['log_a'])) / math.log(2)
    if c not in memo:
        memo[c] = sweep(c)
    ans = memo[c]
    rows.append(r|ans)
    dt = float(srcrow['dt'])
    x = math.floor(dt*1024+.5)
    assert -32768 <= x < 32768
    i = x+32768
    _,_,q,T,u = tables[0]
    z = tick(ans['C'],ans['e'],ans['B'],T[i:i+1],u[i:i+1])[0][0]
    true = float(srcrow['bits_zero'])
    ref = c*q[i]
    n = max(1,min(M,math.floor(1/true)))
    for p in (8,12,16,20,59):
        inc = z if p==59 else math.floor(min(16,ref)*2**p+.5)/2**p
        item = r | dict(dt=dt,x=x,p=p,true=true,grid=ref,inc=inc,
                        loss=abs(inc-min(true,16)),frozen=int(inc==0),n=n)
        for tag, h in [('one',n),('long',M)]:
            a = math.exp2(-true*h)
            b = math.exp2(-inc*h)
            f = sim(inc,h)
            item |= {tag+'_ref':a, tag+'_rate':b, tag+'_state':f,
                     tag+'_logerr':abs(a-b),tag+'_err':abs(a-f)}
        held.append(item)
for model in sorted({r['model'] for r in rows}):
    sel = [r for r in rows if r['model']==model]
    print(model,len(sel),'unique c',len({r['c'] for r in sel}),flush=True)
    for zone in ('table','tail'):
        print(zone,{k: (max if k in ('abs','live','rel') else sum)(a[zone+'_'+k] for a in sel)
                    for k in ('n','cap','extra','zero','cap_diff','abs','live','rel')},flush=True)
    for p in (8,12,16,20,59):
        h = [a for a in held if a['model']==model and a['p']==p]
        s = dict(model=model,p=p,n=len(h),bias_changes=sum(a['x'] != 1024*a['dt'] for a in h),
                 frozen=sum(a['frozen'] for a in h))
        for k in ('loss','one_logerr','one_err','long_logerr','long_err'):
            v = [a[k] for a in h]
            s |= {k+'_mean':np.mean(v),k+'_max':max(v),k+'_gt01':sum(i>.01 for i in v)}
        summary.append(s)
        print(p,s['bias_changes'],s['frozen'],*[round(s[k],9) for k in
            ('one_logerr_mean','one_logerr_max','one_err_mean','one_err_max','long_err_max')])
dump('rates',rows)
dump('bias',held)
dump('summary',summary)
