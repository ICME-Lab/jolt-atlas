"""Exact causal integer stress test for the innovation energy criterion."""
import csv
from fractions import Fraction as Q
from pathlib import Path

out = Path(__file__).resolve().parents[2] / 'results' / 'band-energy'
out.mkdir(exist_ok=True)


def report(name, rows):
    with (out / (name + '.csv')).open('w') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def trace(w, h, m, count):
    # K=L in one coordinate, beta=1, gain one and no initial state.
    # All other coordinates can be appended as zeros. Positive ties go up.
    log = []
    hist = []
    energy = 0
    for e in range(count + 1):
        events = [(h, 0)]
        if e < count:
            events.append((m, 4096 * (-1) ** e))
        for s, v in events:
            p = (1 << e) * s
            den = s << w
            num = sum((a * u) << (w + j - e) for j, a, u in hist if j >= e-w)
            u = (den*v-num+den//2)//den
            assert abs(u) <= 8388608
            pred = Q(num, den)
            assert -Q(1, 2) <= v-pred-u < Q(1, 2)
            if s == m:
                assert u == v
            hist.append((e, s, u))
            energy += u*u + 2*pred*u
            log.append(dict(index=len(log), exponent=e, mantissa=s, value=v,
                            numerator=num, denominator=den, prediction=pred,
                            innovation=u, clock=p, cumulative=energy))
    # Compute the symmetric quadratic form from scratch.
    terms = [(r['exponent'], r['clock'], r['innovation']) for r in log]
    gram = sum(Q(min(p,q)*u*v, max(p,q)) for i,p,u in terms for j,q,v in terms
               if abs(i-j) <= w)
    assert gram == energy
    return log


rows = []
for w in range(5, 13):
    h = 2**(17-w)
    drop = (3*h + (1<<w))//((1<<w)+1)
    for gap in sorted({0, 1, drop-1, drop}):
        m = 2*h-gap
        cond = m*((1<<w)+1) <= h*((2<<w)-1)
        assert cond == (gap >= drop)
        if w == 9 and gap == 1:
            # The extra H visit closes the last high-mantissa band.
            for n in range(1, 65):
                t = trace(w, h, m, n)
                if t[-1]['cumulative'] < 0:
                    report('counterexample', t)
                    break
            else:
                raise AssertionError('missing negative control')
        t = trace(w, h, m, 64)
        gram = t[-1]['cumulative']
        assert not cond or gram >= 0
        rows.append(dict(W=w,H=h,M=m,required_gap=drop,actual_gap=gap,
                         sufficient=int(cond),positions=len(t),exact_energy=gram,
                         energy=float(gram),negative=int(gram<0)))
report('grid', rows)
