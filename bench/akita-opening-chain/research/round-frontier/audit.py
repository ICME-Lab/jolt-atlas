"""Independent integer checks on the recorded layouts, and small exhaustive controls."""
from collections import Counter
from csv import DictReader
from hashlib import sha256
from itertools import product
from pathlib import Path
from struct import iter_unpack

assert __debug__
base = Path(__file__).resolve().parents[2]/'results'
p = base/'round-frontier'
def get(path):
    with path.open() as f:
        return [{k:int(v) if v.isdigit() else v for k,v in row.items()} for row in DictReader(f)]
for line in (p/'inputs.sha256').read_text().splitlines():
    h,f = line.split('  ')
    assert h==sha256((base/f).read_bytes()).hexdigest()
caps = get(p/'caps.csv')
heads = get(base/'plateau-plans/heads.csv')
for row in caps:
    name = row['case']
    if name in ('A','B'):
        ix = '0-0' if name=='A' else '1-23'
        data = (base/('causal-maverick/all/h100/att-counts-'+ix+'.bin')).read_bytes()
        hi = [r[0] for r in iter_unpack('<I',data[99407*4:99663*4])]
        remain = 256
        s = 0
        for v in reversed(range(256)):
            used = min(hi[v],remain)
            s += used*v
            remain -= used
        assert not remain and row['top_sum']==s
        assert row['den_hi']==(s*32768+128*65535)//256
        m = max(i for i,x in enumerate(hi) if x)
        assert row['half_size']==((m+1)*32768-1)//2+1
        assert row['den_lo']==m*16384+1
    else:
        hh = [r for r in heads if r['case']==name]
        assert len(hh)==448 and max(r['den_max'] for r in hh)==row['den_size']
        assert row['den_lo']==row['den_hi'] and 2*row['half_size']>=row['den_lo']

c = {r['case']:r for r in get(p/'cases.csv')}
all_rows = get(p/'layouts.csv')
picked = get(p/'selected.csv')
assert len(c)==38 and len(picked)==21*len(c)
q = (2**64-59)**2
for a in all_rows:
    R = c[a['case']]['rows']
    n,M,g,r,L = [a[k] for k in ('real','M','g','r','L')]
    N = 128*R
    scalar,frac = a['scalar'],a['fraction']
    flag = R if a['kind']=='half' else 0
    early = a['early']
    if a['kind']=='lower':
        stride = a['scheme']=='stride'
        assert a['data_B']==(2*N+18*R if stride else 4*N)
        assert a['up']==scalar-1==(2*N+8*R-1 if stride else 4*N-1)
    elif a['scheme']=='power':
        assert frac==130*R and not scalar and a['data_B']==2*R+20*M+16*2**((M.bit_length())//2)
        assert a['up']==R*(64+63*3+1)+(R-1)*3+(2*R-1)*3
    elif not r:
        assert frac==n==2*(N+flag) and not scalar and early==flag+2*M
        assert a['up']==n//2+3*(n//2-1)
    else:
        B = (2**r)**g
        assert n==2*(N+flag) and L*B<=n<(L+1)*B and scalar==n+3*L and not frac
        assert (L==0)==(a['scheme']=='dense')
        bits = a['anchor']
        assert 2**bits>min(L,M-1) and (not bits or 2**(bits-1)<=min(L,M-1))
        D = max(M*sum((2**r-1)*2**(r*i) for i in range(g))+L*B,n+B*(2**bits-1))
        W = 2**((M.bit_length()-1)//2)
        H = M//W
        addr = Counter()
        if L:
            addr[W] += L
            addr[H] += L
        guard = 0
        products = n-1+g*(M-1)+max(0,L-1)
        for m,l in addr.items():
            levels = l.bit_length()
            D = max(D,m*(2**levels-1))
            guard += m*levels
            products += l-1+levels*(m-1)
        assert a['guard']==guard and a['up']==products and a['max_product_degree']==D
        assert early==flag+M*g+2*L+guard+bits
        b = a['product_bits']
        assert 2**b*D**2<=q**2<2**(b+1)*D**2
    assert a['data_B']==2*(early+a['late1']+a['late2'])
    assert a['padded_B']==sum((x+1048575)>>20 for x in (early,a['late1'],a['late2']))*2097152

def key(a):
    return tuple(a[k] for k in ('case','kind','scheme','r'))
bk = {}
for a in all_rows:
    m = (a['data_B'],a['up'],a['g'])
    if key(a) not in bk or m<bk[key(a)][0]:
        bk[key(a)] = m,a
assert len(bk)==len(picked)
assert all(bk[key(a)][1]==a for a in picked)
catalog = {a['polys']:a for a in get(p/'catalog.csv')}
plans = get(p/'plans.csv')
for a in plans:
    ns = [int(n) for n in str(a['polys']).split('/')]
    assert sum(ns)*2097152==a['padded_B']
    assert all(str(catalog[n]['geometry']).split('/')[0]==str(n) for n in ns)
    for k,t in [('digits',['digits']),('recipient_B',['commitment_B','payload_B']),
                ('first_recursive',['first','recursive'])]:
        assert a[k]==sum(catalog[n][j] for j in t for n in ns)
print('caps',len(caps),'layouts',len(all_rows),'optima',len(picked),'plans',len(plans),'PASS')

tests = 0
for M in range(1,6):
    for B in range(2,10):
        for ns in product(range(7),repeat=M):
            n = sum(ns)
            L = n//B
            high = [i for i,x in enumerate(ns) for _ in range(x//B)]
            p0 = L-len(high)
            assert 0<=p0<=min(M-1,L)
            for a in [0,M-1]:
                pad = high+[a]*p0
                assert Counter({i:x for i,x in enumerate(ns)})+Counter([a]*(B*p0)) == (
                    Counter({i:x%B for i,x in enumerate(ns)})+Counter(pad*B))
                tests += 1
print('anchor decompositions',tests,'PASS')
tests = 0
for z in range(1,45):
    for n in range(-140,141):
        right = (2*n+z)//(2*z)
        for o in range(right-1,right+2):
            h = 2*n+z-2*z*o
            j = 2*z-1-h
            for e in (0,1):
                a,x = divmod(h-e,2)
                b,y = divmod(j-(1-e),2)
                assert (x==0 and y==0 and min(a,b)>=0)==(e==z%2 and o==right)
                tests += 1
print('rounding checks',tests,'PASS')
