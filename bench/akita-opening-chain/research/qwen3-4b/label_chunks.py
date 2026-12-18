"""Measure repeated labels and test the exact weighted folds on saved final rows."""
import csv
import math
from pathlib import Path
import tarfile
import numpy as np

root = Path(__file__).resolve().parents[2]/'results/qwen3-4b'
dst = root/'scatter'
dst.mkdir(exist_ok=True)
stats = []
q = 2**31-1  # independent arithmetic control, not the deployment field
rng = np.random.default_rng(753)


def chi(r):
    a = np.array([1],dtype='i8')
    for x in r[::-1]:
        a = np.stack((a*((1-x)%q)%q,a*x%q),axis=1).reshape(-1)
    return a


def probe(u, f, mass):
    rows, width = u.shape
    rr, kk = np.nonzero(f)
    z = len(rr)
    assert np.all((u>=0)&(u<=f)) and np.all(f<=mass+1)
    d = f[rr,kk]-u[rr,kk]
    assert np.all(d<32)
    raw = (rr*(mass+1)+u[rr,kk])*32+d
    order = np.argsort(raw,kind='stable')
    names,first,counts = np.unique(raw[order],return_index=True,return_counts=True)
    row = names//32//(mass+1)
    current = names//32%(mass+1)
    before = current+names%32
    assert np.array_equal(raw[order],np.repeat(names,counts))
    # Each run contributes one chunk for every occupied bit of its size.
    ids, bits = [], []
    for bit in reversed(range(width.bit_length())):
        hits = np.flatnonzero((counts>>bit)&1)
        ids.append(hits)
        bits.append(np.full_like(hits,bit))
    ids, bits = np.concatenate(ids),np.concatenate(bits)
    size = 1<<bits
    start = np.cumsum(size)-size
    assert not np.any(start%size) and int(size.sum())==z
    # In the sorted run, the lower bits account for all smaller chunks.
    src = first[ids]+(counts[ids]%(1<<bits))
    pick = order[np.repeat(src-start,size)+np.arange(z)]
    assert np.array_equal(np.sort(pick),np.arange(z))
    assert np.array_equal(rr[pick],np.repeat(row[ids],size))
    eu,fu = np.repeat(current[ids],size),np.repeat(before[ids],size)
    assert np.array_equal(u[rr[pick],kk[pick]],eu)
    assert np.array_equal(f[rr[pick],kk[pick]],fu)
    # A dense weighted read, both labels, evaluated in sparse order.
    x,y = rng.integers(q,size=rows),rng.integers(q,size=width)
    for a,b in ((u,eu),(f,fu)):
        dense = int((a*x[:,None]%q*y[None,:]%q).sum())%q
        sparse = int((b*x[rr[pick]]%q*y[kk[pick]]%q).sum())%q
        assert dense==sparse
    # One projected query vector covers the repeated sites of a chunk.
    zeta = int(rng.integers(q))
    v = x[row[ids]]*((current[ids]+zeta*before[ids])%q)%q
    n = max(1,z-1).bit_length()
    for case in ('random','endpoints'):
        r = rng.integers(q if case=='random' else 2,size=n)
        slow = int((chi(r)[:z]*np.repeat(v,size)%q).sum())%q
        fast = 0
        for bit in np.unique(bits):
            a = bits==bit
            fast += int((chi(r[bit:])[start[a]>>bit]*v[a]%q).sum())
        assert slow==fast%q
    return np.array([z,len(counts),len(bits),int(counts.max(initial=0))],dtype='i8')


with tarfile.open(root/'run103/rows.tar.xz') as data:
    for mass in (4096,32768):
        tau = 64*math.sqrt(128)*(26/16)**2
        table = np.array([math.floor(mass*math.exp(-g/tau)+0.5)
                          for g in range(1<<17)]+[mass+1],dtype='i8')
        for n in (1024,4096,8192,16384):
            g = np.frombuffer(data.extractfile(f'{n}-{mass}.gaps').read(),'<i4').reshape(144,n)
            assert np.all((0<=g)&(g<1<<17))
            m,r,c = 0,0,0
            for depth in range(1,n.bit_length()-2):
                w = n>>depth
                slab = g[:,n-2*w:n-w]
                ac,labels,chunks,max_run = map(int,probe(table[slab],table[slab-1],mass))
                m,r,c = m+ac,r+labels,c+chunks
                assert m==np.count_nonzero(table[g[:,:n-w]-1])
                item = dict(mass=mass,n=n,depth=depth,bottom=w,sites=144*(n-w),
                            level_records=ac,level_runs=labels,level_chunks=chunks,
                            max_run=max_run,records=m,runs=r,chunks=c,chunks_per_record=c/m,
                            reads_relative=(m+c)/(2*m),direct_words=2*m,chunk_words=m+3*c)
                stats.append(item)
                if depth==8:
                    print(mass,n,m,r,c,round(c/m,4),round((m+3*c)/(2*m),4))
with (dst/'chunks.csv').open('w') as out:
    writer = csv.DictWriter(out,stats[0],lineterminator='\n')
    writer.writeheader()
    writer.writerows(stats)
