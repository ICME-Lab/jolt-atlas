"""I0774 and I0775. Logical list sizes on the archived 4B final queries."""
import csv
from hashlib import sha256
from pathlib import Path
import sys
import tarfile

import numpy as np


P = 2**64 - 59
T = 17231


def parameters(path, data):
    registration = path.read_bytes()
    assert sha256(registration).hexdigest() == "7d186eb754fc37d88da405c70c0f9340747ab92f0e16c21c861bc5348563b153"
    gain = np.frombuffer(registration, "<i2", 36*256, 48+5120+1728).astype(np.int64).reshape(36,2,128)
    q, k = np.abs(gain).max(axis=(0,2)).tolist()
    theta = np.arange(16384)[:,None]*5000000**(-np.arange(0,128,2)/128)
    phase = np.floor(256*np.stack([np.cos(theta),np.sin(theta)])+.5).astype('<i2')
    fingerprint = sha256(phase.tobytes()).hexdigest()
    assert f"{fingerprint}  phase.dat" in (data/"run122/inputs.sha256").read_text().splitlines()
    assert phase[:,:1024].tobytes() == registration[287472-262144:287472]
    norm = (phase.astype(np.int64)**2).sum(axis=0)
    assert max(q,k)<=4096 and norm.max()<=257**2
    assert 6*257**2*4096**2 <= (4*2048**2-384)*640**2
    table = np.frombuffer(registration, "<u2", 131072, 287472)
    assert table[T-2] == 1 and table[T-1:].max() == 0
    return q,k,norm


def scan(g, width, phase):
    q,k,norm = phase
    h,n = g.shape
    # Keep the terminal fragment including the diagonal linear.
    tail = (n-1)%width+1
    d = (g[:,:-tail]-T).reshape(-1,width)
    total = len(d)
    s = d.sum(1)
    t = (d*(d-1)//2).sum(1)
    def value(z):
        return z*(s+1) - t - (width-1)*z*(z+1)//2
    top = (s+1)//(width-1)
    live = (s>=0)&(value(top)>=0)
    hi = np.where(live,top,0)
    lo = np.full_like(hi,-1)
    assert hi.max()<2**18 and total<P-65536
    for _ in range(18):
        mid = (hi+lo)//2
        yes = live & (mid>=0) & (value(mid)>=0)
        lo,hi = np.where(yes,lo,mid),np.where(yes,mid,hi)
    c = hi
    w = value(c)
    assert np.all(~live | ((w>=0)&(w<=s)&((c==0)|(value(c-1)<0))))
    # Reject too-wide centers or slacks, with no extra limbs.
    narrow = live & (c<32768) & (w<65536)
    cover = live & (c<=56919) & (w<65536)
    assert np.all((d[cover]>=0)&(d[cover]<=2*c[cover,None]+1))
    ids = np.flatnonzero(~cover)[::-1]
    m = np.bincount(ids,minlength=total)
    x = np.zeros_like(d)
    np.add.at(x,ids,d[ids])
    z = np.where(cover,c,0)
    u = d-x-z[:,None]
    assert np.all(m*(m-1+z)==0)
    assert np.array_equal((u*(u-1+m[:,None])).sum(1)+2*np.where(cover,w,0),z*(z+3))
    assert np.all((m[ids]+1)*(m[ids]+z[ids])!=0)
    assert width*(2**23+2**19)*(2**23+2**19+1)+2*65535<P
    raw = n*h
    records = len(ids)
    gaps = width*records+tail*h
    assert gaps+width*int(cover.sum())==raw
    # Logical price in site equivalents, then a bit count with 32-bit addresses.
    logical = gaps+records+2*total
    bits = gaps*17+records*32+32*total
    return dict(tokens=n,width=width,query_gain=q,key_gain=k,phase_sq=norm[:n].max(),
                sites=raw,fragment=tail*h,blocks=total,passing=live.sum(),
                large_c=(live&(c>56919)).sum(),large_w=(live&(w>=65536)).sum(),
                narrow=narrow.sum(),covered=cover.sum(),records=records,gaps=gaps,
                logical=logical,saved=raw-logical,source_bits=bits,saved_bits=raw*17-bits)


def main():
    data,reg,dest = map(Path,sys.argv[1:])
    phase = parameters(reg,data)
    rows = []
    with tarfile.open(data/"run103/rows.tar.xz","r:xz") as tar:
        for n in [1024,4096,8192,16384]:
            values = tar.extractfile(f"{n}-4096.gaps").read()
            g = np.frombuffer(values,"<i4").reshape(144,n).astype(np.int64)
            assert g.min()>=0 and g.max()<131072
            for width in (4,8,16,32,64):
                row = scan(g,width,phase)
                rows.append(row)
                print(n,width,row["covered"],row["large_c"],row["large_w"],
                      round(100*row["saved"]/row["sites"],3),
                      round(100*row["saved_bits"]/(17*row["sites"]),3))
    with dest.open("w",newline="") as f:
        table = csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator="\n")
        table.writeheader()
        table.writerows(rows)


if __name__ == "__main__":
    main()
