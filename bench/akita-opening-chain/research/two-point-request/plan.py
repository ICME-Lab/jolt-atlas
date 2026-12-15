"""Take the one-window I0215 schedule and add the I0218 copy round."""
import struct

def paired_rows(kind,base,gap):
    scalar=kind=='products'
    qa=kind=='qa-products'
    tables=[]
    singles={100:28,12001:24} if scalar else {8300:23,8340:22}
    for s,j,n,d in base:
        if not (qa or scalar):
            yield s,j,n,d
            continue
        if qa and (s,j)==(0,1):
            yield s,j,12,1
            continue
        if qa and s==12500:
            if j==2:
                if gap: yield 12601,0,1,32
                yield s,j,4,1
            continue
        if qa and 12502<=s<=12517:
            tables.append((s+110-1,j,n,d))
        if qa and s==12520:
            yield from tables
            yield s,j,2,1
            continue
        if (qa and s in [9700,14700,13800]) or (scalar and s==3100):
            yield s,j,n+1,d+1
            continue
        for first in singles:
            if s==first+2 and j==0:
                yield first,1,1,1
                yield first+1,0,1,2
        # A copy bit in the upper cut adds a quadratic to its last
        # layer too. The display indices of the upper stages are fixed.
        if qa and 14703<=s<=14725:
            if j==25:
                yield s,26,n,d
            else:
                yield s,j,n,d
                if j==s-14700-2: yield s,j+1,1,2
            continue
        if qa and 13804<=s<=13824:
            if j==25:
                yield s,26,n,d
            else:
                yield s,j,n,d
                if j==s-13800-1: yield s,j+1,1,2
            continue
        yield s,j,n,d
        if any(f+2<=s<f+h and j==s-f-2 for f,h in singles.items()):
            yield s,j+1,1,2
        if scalar and 3106<=s<3121 and j==s-3102:
            yield s,j+1,1,2
        if qa and 9708<=s<9723 and j==s-9702:
            yield s,j+1,1,2
        if qa and 15000<=s<15320:
            first=15000+(s-15000)//32*32
            height=[27,27,27,27,24,23,22,27,27,27][(s-15000)//32]
            if s<first+height and j==s-first-2: yield s,j+1,1,2
        if qa and 6100<=s<7700:
            first=6100+((s-6100)//256)*256
            if first+22<=s<first+25 and j==s-first-1: yield s,j+1,1,2

def install(dest):
    p=dest/'split.inc'
    text=p.read_text()
    stock,=[s for s in text.splitlines() if 'name:"w1g1-dt"' in s]
    lines=[]
    for gap,v in [(False,'w1g1-twin'),(True,'w1g1-twingt')]:
        for part in ('reduction','qa-products','products'):
            src=(dest/f'w1g1-dt-{part}.bin').read_bytes()
            rows=list(paired_rows(part,struct.iter_unpack('<4I',src),gap))
            (dest/f'{v}-{part}.bin').write_bytes(b''.join(struct.pack('<4I',*r) for r in rows))
            print(v,part,len(rows),sum(r[2] for r in rows),sum(r[3] for r in rows))
        lines.append(stock.replace('w1g1-dt',v))
    p.write_text(text.replace(stock,stock+'\n'+'\n'.join(lines)))
