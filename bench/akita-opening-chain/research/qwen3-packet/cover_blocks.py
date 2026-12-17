"""I0630. Occupied dyadic blocks of the signed Gate tail."""
import numpy as np
from pathlib import Path
import struct,sys
from gaps import M,ranks,widths,pack,decode
from disclosure import read,out,save,sha,cases
if not __debug__:raise RuntimeError('enable checks')
G=1<<17
limit=25<<18
def size(ids):
    d=np.diff(ids,prepend=-1)-1
    assert np.all((0<=d)&(d<2**31))
    return int(4+np.sum(1+4*widths(d,32)))
def expand(q,c,j):
    r=((q[:,None]<<j)+np.arange(1<<j)).ravel()
    r=r[r<=2*(M-c)]
    return r-M+2*c*(r>=M-c)
def count(q,c,j):
    return (len(q)<<j)-(((1<<j)-1) if len(q) and q[-1]==2*(M-c)>>j else 0)
def checks(x,c,j,q):
    tail=expand(q,c,j)
    assert len(tail)==count(q,c,j)
    assert np.all(np.diff(tail)>0) and np.all((tail< -c)|(tail>=c))
    r=ranks(x,c)
    index=(np.searchsorted(q,r>>j)<<j)+(r%(1<<j))
    assert np.array_equal(x,tail[index])
    # Reuse the gap coder by applying its inverse rank to the block numbers.
    mapped=q-M+2*c*(q>=M-c)
    buf=pack(mapped,c)
    header=(j<<27)|((c//G)<<22)|len(q)
    assert header<2**32 and header>>27==j and (header>>22)&31==c//G and header%(1<<22)==len(q)
    assert len(buf)==size(q) and np.array_equal(q,ranks(decode(buf,c),c))
    return sha(struct.pack('<I',header)+buf[4:])
def scan(x,base):
    # Align every potential boundary to a multiple of each width.
    for j in range(18):
        z=(x+M)>>j
        h=z[np.r_[True,np.diff(z)>0]] if len(x) else z
        for c in range(base,25*G,G):
            a,b=np.searchsorted(h,[(M-c)>>j,(M+c)>>j])
            fields=len(h)+a-b
            live=(fields<<j)-(((1<<j)-1) if len(h) and h[-1]==2*M>>j else 0)
            cells=G+2*c+live
            if cells>limit:break
            q=np.r_[h[:a],h[b:]-(2*c>>j)]
            assert fields==len(q) and live==count(q,c,j)
            yield dict(core=c,shift=j,blocks=fields,expanded=live,cells=cells,wire=size(q))
def choose(rows,cap):
    fits=[r for r in rows if r['cells']<=cap]
    key=lambda r:(r['blocks'],r['cells'],r['shift'])
    return min(fits,key=key)
if __name__=='__main__':
    for c in (G,16*G,24*G):
        for j in range(18):
            for x in (np.zeros(0,dtype='<i8'),np.array([-M,-M+1,-c-1,c,M-1,M])):
                q=np.unique(ranks(x,c)>>j)
                checks(x,c,j,q)
    stats={r['case']:r for r in read(out/'sizes.csv')}
    ref={r['case']:r for r in read(out/'gate-gaps.csv')}
    options=[];final=[]
    for key,packet,req,r in cases(*map(Path,sys.argv[1:])):
        info=stats[key]
        live=int(info['live'])
        c=1<<min(21,max(4,(live-1).bit_length())+13)
        off=r['profile'][0]['bytes']-int(info['gate_tail'])+16*packet.startswith(b'Q3pair02')
        n=struct.unpack_from('<I',packet,off)[0]
        x=np.frombuffer(packet,'<i4',n,off+4).astype('<i8')
        assert len(x)<=min(1<<21,84*1024*live)
        rows=list(scan(x,c))
        first=rows[0]
        assert first['shift']==0 and first['core']==c and first['wire']==int(ref[key]['group32'])
        options.extend(dict(case=key,**row) for row in rows)
        fixed=[u for u in rows if u['core']==c]
        unit=[u for u in rows if u['shift']==0]
        # The bounded policies control the number of direct reader cells.
        for name,a in [('old',first),('core',choose(unit,limit)),('blocks',choose(fixed,limit)),
              ('same',choose(rows,first['cells'])),('plus2',choose(rows,first['cells']+2*2**18)),
              ('plus4',choose(rows,first['cells']+4*2**18)),('fewest',choose(rows,limit)),
              ('wire',min(rows,key=lambda r:(r['wire'],r['cells'],r['shift'])))]:
            d,j=a['core'],a['shift']
            extra=x[(x< -d)|(x>=d)]
            q=np.unique(ranks(extra,d)>>j)
            assert a['blocks']==len(q) and a['wire']==size(q) and a['expanded']==count(q,d,j)
            assert G+2*d+count(q,d,j)==a['cells']<=limit
            digest=checks(extra,d,j,q)
            final.append(dict(case=key,policy=name,**a,excess=a['cells']-first['cells'],
                         saved=first['wire']-a['wire'],sha256=digest))
        print(key,n,first['wire'],final[-2]['wire'],final[-1]['wire'],flush=True)
    assert len(final)==len(stats)*8
    save('cover-options',options)
    save('cover-prices',final)
