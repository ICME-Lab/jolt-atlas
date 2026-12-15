"""I0240. Load pinned exponents and rearrange the compressed data in host memory."""
import csv,hashlib,mmap
from pathlib import Path
import numpy as np
import torch
import dense as d
import receive,transfer
from source import WSUM,bw,identity
from parts import LENGTH
from time import perf_counter as clock

def reorder(pool,raw,scratch,ne,y,k,chunk):
    assert len(raw)==ne*y*k*chunk
    v=raw.reshape(ne,y,k,chunk)
    top=y//1024*1024
    cut=ne*top*k*chunk
    if top:
        full=scratch[:cut].reshape(top//1024,ne,k,1024,chunk)
        before=v[:,:top].reshape(ne,top//1024,1024,k,chunk)
        assert np.shares_memory(before,v)
        view=before.transpose(1,0,3,2,4)
        if ne==1:np.copyto(full,view)
        else:
            def block(a):np.copyto(full[:,a:a+16],view[:,a:a+16])
            list(pool.map(block,range(0,ne,16)))
    if top<y:
        last=scratch[cut:len(raw)].reshape(ne,k,y-top,chunk)
        np.copyto(last,v[:,top:].transpose(0,2,1,3))
    if ne==1:np.copyto(raw,scratch[:len(raw)])
    else:
        def copy(a):
            b=min(a+(32<<20),len(raw))
            np.copyto(raw[a:b],scratch[a:b])
        list(pool.map(copy,range(0,len(raw),32<<20)))

def prepare(s):
    tick=clock()
    expected=identity()
    text=Path("wsums.txt").read_bytes()
    assert hashlib.sha256(text).hexdigest()==WSUM
    rows=text.decode().splitlines()
    assert rows.pop()=="END 434" and len(rows)==434
    ref={key:(int(n),int(e)) for key,n,e,_,_ in map(str.split,rows)}
    assert ref.keys()==s.order.keys()
    s.reader=transfer.Transfer(max(s.sizes))
    size=max(s.ranges[k][2] for k in s.order)
    scratch=np.frombuffer(mmap.mmap(-1,size),dtype="u1")
    s.files,event,finish=receive.start()
    cover=[0]*len(LENGTH)
    left=list(s.order)
    timing=[]
    while left or cover!=LENGTH:
        msg=event.get()
        if isinstance(msg,BaseException):raise msg
        i,n=msg
        cover[i]=n
        for key in list(left):
            if not s.ready(key,cover):continue
            start=clock()
            name,l,norm=s.order[key]
            ne,y,x=s.shape[key]
            count,e=ref[key]
            assert count==ne*y*x and 0<=e<=40
            if norm:
                factor=np.array([bw._KINDS[name].constant],dtype="<i4").view("<f4")[0]
                g=s.raw(norm).view("<f4")*factor
                assert len(g)==x and ((g==0)|((abs(g)>=2.0**-64)&(abs(g)<=2.0**64))).all()
                s.gain[s.off[key]:s.off[key]+x]=g
            a=s.raw(key)
            reorder(s.reader.pool,a,scratch,ne,y,x//1024,4*bw.BLOCK_BYTES[s.ranges[key][3]])
            s.exps[key]=e
            for poly,slab in s.placed[key]:
                s.by_poly[poly,slab,3]+=np.uint64(e<<32)
            timing.append([key,e,len(a),clock()-start])
            left.remove(key)
            if len(timing)%64==0:d.log("restored",len(timing),round(clock()-tick,3))
    hashes=finish()
    assert hashes==expected and len(timing)==434
    del scratch
    with (d.result/"restore.csv").open("w",newline="") as f:
        w=csv.writer(f,lineterminator="\n")
        w.writerow("key exponent bytes seconds".split())
        w.writerows(timing)
    s.gpu_gain=torch.from_numpy(s.gain).cuda()
    s.map=torch.from_numpy(s.by_poly.view("<i8")).cuda()
    s.reader.device_slots()
    d.log("shards verified, exponents inherited",len(timing),round(clock()-tick,3))
    return dict(shards=hashes,exponents_from=WSUM,compressed=s.physical_bytes,runs=sum(map(len,s.runs)),
                prepared_s=clock()-tick,reorder_s=sum(r[-1] for r in timing),scratch_B=size)
