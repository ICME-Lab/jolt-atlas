"""Transport control for known, authenticated run 69 packets. This is not an untrusted-input reader."""
from pathlib import Path
from collections import defaultdict
import io,struct,subprocess,os,json,sys
import numpy as np
from disclosure import cases,save,sha,out,parse

channels=('rows','jumps','wide','qkv','energies','attention','final','tail','vocabulary','counts','sealed')
def run(data,decode=False):
    opts=['-d'] if decode else ['-7','--single-thread','--stream-size='+str(len(data))]
    return subprocess.run(['zstd','-q','-c',*opts],input=data,capture_output=True,check=True).stdout
def pack(ch):
    values={k:run(ch[k]) for k in channels[:-1]}
    header=b'Q3store1'+b''.join(struct.pack('<I',len(x)) for x in values.values())
    sizes={k:len(v) for k,v in values.items()}
    return header+b''.join(values.values())+ch['sealed'],dict(header=len(header),**sizes,sealed=len(ch['sealed']))
def unpack(w):
    f=io.BytesIO(w)
    assert f.read(8)==b'Q3store1'
    lens={k:struct.unpack('<I',f.read(4))[0] for k in channels[:-1]}
    return {k:run(f.read(m),True) for k,m in lens.items()}|{'sealed':f.read()}

def transform(ids,packet=None,split=None):
    enc=packet is not None
    wire=io.BytesIO(packet) if enc else io.BytesIO()
    groups={k:io.BytesIO() if enc else io.BytesIO(split[k]) for k in channels}
    def hand(k,n):
        a,b=(wire,groups[k]) if enc else (groups[k],wire)
        r=a.read(n)
        assert len(r)==n
        b.write(r)
        return r
    def count(k):return struct.unpack('<I',hand(k,4))[0]
    # Convert consecutive bytes in a fixed-size record to byte planes and
    # group by head within each plane. All records have a known inverse.
    def plane(k,dtype,n,x=None,width=1):
        dtype=np.dtype(dtype)
        if enc:
            data=np.asarray(x,dtype=dtype).tobytes()
            assert len(data)==n*dtype.itemsize
            a=np.frombuffer(data,'u1').reshape(n//width,width,dtype.itemsize)
            groups[k].write(a.transpose(2,1,0).tobytes())
            return
        a=np.frombuffer(groups[k].read(n*dtype.itemsize),'u1').reshape(dtype.itemsize,width,n//width)
        return np.frombuffer(a.transpose(2,1,0).tobytes(),dtype)
    def direct(k,dtype,n,width=1):
        if enc:
            a=np.frombuffer(wire.read(n*np.dtype(dtype).itemsize),dtype)
            plane(k,dtype,n,a,width)
        else:
            a=plane(k,dtype,n,width=width)
            wire.write(a.tobytes())
        return a
    def delta(k,dtype,n,x=None):
        if enc:plane(k,'<u4',n,np.diff(x.astype('<u4'),prepend=np.uint32(0)))
        else:return np.cumsum(plane(k,'<u4',n),dtype='<u4').view(dtype)
    def edits(group,keys=None,tile=0):
        n=count(group)
        if group=='qkv' and family in (b'f',b'g',b'h',b'i',b'j',b'k',b'l',b'm',b'n',b'o',b'p',b'q',b'r',b's'):
            direct(group,'<u2',n>>21)
            n&=(1<<21)-1
        if not n:return
        el=np.dtype([('pos','<u4'),('v','i1')])
        if enc:
            a=np.empty(n,dtype=el)
            if keys is None:
                a[:]=np.frombuffer(wire.read(5*n),el)
            else:
                middle=[]
                for i in range(n):
                    pos,v=struct.unpack('<Ib',wire.read(5))
                    a[i]=(pos,v)
                    if v<0 and tile*1024+pos%1024 not in keys[pos//1024]:middle.append(wire.read(8))
            delta(group,'<u4',n,a['pos'])
            plane(group,'i1',n,a['v'])
            if keys is not None:groups[group].write(b''.join(middle))
        else:
            a=np.empty(n,dtype=el)
            a['pos']=delta(group,'<u4',n)
            a['v']=plane(group,'i1',n)
            if keys is None:wire.write(a.tobytes())
            else:
                for item in a:
                    wire.write(item.tobytes())
                    if item['v']<0:
                        pos=int(item['pos'])
                        if tile*1024+pos%1024 not in keys[pos//1024]:hand(group,8)
    P,R,_,policy=struct.unpack_from('<4I',ids)
    T=P+R-1
    magic=hand('rows',8)
    pair=magic[:6]==b'Q3pair'
    family=magic[6:7]
    assert family in (b'0',b'a',b'b',b'c',b'd',b'e',b'f',b'g',b'h',b'i',b'j',b'k',b'l',b'm',b'n',b'o',b'p',b'q',b'r',b's')
    if pair:hand('rows',16)
    assert hand('rows',1)==b'\x02'
    dt=np.dtype([('d','<u8'),('energy','<u4'),('cross','<i8'),('count','u1')])
    for stage in range(57):
        if family in (b'i',b'j',b'k',b'l',b'm',b'n',b'o',b'p',b'q',b'r',b's'):
            for _ in range(T):
                if family in (b'o',b'p',b'q',b'r',b's'):
                    code=hand('rows',1)[0]
                    if code>=64:continue
                    hand('rows',2)
                else:code=hand('rows',3)[2]
                if code&32:
                    n=hand('jumps',1)[0]
                    hand('jumps',8+3*n)
                if code&31>16:hand('wide',128*((code&31)-16) if family in (b'o',b'p',b'q',b'r',b's') else 1024)
            continue
        if enc:dr=np.empty(T,dtype=dt)
        else:
            dr=plane('rows',dt,T).copy()
            code=dr['d'].copy()
            dr['d']=65536+((code&131071)*((np.uint64(1)<<(code>>17))-1))
        for j in range(T):
            if enc:dr[j]=np.frombuffer(wire.read(dt.itemsize),dt)[0]
            else:wire.write(dr[j].tobytes())
            d=int(dr[j]['d'])
            k=((d-1)//65536).bit_length()
            if enc:
                step=(1<<k)-1
                c=(d-65536)//step if step else 0
                assert 0<=c<=65536 and 65536+step*c==d
                dr[j]['d']=(k<<17)+c
            n=int(dr[j]['count'])
            if n:hand('jumps',8+3*n)
            if k>16:
                if enc:
                    b=np.frombuffer(wire.read(1024),'u1')
                    assert b.max()<(1<<(k-16))
                    groups['wide'].write(np.packbits(np.unpackbits(b).reshape(-1,8).T[24-k:],axis=1).tobytes())
                else:
                    b=np.zeros((8,1024),'u1')
                    b[24-k:]=np.unpackbits(np.frombuffer(groups['wide'].read(128*(k-16)),'u1')).reshape(k-16,1024)
                    wire.write(np.packbits(b.T,axis=1).tobytes())
        if enc:plane('rows',dt,T,dr)
    for layer in range(28):
        for b in range(4):
            edits('qkv')
            if b<3 and family not in (b'h',b'i',b'j',b'k',b'l',b'm',b'n',b'o',b'p',b'q',b'r',b's'):
                cell='<u8' if family in (b'0',b'a') else np.dtype([('cell','<u2'),('band','u1')])
                direct('energies',cell,8*T,8)
        if family!=b'0':continue
        dt2=np.dtype([('shift','<i4'),('total','<u2'),('prior','<u4')])
        a=(np.frombuffer(wire.read(160*T),dt2) if enc else plane('attention',dt2,16*T,width=16)).copy()
        a['total']=4096-a['total']
        if enc:
            a['prior']-=4097
            plane('attention',dt2,16*T,a,16)
        else:
            a['prior']+=4097
            wire.write(a.tobytes())
    if family in (b'd',b'e',b'f',b'g',b'h',b'i',b'j',b'k',b'l',b'm',b'n',b'o',b'p',b'q',b'r',b's'):
        direct('final',np.dtype([('N','<u4'),('D','<i8')]),R)
    elif enc:
        a=np.frombuffer(wire.read(2048*R),'<i2')
        plane('final','<u2',1024*R,(a<<1)^(a>>15),1024)
    else:
        a=plane('final','<u2',1024*R,width=1024)
        wire.write(((a>>1)^(-(a&1))).tobytes())
    n=count('tail')
    if family in (b'l',b'm',b'n',b'o',b'p',b'q',b'r',b's'):n&=(1<<22)-1
    if family in (b'j',b'k',b'l',b'm',b'n',b'o',b'p',b'q',b'r',b's'):
        for _ in range(0,n,32):
            width=hand('tail',1)[0]
            assert width<=31
            hand('tail',4*width)
    elif enc:delta('tail','<i4',n,np.frombuffer(wire.read(4*n),'<i4'))
    else:wire.write(delta('tail','<i4',n).tobytes())
    hand('vocabulary',R)
    kept=20 if policy else 1
    leaders=direct('vocabulary',np.dtype([('id','<u4'),('score','<i8')]),R*kept)['id'].reshape(R,kept)
    for tile in range(149):edits('vocabulary',leaders,tile)
    hand('counts',256)
    if family in (b'k',b'l',b'm',b'n',b'o',b'p',b'q',b'r',b's'):
        if T<=32:hand('counts',16384)
        if family in (b'n',b'o',b'p',b'q',b'r',b's') and T>128:hand('counts',36)
    else:direct('counts','<u4',65536)
    if enc:
        groups['sealed'].write(wire.read())
        return {k:v.getvalue() for k,v in groups.items()}
    wire.write(groups['sealed'].read())
    assert all(not v.read() for v in groups.values())
    return wire.getvalue()

if __name__=='__main__':
    raw,inputs,verify,plan,exe,scratch=map(Path,sys.argv[1:])
    hist={r['name']:r for r in json.loads(plan.read_bytes()) if r['control']=='run66'}
    scratch.mkdir(exist_ok=True,parents=True)
    rows=[]
    pin=(inputs/'pin').read_text().strip()
    for name,p,req,meta in cases(raw,inputs,verify):
        compressed=run(p)
        assert run(compressed,True)==p
        w,sizes=pack(transform(req,p))
        assert sum(sizes.values())==len(w)
        p2=transform(req,split=unpack(w))
        assert p==p2 and sha(p2)==sha(p)
        parts,_=parse(p2,name,req,meta['profile'])
        assert sizes['sealed']==parts['application']+parts['openings']+parts['second']
        temp=scratch/'decoded.proof'
        temp.write_bytes(p2)
        if name=='basefresh':(scratch/'answer.transport').write_bytes(w)
        ref=hist['fresh' if name in ('basefresh','vfresh') else name]['input']
        op=meta['operation']
        r=json.loads(subprocess.run([exe,op,inputs/'device.reg',pin,ref,temp],
            env=dict(os.environ,RAYON_NUM_THREADS='3'),capture_output=True,check=True).stdout)
        assert r['report']==meta['report'] and r['pin']==pin
        rows.append(dict(case=name,raw=len(p),zstd=len(compressed),separate=len(w),**sizes,
            decoded_sha256=sha(p2),command=op))
        print(name,len(p),len(compressed),len(w),flush=True)
    save('transport',rows)
