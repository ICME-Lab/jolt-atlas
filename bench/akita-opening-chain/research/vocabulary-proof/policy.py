"""Independent public numerical policy after the signed model proof has passed."""
import hashlib,math,struct
import numpy as np
def decision(item,t,u,leaders):
    ids,z=zip(*leaders)
    assert len(set(ids))==len(ids) and all(0<=i<151936 for i in ids)
    assert list(leaders)==sorted(leaders,key=lambda x:(-x[1],x[0])) and u<=z[-1]
    x=(np.array(z,dtype=np.int64)-z[0])/1024/.7
    e=np.exp(x)
    prefix=np.cumsum(e)
    missing=20-len(ids)
    def pivot(filler):
        total=np.concatenate([e,np.full(missing,filler,dtype=np.float64)]).sum()
        return min(20,int(prefix.searchsorted(.8*total))+1)
    a,b=pivot(0.),pivot(np.exp((u-z[0])/1024/.7))
    assert 1<=a<=b<=len(ids)
    def noise(i):
        h=hashlib.sha256(struct.pack('<4I',2979,item,t,i)).digest()
        return -math.log(-math.log(((int.from_bytes(h[:8],'little')>>12)+.5)/2**52))
    scores=x+np.array([noise(i) for i in ids])
    win=int(scores[:b].argmax())
    assert win<a
    return ids[win]
def evaluate(data,frame):
    item,p,t=struct.unpack_from('<3I',data)
    s=struct.unpack_from(f'<{t}I',data,12+4*p)
    assert len(data)==12+4*(p+t)+4096*t and p*t>0
    assert s[-1] in (151643,151645) and all(x not in (151643,151645) for x in s[:-1])
    at=0;pred=[];guess=bytearray()
    for j in range(t):
        m,u=struct.unpack_from('<Bi',frame,at);at+=5
        assert 1<=m<=20
        guess.extend(struct.pack('<Bi',m,u))
        pairs=[]
        for _ in range(m):
            i,v=struct.unpack_from('<Iq',frame,at);at+=12
            pairs.append((i,(v+524288)//1048576))
            guess.extend(struct.pack('<I',i))
        pred.append(decision(item,j,u,pairs))
    assert at==len(frame)
    mismatch=[i for i in range(t) if pred[i]!=s[i]]
    return dict(mismatch=len(mismatch),first_or_end=mismatch[0] if mismatch else t,
        decisions_sha256=hashlib.sha256(np.array(pred,'<i4')).hexdigest(),proposal_sha256=hashlib.sha256(guess).hexdigest())
