"""Substitute one 32-bit position for each compressed 1,024-column unit."""
import concurrent.futures as cf
import numpy as np
from integer_model import Parameters
from source import Store,identity
from restore import reorder

store=Store(Parameters.read("policy.txt"))
assert len(identity())==5
total=planes=0
with cf.ThreadPoolExecutor(6) as pool:
    for key,(ne,y,x) in store.shape.items():
        k=x//1024
        v=np.arange(ne*y*k,dtype="<u4")
        raw=v.view("u1")
        reorder(pool,raw,np.empty_like(raw),ne,y,k,4)
        start=0
        # Derive each original offset directly from the independently used decoder map.
        for group in np.array_split(store.planes[key],max(1,len(store.planes[key])//1024)):
            h=(group[:,2]&65535).astype("i8")
            b=(group[:,2]>>16)&65535
            assert len(np.unique(b))==1
            offs=group[:,0]//(4*b)
            assert offs[0]==start and (offs[1:]==offs[:-1]+h[:-1]).all()
            orig=group[:,1]//1024
            assert (group[:,1]%1024==0).all()
            if (h==h[0]).all():
                expected=orig[:,None]+np.arange(h[0],dtype="<u8")*k
                assert (v[start:start+expected.size].reshape(expected.shape)==expected).all()
                start+=expected.size
            else:
                for a,n in zip(orig,h):
                    assert (v[start:start+n]==a+np.arange(n,dtype="<u8")*k).all()
                    start+=n
            planes+=len(h)
        assert start==len(v)
        total+=start
print(len(store.shape),"tensors",planes,"planes",total,"compressed unit positions matched")
