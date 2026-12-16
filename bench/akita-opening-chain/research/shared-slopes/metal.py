"""I0519. One root for all short slopes, using 64-bit unsigned arithmetic."""
import mlx.core as mx
import numpy as np
import math
HEADER="""
inline ulong norm_root(ulong x) {
    ulong r=max(1u,uint(sqrt(float(x))));
    while (r>x/r) { if(r==1)return 0; --r; }
    while (r+1<=x/(r+1))++r;
    return r;
}
inline ulong fine(ulong d){
    ulong r=norm_root((1ul<<62)/d)<<10;
    for (int i=9;i>=0;--i){
        ulong k=r|(1ul<<i),v=k*d;
        ulong low=k*(v&((1ul<<26)-1));
        ulong a=k*(v>>26)+(low>>26);
        if(a<(1ul<<56) || (a==(1ul<<56) && (low&((1ul<<26)-1))==0)) r=k;
    }
    return r;
}
"""
# Each 128-thread group processes a full row. Only three scalars are shared.
kernel=mx.fast.metal_kernel(name="one_root_switch",input_names=["xs","gg","naf"],
    output_names=["ys","measure"],header=HEADER,source="""
    uint i=threadgroup_position_in_grid.x,j=thread_index_in_threadgroup;
    threadgroup ulong sums[128];
    threadgroup ulong top,aa,qq;
    ulong e=0;
    for (uint k=j;k<1024;k+=128){
        long x=xs[1024*i+k];
        e=min(e+ulong(x*x),1ul<<57);
    }
    sums[j]=e;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint h=64;h>0;h>>=1){
        if(j<h)sums[j]=min(sums[j]+sums[j+h],1ul<<57);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if(j==0){
        ulong s=sums[0],d=4*min(s,1ul<<56)+4295;
        if(25*s<=6291456ul*6291456ul){
            top=fine(d);
            aa=0;qq=65536;
        }else{
            aa=1+norm_root(((1ul<<44)-1)/d);
            qq=(norm_root((aa*aa*d)>>10)+1)>>1;
            top=0;
        }
        measure[4*i]=long(s);
        measure[4*i+1]=long(qq);
        measure[4*i+2]=long(top);
        measure[4*i+3]=long(aa);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint k=j;k<1024;k+=128){
        long a=long(aa)*gg[k];
        if(aa==0){
            for(uint b=0;b<5;++b){
                int m=naf[5*k+b];
                if(m==0)break;
                long c=long(((top>>(19-abs(m)))+1)>>1);
                a+=m>0?c:-c;
            }
        }
        long u=long(xs[1024*i+k])*a;
        if(qq==65536)ys[1024*i+k]=int((u+32768)>>16);
        else{
            long t=u+long(qq/2);
            ys[1024*i+k]=int(t/long(qq)-long(t%long(qq)<0));
        }
    }
""")

def register(g):
    g=np.array(g,dtype=np.int32)
    assert g.shape==(1024,) and int(abs(g).max())<=196608
    naf=np.zeros((1024,5),np.int32)
    for j,x in enumerate(g.tolist()):
        n=0
        for i in range(19):
            d=(2-(x&3)) if x%2 else 0
            x=(x-d)//2
            if d:
                assert n<5
                naf[j,n]=d*(i+1)
                n+=1
        assert x==0
    return mx.array(g),mx.array(naf)

def forward(x,terms):
    n=x.shape[0]
    assert x.shape==(n,1024) and x.dtype==mx.int32
    return kernel(inputs=[x,*terms],grid=(n*128,1,1),threadgroup=(128,1,1),
                  output_shapes=[x.shape,(n,4)],output_dtypes=[mx.int32,mx.int64])

def boundaries():
    b=(96*65536)**2//25
    rows=[0,1,2,(1<<25)-1,(1<<28)-1,1<<28,math.isqrt(b),math.isqrt(b)+1]
    buf=np.zeros((len(rows)+5,1024),np.int32)
    buf[:len(rows),0]=rows
    for i,s in enumerate([b-1,b,b+1,(1<<56)-1,1<<56],len(rows)):
        j=0
        while s:
            x=math.isqrt(s)
            buf[i,j]=x
            s-=x*x
            j+=1
    gains=np.resize(np.array([-196608,196608,0,1,-1,31,-193,8192,1023],np.int32),(1024,))
    y,stats=forward(mx.array(buf),register(gains))
    y,stats=np.array(y),np.array(stats)
    for row,v,(s,q,top,a) in zip(buf.tolist(),y.tolist(),stats.tolist()):
        assert s==sum(x*x for x in row)
        d=4*s+4295
        if s<=b:
            assert top==math.isqrt(2**82//d) and a==0 and q==65536
        else:
            assert top==0 and a==1+math.isqrt((2**44-1)//d)
            assert q==(math.isqrt(a*a*d//1024)+1)//2
        for x,z,g in zip(row,v,gains.tolist()):
            if s<=b:
                c=0
                for j in range(19):
                    f=(2-(g&3)) if g%2 else 0
                    c+=f*((math.isqrt(2**(46+2*j)//d)+1)//2)
                    g=(g-f)//2
            else:c=a*g
            assert z==(x*c+q//2)//q
    print('exact boundaries',len(buf),int(stats[:,1].max()),flush=True)
