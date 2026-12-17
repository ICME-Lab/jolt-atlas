"""I0543. Discrete directions for E=24, two exact words per square."""
import math
import numpy as np
import mlx.core as mx

header="""
struct Pair48 { ulong h,l; };
inline Pair48 car48(ulong h,ulong l){return {h+(l>>48),l&((1ul<<48)-1)};}
inline Pair48 add48(Pair48 x,Pair48 y){return car48(x.h+y.h,x.l+y.l);}
inline bool le48(Pair48 x,Pair48 y){return x.h<y.h || (x.h==y.h && x.l<=y.l);}
inline Pair48 sq48(ulong x){
    const ulong m=(1ul<<24)-1;
    ulong h=x>>24,l=x&m,v=2*h*l;
    return car48(h*h+(v>>24),l*l+((v&m)<<24));
}
inline bool bracket48(Pair48 s,ulong d,ulong R){
    return le48(s,add48(sq48(d*R),sq48(16*d)));
}
struct Trial { ulong a,d; };
inline Trial grid48(ulong t){
    ulong B=65536;
    if(t<=B)return {0,B};
    uint k=32-clz(uint((t-1)>>16));
    ulong m=1ul<<k,q=m-1,lo=m<<15;
    ulong f=(lo-B+q-1)/q+1,c=max(f,(t-B+q-1)/q),d=B+c*q;
    return {c==f?lo:d-q,d};
}
"""
kernel=mx.fast.metal_kernel(name="short_prefix_ladder",input_names=["xs"],output_names=["ys","meta"],
    header=header,source="""
    uint i=threadgroup_position_in_grid.x,j=thread_index_in_threadgroup;
    threadgroup ulong hi[128],lo[128],pk[128],amp[128],D;
    threadgroup Pair48 target;
    threadgroup uint bad[128],again;
    ulong h=0,l=0,mx=0,r=ulong(R);
    uint err=0;
    long z[8];
    for(uint k=0;k<8;++k){
        long w=xs[1024*i+128*k+j],cap=(1L<<48)-1;
        z[k]=clamp(w,-cap,cap);
        err|=uint(z[k]!=w);
        ulong v=ulong(abs(z[k]));
        Pair48 u=sq48(v);
        h+=u.h;l+=u.l;mx=max(mx,v);
    }
    hi[j]=h;lo[j]=l;pk[j]=mx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint k=64;k;k>>=1){
        if(j<k){hi[j]+=hi[j+k];lo[j]+=lo[j+k];pk[j]=max(pk[j],pk[j+k]);}
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if(!j){
        target=car48(hi[0],lo[0]+(4295ul<<46));
        float s=float(target.h)*281474976710656.0f+float(target.l);
        ulong t=ulong(sqrt(s/float(r*r+256)));
        Trial p=grid48(min(t,1ul<<41));
        if(!bracket48(target,p.d,r))p=grid48(p.d+1);
        else if(p.a && bracket48(target,p.a,r))p=grid48(p.a);
        err|=2*uint(p.d*r>=(1ul<<55) || p.d<=p.a || !bracket48(target,p.d,r) ||
            (p.a && bracket48(target,p.a,r)) || (!p.a && p.d!=65536));
        D=p.d;
        meta[6*i+2]=long(pk[0]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint pass=0;pass<2;++pass){
        long d=long(D);
        h=0;l=0;mx=0;
        ulong size2=0;
        for(uint k=0;k<8;++k){
            long q=long(floor(float(z[k])/float(d)+0.5f)),e=z[k]-q*d;
            if(2*e>=d){++q;e-=d;}
            else if(2*e < -d){--q;e+=d;}
            err|=4*uint(2*e>=d || 2*e < -d || abs(q)>r);
            ys[1024*i+128*k+j]=int(q);
            Pair48 u=sq48(ulong(abs(e)));
            h+=u.h;l+=u.l;mx=max(mx,ulong(abs(q)));
            size2+=ulong(q*q);
        }
        hi[j]=h;lo[j]=l;pk[j]=mx;amp[j]=size2;bad[j]=err;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for(uint k=64;k;k>>=1){
            if(j<k){hi[j]+=hi[j+k];lo[j]+=lo[j+k];pk[j]=max(pk[j],pk[j+k]);
                    amp[j]+=amp[j+k];bad[j]|=bad[j+k];}
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if(!j){
            Pair48 bound=add48(sq48(ulong(d)*r),car48(hi[0],lo[0]));
            again=uint(!le48(target,bound));
            err=bad[0]|(8*uint(amp[0]>(r+17)*(r+17)));
            if(again){
                Trial u=grid48(ulong(d)+1);
                err|=16*uint(pass || u.a!=ulong(d) || u.d<=u.a ||
                    u.d>131072*(u.d-u.a) || u.d*r>=(1ul<<55));
                D=u.d;
            }
            meta[6*i]=d;meta[6*i+1]=-d;
            meta[6*i+3]=long(pk[0]);meta[6*i+4]=pass;meta[6*i+5]=err;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(!again)break;
    }
""")

def direction(x,b):
    n=x.shape[0]
    assert b in (8,10) and x.dtype==mx.int64 and x.shape==(n,1024)
    return kernel(inputs=[x],template=[('R',32<<b)],grid=(n*128,1,1),threadgroup=(128,1,1),
                  output_shapes=[x.shape,(n,6)],output_dtypes=[mx.int32,mx.int64])

def boundaries():
    B,E=65536,4295<<46
    data=[]
    for b in (8,10):
        R=32<<b
        def point(s):
            if s<=B:return B
            m=1<<(((s-1)//B).bit_length())
            # Enumerate the next gap from the end of the previous band.
            a=m*B//2
            return B+max(1-((B-a)//(m-1)),-((B-s)//(m-1)))*(m-1)
        def row(z):
            x=[]
            while z:
                t=min(math.isqrt(z),(1<<48)-1)
                x.append(t if len(x)%2==0 else -t)
                z-=t*t
            return x+[0]*(1024-len(x))
        buf=[[0]*1024,[-B//2,B//2]*512,[-(1<<48)+1,(1<<48)-1]*512]
        for k in range(25):
            for div in (B<<k,point((B<<k)+1)):
                for delta in (-1,0,1):
                    z=div*div*(R*R+256)-E+delta
                    if 0<=z<=1024*((1<<48)-1)**2:buf.append(row(z))
        y,a=direction(mx.array(np.array(buf,np.int64)),b)
        for x,v,(d,neg,peak,q,retry,bad) in zip(buf,np.array(y).tolist(),np.array(a).tolist(),strict=True):
            zz=sum(t*t for t in x)+E
            g=point(1+math.isqrt((zz-1)//(R*R+256)))
            for n in range(2):
                h=[(t+g//2)//g for t in x]
                if zz<=(R*g)**2+sum((t-g*u)**2 for t,u in zip(x,h)):break
                g=point(g+1)
            else:raise AssertionError
            assert bad==0 and v==h and n==retry and g==d==-neg,(b,zz,d,g,bad,n,retry)
            assert q==max(map(abs,h)) and peak==max(map(abs,x))
        data.append(dict(h=b,rows=len(buf),second=int(np.array(a)[:,4].sum()),initial=int((np.array(a)[:,0]==B).sum())))
    return data
