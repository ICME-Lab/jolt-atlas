// I0566. No transcript or RNG on device. Keep the same row layout as I0565.
#include "../warp-grid/grid.cu"
struct Triple { E x,a,b; };
constexpr u K=1024, M=149, V=151936, T=128;
AKITA_HD Pair term(E a,E b,E c,E d,E w,u choose) {
    return {choose==2? E{}: w*(choose? c*d:a*b), w*((a-c)*(b-d))};
}
AKITA_HD Triple cubic(Triple l,Triple r) {
    E x=l.x, h=r.x-x, z=(r.a-l.a)*h;
    return {x*(l.a*x+l.b),h*(l.a*h+(r.b-l.b))+z*(x+x),z*h};
}
AKITA_HD int address(u flat,u k,u rows) {
    u block=flat/16, t=block/M*16+flat%16, id=block%M*K+k;
    return t<rows && id<V ? int(t*V+id) : -1;
}
#ifndef HOST_TEST
D u gid() { return group()*T+tid(); }
D u stride() { u n;asm("mov.u32 %0, %%nctaid.x;":"=r"(n));return n*T; }
template <u W> D void aggregate(E (&s)[W],E* out) {
    __shared__ E a[W][4];
    u w=tid()/32, i=tid()%32;
#pragma unroll
    for(u j=0;j<W;++j) {
        E v=sum<1>(s[j]);
        if(i==0) a[j][w]=v;
    }
    sync();
    if(w==0) {
#pragma unroll
        for(u j=0;j<W;++j) {
            E v=sum<1>(i<4?a[j][i]:E{});
            if(!i) out[W*group()+j]=v;
        }
    }
}
GPU void collect(const E* v,E* out,u n,u width) {
    E x[1]{};
    for(u j=tid();j<n;j+=T) x[0]=x[0]+v[j*width+group()];
    aggregate(x,out);
}
GPU void leaves(const u* w,E z0,E z1,E* out,u count) {
    u i=gid(),p=w[i&(count-1)];
    E z=i<count? z0:z1;
    out[i]=(z-signed_digit(left(p)))*(z-signed_digit(right(p)));
}
GPU void bottom(const u* w,E z,E* out) {
    u i=gid(),p=w[i]; out[2*i]=z-signed_digit(left(p));out[2*i+1]=z-signed_digit(right(p));
}
GPU void up(const E* v,E* out) {
    u i=gid();out[i]=v[2*i]*v[2*i+1];
}
GPU void tree(const E* v,const E* w,u choice,u n,E* out) {
    E p[2]{};
    for(u i=gid();i<n;i+=stride()) {
        E t=w[i&255]*w[256+(i>>8)];
        Pair q=term(v[4*i],v[4*i+1],v[4*i+2],v[4*i+3],t,choice);
        p[0]=p[0]+q.a;p[1]=p[1]+q.b;
    }
    aggregate(p,out);
}
GPU void descend(const E* v,E r,E* out) {
    u i=gid();u j=2*i-(i&1);
    out[i]=fold(v[j],v[j+2],r);
}
GPU void linear(const float* score,const E* high,u start,u n,u rows,E* out) {
    u i=gid(), k=i%K;
    Both acc{};
    for(u j=i/K*32;j<n && j<i/K*32+32;++j) {
        int idx=address(start+j,k,rows);
        if(idx>=0) acc.push(high[j],I(score[idx]));
    }
    out[i]=acc.end();
}
GPU void finishLinear(const E* v,u n,E* out) {
    E z{};u k=gid();
    for(u i=0;i<n;++i) z=z+v[i*K+k];
    out[k]=z;
}
GPU void expand(const int* r,const u* index,const Pair* c,u n,Triple* v) {
    u j=gid()/32,i=gid()%32;
    if(j>=n) return;
    for(;i<index[2*j+1];i+=32) {
        u k=index[2*j]+i;
        v[k]={signed_digit(r[k]),c[j].a,c[j].b};
    }
}
GPU void edit(const u* index,const Pair* delta,u n,Triple* v) {
    u i=gid();if(i>=n) return;
    Triple &a=v[index[i]];a.a=a.a+delta[i].a;a.b=a.b+delta[i].b;
}
GPU void message(const Triple* v,u n,E* out) {
    E s[3]{};
    for(u i=gid();i<n;i+=stride()) {
        Triple t=cubic(v[2*i],v[2*i+1]);
        s[0]=s[0]+t.x;s[1]=s[1]+t.a;s[2]=s[2]+t.b;
    }
    aggregate(s,out);
}
GPU void narrowCells(const Triple* v,E r,u n,Triple* out) {
    u i=gid();if(i>=n)return;
    Triple a=v[2*i],b=v[2*i+1];
    out[i]={fold(a.x,b.x,r),fold(a.a,b.a,r),fold(a.b,b.b,r)};
}
GPU void extendCells(const Triple* v,u n,Triple* out) {
    u i=gid(),j=i/2048*(V/128)+i%2048;
    out[i]=i%2048<V/128 && j<n ? v[j]:Triple{};
}
GPU void lowRows(const short* w,const E* z,E* out) {
    u i=gid(),base=(i/K)*32*K+i%K;
    Both acc{};
#pragma unroll 4
    for(u j=0;j<32;++j) acc.push(z[j],w[base+j*K]);
    out[i]=acc.end();
}
GPU void restoreRows(const E* v,const E* y,E* out) {
    E x[1]{};
    for(u j=tid();j<K;j+=T) x[0]=x[0]+v[group()*K+j]*y[j];
    aggregate(x,out);
}
GPU void highRows(const E* v,const E* z,E* out) {
    u i=gid(),base=(i/K)*32*K+i%K;
    E a{};
#pragma unroll 4
    for(u j=0;j<32;++j) a=a+v[base+j*K]*z[j];
    out[i]=a;
}
#endif
