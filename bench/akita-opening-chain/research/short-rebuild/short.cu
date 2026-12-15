// I0199. The output of each grid is identical to I0198.
// cfg holds eq(r,t), u, four shifts, eq(r,t,u), eq(r,t,u,v), v.
#include "../warp-grid/grid.cu"

struct SmallDot {
    U l,h;
    AKITA_HD void push(U x,u a) {
        l+=U(u(x))*a;
        h+=U(u(x>>32))*a;
    }
    AKITA_HD U finish() const {
        return add(l+59*(h>>32),h<<32);
    }
};

// F1292-F1299. At most 16 terms. The integer input is in the base
// field, so each coordinate of a weight enters its own unsigned dot.
template <u M> AKITA_HD Pair shortDot(const Four *p,const E *w,E z) {
    static_assert(M==4 || M==8 || M==16);
    SmallDot a{},b{},c{},d{};
#pragma unroll
    for (u j=0;j<M/4;++j) {
        Four t=p[j];
#pragma unroll
        for (u r=0;r<4;r++) {
            E y=w[4*j+r];
            a.push(y.c0,left(t.w[r])); b.push(y.c1,left(t.w[r]));
            c.push(y.c0,right(t.w[r]));d.push(y.c1,right(t.w[r]));
        }
    }
    return {z-E{a.finish(),b.finish()},z-E{c.finish(),d.finish()}};
}

#ifndef HOST_TEST
D void partial(E *out,E a,E k) {
    u t=tid();
    a=sum<1>(a);
    k=sum<1>(k);
    __shared__ E s[8];
    if ((t&31)==0) { s[t/32]=a; s[4+t/32]=k; }
    sync();
    if(t<2) { u j=t*4; out[2*group()+t]=(s[j]+s[j+1])+(s[j+2]+s[j+3]); }
}
D void consume(Pair x,Pair y,E w,u choose,E &a,E &k) {
    a=a+w*(choose?y.a*y.b:x.a*x.b);
    k=k+w*((y.a-x.a)*(y.b-x.b));
}
template<bool Keep> D void third(const Four *p,const E *cfg,const E *w,E *parts,E *v,u shift,u choose) {
    u t=tid(),b=group();
    E z=cfg[5+(b>>shift)];
    E a{},k{};
#pragma unroll 1
    for (u i=t;i<512;i+=128) {
        u j=b*1024+2*i;
        Pair x=shortDot<4>(p+j,cfg,z), y=shortDot<4>(p+j+1,cfg,z);
        if constexpr (Keep) {
            u q=b*2048+i;
            v[q]=x.a; v[q+512]=x.b; v[q+1024]=y.a; v[q+1536]=y.b;
        }
        consume(x,y,w[i],choose,a,k);
    }
    partial(parts,a,k);
}
GPU void keepFast(const Four *p,const E *c,const E *w,E *a,E *v,u s,u b) {
    third<true>(p,c,w,a,v,s,b);
}
GPU void replayFast(const Four *p,const E *c,const E *w,E *a,E *v,u s,u b) {
    third<false>(p,c,w,a,v,s,b);
}
GPU void restoreFast(const Four *p,const E *cfg,E *out,u shift) {
    u k=group()*128+tid();
    save(out,k,shortDot<8>(p+2*k,cfg+9,cfg[5+((k/512)>>shift)]));
}

D Pair foldThird(const E *v,const E *cfg,u k) {
    u q=(k/512)*2048+(k%512);
    return line({v[q],v[q+512]},{v[q+1024],v[q+1536]},cfg[4]);
}
D Pair readThird(const E *v,u k) {
    u q=(k/512)*1024+(k%512);
    return {v[q],v[q+512]};
}

// At depth four a CTA still handles 8,192 words. An iteration uses
// two adjacent 16-word tiles. Each pair stays in its own shifted run.
template<u Mode> D void fourth(const Four *p,const E *cfg,const E *w,E *parts,const E *v,E *out,u shift,u choose) {
    u b=group();
    E z=cfg[5+(b>>shift)], a{},k{};
#pragma unroll 1
    for (u i=tid();i<256;i+=128) {
        u j=512*b+2*i;
        Pair x,y;
        if constexpr (Mode==0) {
            x=readThird(v,j); y=readThird(v,j+1);
        } else if constexpr (Mode==1) {
            x=foldThird(v,cfg,j); y=foldThird(v,cfg,j+1);
        } else {
            x=shortDot<8>(p+2*j,cfg+9,z); y=shortDot<8>(p+2*j+2,cfg+9,z);
        }
        if constexpr (Mode==1 || Mode==2) {
            save(out,j,x); save(out,j+1,y);
        }
        consume(x,y,w[i],choose,a,k);
    }
    partial(parts,a,k);
}
#define FOURTH(name,mode) GPU void name(const Four *p,const E *c,const E *w,E *a,const E *v,E *o,u s,u b) { fourth<mode>(p,c,w,a,v,o,s,b); }
FOURTH(scan,0)
FOURTH(foldAndSend,1)
FOURTH(rebuildAndSend,2)
FOURTH(sendOnly,3)
D void saveFourth(E *out,u j,Pair value) {
    u q=(j/256)*512+(j%256);
    out[q]=value.a; out[q+256]=value.b;
}
GPU void foldLast(const E *v,const E *cfg,E *out) {
    u j=group()*128+tid();
    saveFourth(out,j,line(readThird(v,2*j),readThird(v,2*j+1),cfg[33]));
}
GPU void rebuildLast(const Four *p,const E *cfg,E *out,u shift) {
    u j=group()*128+tid();
    saveFourth(out,j,shortDot<16>(p+4*j,cfg+17,cfg[5+((j/256)>>shift)]));
}
#endif
