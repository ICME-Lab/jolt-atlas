// I0217. A resident count tree with up to sixteen panels and two points.
// The raw input is only a table of 32-bit counts and public constants.
#include "../device-tags/device.cu"

struct Forest {
    Duplex tx;
    E x[28], y[28], z[32], t;
    Pair edge;
    E claim;
    u used, error;
    E wire[1920];
};

D E masked(const u *m,const unsigned short *shorts,u i,u np,E z,bool direct) {
    const u j=i%(np<<21);
    const u row=j&65535;
    u v;
    if (direct) v=((m[((j>>21)<<16)+row]>>((j>>16)&31))&1)?row:0;
    else v=shorts[j];
    return z-E{v,0};
}

template<u W, bool direct>
D E source(const u *m,const unsigned short *shorts,const E *z,const E *stored,u i,u np) {
    if (!W) return stored[i];
    const E shift=z[(i*W)>>21];
    E a=one;
    #pragma unroll
    for (u j=0;j<W;j++) a=a*masked(m,shorts,i*W+j,np,shift,direct);
    return a;
}

template<u W, bool direct>
D void saveCounts(const u *m,const unsigned short *shorts,const E *z,u np,u length,E *dst) {
    const u i=128*group()+tid();
    if (i<length) dst[i]=source<W,direct>(m,shorts,z,nullptr,i,np);
}
#define SAVE(name,w,d) GPU void name(const u *m,const unsigned short *s,const E *z,u np,u n,E *out) {saveCounts<w,d>(m,s,z,np,n,out);}
SAVE(saveDirect4,4,true)
SAVE(saveDirect8,8,true)
SAVE(saveShort4,4,false)

GPU void joinCounts(Forest *s,const U *pre,u words,const E *z,u groups,
                    const E *roots,u k,u pool) {
    const u t=tid(), n=1u<<k;
    for (u i=t;i<n;i+=128) s->wire[i]=roots[i];
    if (t<groups) s->z[t]=z[t];
    if (t<32) {
        DuplexWarp tx;
        const U *v=reinterpret_cast<const U*>(roots);
        for (u i=0;i<words;i+=16) {
            const u take=min(words-i,16u);
            tx.absorb_words(t<take?pre[i+t]:0,take);
        }
        for (u i=0;i<2*n;i+=16) tx.absorb_words(t<16?v[i+t]:0,16);
        const bool ok=draw_extensions(tx,s->x,k,pool);
        tx.store(s->tx);
        if(!t) { s->used=n; s->error=!ok; s->t=E{}; }
    }
    sync();
    Pair a{};
    for (u i=t;i<n/2;i+=128) {
        E v=one;
        for (u j=1;j<k;j++) v=v*eqBit(i>>(j-1),s->x[j]);
        a.a=a.a+roots[2*i]*v;
        a.b=a.b+roots[2*i+1]*v;
    }
    a=blockSum(a);
    if (!t) { s->edge=a; s->claim=lerp(s->x[0],a.a,a.b); }
}

// Split each suffix around the same boundary. The length is the
// position of the leading bit, and the index is the remaining suffix.
GPU void suffixWeights(const Forest *s,E *mask,u d) {
    const u i=128*group()+tid(), low=d/2, high=d-1-low;
    const u cut=2u<<low;
    const bool upper=i>=cut;
    const u h=upper?i-cut:i;
    if (!h || h>=(2u<<(upper?high:low))) return;
    u n;
    asm("clz.b32 %0,%1;":"=r"(n):"r"(h));
    n=31-n;
    E a=one;
    const u start=(upper?d:low+1)-n;
    for (u j=0;j<n;j++) a=a*eqBit(h>>j,s->x[start+j]);
    mask[(upper?8192:0)+h]=a;
}

D E atSuffix(const E *mask,u d,u j,u i) {
    const u low=d/2, n=d-1-j;
    const u a=low>j?low-j:0, b=n-a;
    const u x=1u<<a;
    return mask[x+(i&(x-1))]*mask[8192+(1u<<b)+(i>>a)];
}

// Initial two passes may read materialized products or rebuild directly
// from the histogram. All later passes fuse the previous fold and this
// round's message. The endpoint difference needs no inversion.
template<u W, bool direct>
D void forestPass(const Forest *s,const u *m,const unsigned short *shorts,const E *in,
                  Pair *out,Pair *partial,const E *mask,u np,u d,u j) {
    Pair sum{};
    const u n=1u<<(d-1-j);
    const E t=j?s->y[j-1]:E{};
    for(u i=128*group()+tid();i<n;i+=128*blocks()) {
        Pair a,b;
        if (!j) {
            a={source<W,direct>(m,shorts,s->z,in,4*i,np),
               source<W,direct>(m,shorts,s->z,in,4*i+1,np)};
            b={source<W,direct>(m,shorts,s->z,in,4*i+2,np),
               source<W,direct>(m,shorts,s->z,in,4*i+3,np)};
        } else {
            Pair v[4];
            #pragma unroll
            for(u k=0;k<4;k++) {
                const u p=8*i+2*k;
                v[k]={source<W,direct>(m,shorts,s->z,in,p,np),
                      source<W,direct>(m,shorts,s->z,in,p+1,np)};
            }
            a=line(v[0],v[1],t); b=line(v[2],v[3],t);
            out[2*i]=a; out[2*i+1]=b;
        }
        const E w=atSuffix(mask,d,j,i);
        if (j) sum.a=sum.a+w*(b.a*b.b-a.a*a.b);
        sum.b=sum.b+w*((b.a-a.a)*(b.b-a.b));
    }
    sum=blockSum(sum);
    if (!tid()) partial[group()]=sum;
}
#define PASSCOUNT(name,w,h) GPU void name(const Forest *s,const u *m,const unsigned short *b,const E *in,Pair *out,Pair *p,const E *mask,u np,u d,u j) {forestPass<w,h>(s,m,b,in,out,p,mask,np,d,j);}
PASSCOUNT(savedPass,0,true)
PASSCOUNT(directOne,1,true)
PASSCOUNT(directTwo,2,true)
PASSCOUNT(directFour,4,true)
PASSCOUNT(shortOne,1,false)
PASSCOUNT(shortTwo,2,false)

D void transmit(DuplexWarp& tx,Forest *s,u &index,E a,E b,u count) {
    const u i=tid();
    const E v=i<2?a:b;
    tx.absorb_words(i&1?v.c1:v.c0,2*count);
    if (!i) {
        s->wire[index]=a;
        if (count==2) s->wire[index+1]=b;
    }
    index+=count;
}

GPU void finishRound(Forest *s,const Pair *partial,u n,const Pair *final,u d,u j,u last) {
    Pair v{};
    const u i=tid();
    for (u l=i;l<n;l+=128) {
        v.a=v.a+partial[l].a; v.b=v.b+partial[l].b;
    }
    v=blockSum(v);
    if (i>=32) return;
    DuplexWarp tx(s->tx);
    u length=s->used;
    const E dx=j?v.a:s->edge.b-s->edge.a;
    const E old=s->x[j];
    const E before=s->claim;
    transmit(tx,s,length,j?dx:v.b,v.b,j?2:1);
    E r;
    bool ok=tx.challenge(r);
    E c=before+(r-old)*dx+r*(r-one)*v.b;
    if (!i) s->y[j]=r;
    if (j+1==d) {
        const Pair p=line(final[0],final[1],r);
        const E test=p.a*p.b;
        const u count=(last || !(c.c0|c.c1))?2:1;
        transmit(tx,s,length,p.a,p.b,count);
        E u0{};
        if (last) ok=tx.challenge(u0)&&ok;
        if (!i) {
            if(test.c0!=c.c0 || test.c1!=c.c1) s->error=2;
            s->edge=p;
            s->x[0]=u0;
            for (u k=0;k<j;k++) s->x[k+1]=s->y[k];
            s->x[j+1]=r;
            c=lerp(u0,p.a,p.b);
        }
    }
    tx.store(s->tx);
    if (!i) {
        s->claim=c;
        s->used=length;
        if (!ok) s->error=1;
    }
}

// F1474–F1476. The panel weights come from the preceding point. Its
// highest coordinate is the copy bit. Siblings share a shift difference.
GPU void removeCopy(Forest *s,u np,u depth) {
    if (tid()) return;
    const E t=s->x[depth];
    E v{};
    for (u j=0;j<np;j++) {
        E w=one;
        for(u k=20;k<depth;k++) w=w*eqBit(j>>(k-20),s->x[k]);
        const E a=s->z[j], b=s->z[j+np], delta=b-a;
        v=v+w*delta*delta;
        s->z[j]=lerp(t,a,b);
    }
    v=v*t*(one-t);
    s->edge.a=s->edge.a-v;
    s->edge.b=s->edge.b-v;
    s->claim=s->claim-v;
    s->t=t;
}

GPU void exportForest(const Forest *s,E *p,u n) {
    const u i=tid();
    if (i<n) p[1+i]=s->x[i];
    if (!i) {
        p[0]={s->used,s->error};
        p[n+1]=s->claim;
        p[n+2]=s->edge.a;
        p[n+3]=s->edge.b;
        p[n+4]=s->t;
    }
    for (u j=i;j<s->used;j+=128) p[n+5+j]=s->wire[j];
}
