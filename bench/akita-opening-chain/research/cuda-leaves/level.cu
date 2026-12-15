// I0200. The record of a complete final scalar product level.
// Keep all claims, random draws and the duplex on device.
#include "../short-rebuild/short.cu"
#include "duplex.cuh"
constexpr E one{1,0};

struct State {
    Duplex sponge;
    E claim;
    E message[55];
    E draw[28];
    u error;
};
D E lerp(E r,E x,E y) { return x+r*(y-x); }
D E poly(E r,E x,E y,E k) { return lerp(r,x,y)+(r*(r-one))*k; }
D E eqBit(u lane,E x) {return lane&1 ? x : one-x;}
D E broadcast(E x) {return {lane_word(x.c0,0),lane_word(x.c1,0)};}
D E combine(E x) { return broadcast(sum<1>(x)); }

// Only a complete first warp calls these routines. The public prefix
// is the serialized standalone session followed by the public input.
D E emit(DuplexWarp &tx,State *s,u j,E d,E k) {
    const u i=tid(), off=j ? 2*j-1:0;
    const E value=(j && i<2)?d:k;
    tx.absorb_words(i&1?value.c1:value.c0,j ? 4 : 2);
    E r;
    bool ok=tx.challenge(r);
    if (!i) {
        if (!ok) s->error=1;
        if (j) s->message[off]=d;
        s->message[off+(j!=0)]=k;
        s->draw[j]=r;
    }
    return r;
}
D E stepWire(DuplexWarp &tx,State *s,u j,E &c,E x,E d,E k) {
    E r=emit(tx,s,j,d,k);
    c=c+(r-x)*d+(r*(r-one))*k;
    return r;
}
D E recovered(DuplexWarp &tx,State *s,u j,E &c,E x,E inverse,E a,E k) {
    const E d=(x.c0|x.c1) ? (c-a)*inverse:a-c;
    return stepWire(tx,s,j,c,x,d,k);
}

// Feed the exact eight- and sixteen-term coefficients to the next
// kernels after the draw which makes the corresponding products known.
D void extend(E *cfg,u j,E x,E y,E z,E t) {
    const u i=tid();
    if (j==2) {
        if(i<8) cfg[9+i]=(eqBit(i,x)*eqBit(i>>1,y))*eqBit(i>>2,z);
        if(!i) cfg[4]=z;
    }
    if (j==3) {
        if(i<16) cfg[17+i]=cfg[9+(i&7)]*eqBit(i>>3,t);
        if(!i) cfg[33]=t;
    }
}
D Pair faceDK(const E *v,E z,E r) {
    return {poly(r,v[2]-z*v[3],v[4]-z*v[5],v[1]-v[0]),poly(r,v[6],v[7],v[8])};
}

// All 31 or 9 sufficient statistics were produced before the first
// draw. Future coordinates still use their old Boolean averages.
template<u width> D void prefix(State *s,const U *pre,u len,const E *x,const E *prior,
                               const E *v,E *cfg,u g) {
    u i=tid();
    if (i>=32) return;
    DuplexWarp tx;
    for(u k=0;k<len;k+=16) {
        u c=min(16u,len-k);
        tx.absorb_words(i<c ? pre[k+i]:0,c);
    }
    if(!i) s->error=0;
    const E *row=v+width*(i%g);
    const E z=cfg[5+(i%g)];
    E a=prior[0], b=prior[1];
    E claim=lerp(x[0],a,b);
    E k=lerp(x[1],row[0],row[1]);
    if constexpr(width==31) k=lerp(x[2],k,lerp(x[1],row[9],row[10]));
    E r=stepWire(tx,s,0,claim,x[0],b-a,combine(i<g ? k:E{}));
    Pair l=faceDK(row,z,r),h{},p=l;
    if constexpr(width==31) {
        h=faceDK(row+9,z,r);
        p=line(l,h,x[2]);
    }
    E d=combine(i<g?p.a:E{}), cur=combine(i<g?p.b:E{});
    E t=stepWire(tx,s,1,claim,x[1],d,cur);
    if(i<4) cfg[i]=eqBit(i,r)*eqBit(i>>1,t);
    if constexpr(width==31) {
        E lo=poly(r,row[27]-z*row[28],row[29]-z*row[30],row[9]-row[0]);
        E slope=lo+t*(h.a-l.a)+t*(t-one)*(h.b-l.b);
        E bend=poly(t,poly(r,row[18],row[19],row[22]),poly(r,row[20],row[21],row[23]),
                      poly(r,row[24],row[25],row[26]));
        E diff=combine(i<g?slope:E{}), lead=combine(i<g?bend:E{});
        E u3=stepWire(tx,s,2,claim,x[2],diff,lead);
        extend(cfg,2,r,t,u3,E{});
    }
    if(!i) s->claim=claim;
    tx.store(s->sponge);
}
#define PREFIX(name,w) GPU void name(State *s,const U *pre,u len,const E *x,const E *prior,const E *v,E *cfg,u g){prefix<w>(s,pre,len,x,prior,v,cfg,g);}
PREFIX(beginTwo,9)
PREFIX(beginThree,31)

GPU void nextDraw(State *s,const E *x,const E *inv,const E *v,E *cfg,u g,u j) {
    const u i=tid();
    if (i>=32) return;
    DuplexWarp tx(s->sponge);
    E a=combine(i<g?v[2*i]:E{}), k=combine(i<g?v[2*i+1]:E{});
    E c=s->claim;
    E r=recovered(tx,s,j,c,x[j],inv[j],a,k);
    extend(cfg,j,s->draw[0],s->draw[1],j==2?r:E{},j==3?r:E{});
    if (!i) s->claim=c;
    tx.store(s->sponge);
}

// After the fourth draw the word-based last pass emits one ordered
// pair per 32 words. Fuse this with the fifth message instead of
// storing planes and reading them again. For later steps the preceding
// table has exactly twice as many pairs as the output.
template<bool Raw> D void produce(const Four *p,const E *cfg,const State *s,u j,u count,u shift,
                                  const E *lo,const Pair *in,Pair *out,E *part,u choose) {
    const u i=tid(), row=128*group()+i, pos=2*row;
    E a{},k{};
    if(row<count) {
        Pair l,r;
        if constexpr(Raw) {
            E z=cfg[5+((row/128)>>shift)];
            l=shortDot<16>(p+4*pos,cfg+17,z);
            r=shortDot<16>(p+4*pos+4,cfg+17,z);
        } else {
            E t=s->draw[j-1];
            l=line(in[2*pos],in[2*pos+1],t);
            r=line(in[2*pos+2],in[2*pos+3],t);
        }
        out[pos]=l; out[pos+1]=r;
        consume(l,r,lo[i],choose,a,k);
    }
    partial(part,a,k);
}
#define PASS(name,raw) GPU void name(const Four *p,const E *cfg,const State *s,u j,u count,u shift,const E *lo,const Pair *in,Pair *out,E *part,u choose){produce<raw>(p,cfg,s,j,count,shift,lo,in,out,part,choose);}
PASS(afterFour,true)
PASS(afterDraw,false)

D Pair blockSum(Pair p) {
    u t=tid();
    p.a=sum<1>(p.a);
    p.b=sum<1>(p.b);
    __shared__ Pair parts[4];
    if(!(t&31)) parts[t/32]=p;
    sync();
    Pair a=parts[0],b=parts[1],c=parts[2],d=parts[3];
    return {(a.a+b.a)+(c.a+d.a),(a.b+b.b)+(c.b+d.b)};
}
GPU void reduceDraw(State *s,const E *x,const E *inv,const E *part,const E *hi,u n,u j) {
    Pair p{};
    for(u k=tid();k<n;k+=128) {
        p.a=p.a+hi[k]*part[2*k];
        p.b=p.b+hi[k]*part[2*k+1];
    }
    p=blockSum(p);
    if(tid()<32) {
        DuplexWarp tx(s->sponge);
        E c=s->claim;
        recovered(tx,s,j,c,x[j],inv[j],p.a,p.b);
        if(!tid()) s->claim=c;
        tx.store(s->sponge);
    }
}

// Enter after round j-1 with 2 to 256 rows left to fold. A single CTA
// owns the remaining pairs. Each warp finishes its current term before
// the first warp is allowed to absorb the two message elements.
GPU void finishLevel(State *s,const E *x,const E *inv,const Pair *in,const E *suffix,
                     u j,u length,u m,E *packet) {
    const u i=tid();
    __shared__ Pair v[128];
    __shared__ E coin;
    if(i<length/2) v[i]=line(in[2*i],in[2*i+1],s->draw[j-1]);
    sync();
    E c=s->claim;
    DuplexWarp tx(s->sponge);
    for (;j<m;++j) {
        length/=2;
        Pair a{},b{},part{};
        if(i<length/2) {
            a=v[2*i]; b=v[2*i+1];
            consume(a,b,suffix[length/2+i],!(x[j].c0|x[j].c1),part.a,part.b);
        }
        part=blockSum(part);
        if(i<32) {
            E t=recovered(tx,s,j,c,x[j],inv[j],part.a,part.b);
            if(!i) coin=t;
        }
        sync();
        if(i<length/2) v[i]=line(a,b,coin);
        sync();
    }
    if(i<32) {
        Pair a=v[0];
        E r=emit(tx,s,m,a.a,a.b);
        if(!i) {
            E test=a.a*a.b;
            if(test.c0!=c.c0 || test.c1!=c.c1) s->error=2;
            s->claim=lerp(r,a.a,a.b);
        }
        tx.store(s->sponge);
    }
    sync();
    if (i<2*m+1) packet[i]=s->message[i];
    if (i<m+1) packet[2*m+1+i]=s->draw[i];
    if (!i) {packet[3*m+2]=s->claim; packet[3*m+3]={s->error,0};}
}
