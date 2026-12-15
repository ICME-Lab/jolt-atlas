// I0213 and I0214. All kernels use the existing extension field.
#include "../cuda-duplex/work.cu"

// The late pole is a separate one-element draw, after the pooled slopes.
GPU void drawTags(const Duplex *state,const U *best,u bits,u n,u pool,u pole,U *out) {
    const u i=tid();
    if (i>=32) return;
    DuplexWarp tx(*state);
    bool ok=true;
    if (bits) {
        const U k=*best;
        tx.absorb_words(k,1);
        tx.word=keccak(tx.word,i);
        tx.absorb_at=0;
        tx.squeeze_at=1;
        ok=k<(U(1)<<(bits+7)) && !(lane_word(tx.word,0)&((U(1)<<bits)-1));
    }
    E *fields=reinterpret_cast<E*>(out+2);
    ok=draw_extensions(tx,fields,n,pool)&&ok;
    if (pole) {
        E z;
        ok=tx.challenge(z)&&ok;
        if (!i) fields[n]=z;
    }
    tx.absorb_words(i+71,2);
    E after;
    ok=tx.challenge(after)&&ok;
    if (!i) {
        out[0]=*best;
        out[1]=!ok;
        fields[n+pole]=after;
    }
}

D E fourAt(const E *x,u j,u axes) {
    E a=one;
    for (u i=0;i<axes;i++,j>>=2,x+=3) {
        const u d=j&3;
        a=a*(d?x[d-1]:one-x[0]-x[1]-x[2]);
    }
    return a;
}
GPU void expandTags(const E *in,E *out,u axes,u n) {
    const u j=128*group()+tid();
    if (j<n) out[j]=fourAt(in+1,j+1,axes);
}
GPU void expandCounters(const E *in,E *out,u panels) {
    const u j=128*group()+tid(), p=j>>16;
    if (!panels) {
        if (!p) out[j]=fourAt(in+16,j,8);
        else if (j<65536+662) out[j]=fourAt(in+1,j-65535,5);
    } else if (p<panels) {
        const E *x=in+4+51*p;
        E a=one;
        #pragma unroll
        for (u i=0;i<16;i++) a=a*eqBit(j>>i,x[i]);
        out[j]=a;
    }
}

// In physical order a plane occupies 65,536 consecutive rows.
GPU void shortCounts(const u *m,unsigned short *out,u n) {
    const u j=128*group()+tid();
    if (j<n) out[j]=((m[((j>>21)<<16)+(j&65535)]>>((j>>16)&31))&1)?j&65535:0;
}
template<u width, bool direct>
D void start(const u *m,const unsigned short *leaves,E *out,u n) {
    const u j=128*group()+tid();
    if (j>=n) return;
    const E z={73471,991};
    E a=one;
    #pragma unroll
    for (u k=0;k<width;k++) {
        const u t=width*j+k;
        const u r=t&65535;
        u v;
        if (direct) v=((m[((t>>21)<<16)+r]>>((t>>16)&31))&1)?r:0;
        else v=leaves[t];
        a=a*(z-E{v,0});
    }
    out[j]=a;
}
GPU void fromShort4(const u *m,const unsigned short *s,E *out,u n) {start<4,false>(m,s,out,n);}
GPU void fromShort8(const u *m,const unsigned short *s,E *out,u n) {start<8,false>(m,s,out,n);}
GPU void fromCount4(const u *m,const unsigned short *s,E *out,u n) {start<4,true>(m,s,out,n);}
GPU void fromCount8(const u *m,const unsigned short *s,E *out,u n) {start<8,true>(m,s,out,n);}
GPU void parents(E *v,u src,u n) {
    const u j=128*group()+tid();
    if (j<n) v[src+2*n+j]=v[src+2*j]*v[src+2*j+1];
}
