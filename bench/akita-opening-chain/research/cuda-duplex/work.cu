// I0203. Public work and responses in the existing Akita byte stream.
// The alternative header keeps the original permutation as subgroups().
#include "../cuda-leaves/level.cu"

D U bound(U *p) {
    U y;
    asm volatile("ld.relaxed.gpu.global.u64 %0,[%1];":"=l"(y):"l"(p):"memory");
    return y;
}
D void submit(U *p,U x) {
    U y;
    asm volatile("atom.relaxed.gpu.global.min.u64 %0,[%1],%2;":"=l"(y):"l"(p),"l"(x):"memory");
}
D u blocks() {
    u x;
    asm("mov.u32 %0, %%nctaid.x;":"=r"(x));
    return x;
}

GPU void seed(const U *pre,u words,Duplex *state,U *best,u bits) {
    u i=tid();
    if (i>=32) return;
    DuplexWarp tx;
    for (u k=0;k<words;k+=16) {
        u c=min(words-k,16u);
        tx.absorb_words(i<c?pre[k+i]:0,c);
    }
    if (tx.absorb_at==17 && bits) {
        tx.word=keccak(tx.word,i);
        tx.absorb_at=0;
    }
    tx.store(*state);
    if (!i) *best=bits?U(1)<<(bits+7):0;
}

// Benchmark serial latency without transferring a state per permutation.
template<bool legacy> D void sequence(const Duplex *state,u n,U *out) {
    const u i=tid();
    if (i>=32) return;
    U x=i<25?state->words[i]:0;
    for(u k=0;k<n;++k) x=legacy?subgroups(x,i):keccak(x,i);
    if(i<25) out[i]=x;
}
GPU void original(const Duplex *state,u n,U *out) {sequence<true>(state,n,out);}
GPU void cyclic(const Duplex *state,u n,U *out) {sequence<false>(state,n,out);}

template<bool legacy> D void warpSearch(const Duplex *state,U *best,u bits) {
    const u lane=tid()%32;
    const DuplexWarp start(*state);
    const U end=U(1)<<(bits+7), mask=(U(1)<<bits)-1;
    const U step=4*blocks();
    for (U k=4*group()+tid()/32;k<end;k+=step) {
        U seen=lane==0?bound(best):0;
        if(k>=lane_word(seen,0)) return;
        U v=(lane==start.absorb_at?k:start.word);
        U t=legacy?subgroups(v,lane):keccak(v,lane);
        if (!(lane_word(t,0)&mask)) {
            if(!lane) submit(best,k);
            return;
        }
    }
}
GPU void oldScan(const Duplex *s,U *b,u w) {warpSearch<true>(s,b,w);}
GPU void warpScan(const Duplex *s,U *b,u w) {warpSearch<false>(s,b,w);}

// One independent Keccak-f per thread. All 25 accesses have static
// indices after unrolling. Only the first word is needed on a miss.
D U roll(U x,u r) { return r ? ((x<<r)|(x>>(64-r))) : x; }
D U trial(const Duplex *s,U nonce) {
    const u rot[25]={0,1,62,28,27,36,44,6,55,20,3,10,43,25,39,41,45,15,21,8,18,2,61,56,14};
    U v[25];
    #pragma unroll
    for(u i=0;i<25;++i) v[i]=s->absorb==i?nonce:s->words[i];
    #pragma unroll 1
    for (u k=0;k<24;++k) {
        U p[5],b[25];
        #pragma unroll
        for (u x=0;x<5;++x) p[x]=v[x]^v[x+5]^v[x+10]^v[x+15]^v[x+20];
        #pragma unroll
        for (u i=0;i<25;++i) {
            const u a=(i%5+3*(i/5))%5+5*(i%5);
            b[i]=roll(v[a]^p[(a+4)%5]^roll(p[(a+1)%5],1),rot[a]);
        }
        #pragma unroll
        for (u i=0;i<25;++i) {
            const u r=(i/5)*5;
            v[i]=b[i]^(~b[r+(i+1)%5]&b[r+(i+2)%5]);
        }
        v[0]^=round_constant[k];
    }
    return v[0];
}
GPU void threadScan(const Duplex *s,U *best,u bits) {
    const U end=U(1)<<(bits+7), mask=(U(1)<<bits)-1;
    const U step=128*blocks();
    for (U k=128*group()+tid();k<end;k+=step) {
        if (k>=bound(best)) return;
        if (!(trial(s,k)&mask)) {
            submit(best,k);
            return;
        }
    }
}

// An independent warp evaluates the winner and emits the actual pooled
// extension challenges. Shape 2 is a pair of separate one-element draws.
// The final two words test a new message after the guarded responses.
GPU void response(const Duplex *state,const U *best,u bits,u count,u pool,U *out) {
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
    if(!i) out[0]=*best;
    if (count==2) {
        E a,b;
        ok=tx.challenge(a)&&ok;
        ok=tx.challenge(b)&&ok;
        if(!i) {out[2]=a.c0;out[3]=a.c1;out[4]=b.c0;out[5]=b.c1;}
    } else {
        ok=draw_extensions(tx,reinterpret_cast<E*>(out+2),count,pool)&&ok;
    }
    tx.absorb_words(i+71,2);
    E after;
    ok=tx.challenge(after)&&ok;
    if (!i) {
        out[1]=!ok;
        out[2+2*count]=after.c0;
        out[3+2*count]=after.c1;
    }
}
