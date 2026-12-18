// I0768, F5716-F5725. One 2048-word transform in a 128-thread CTA.
// The host checker uses the same index maps and butterfly arithmetic.
AKITA_HD constexpr unsigned reverse4(unsigned k) {
    return (k&1)*8 + (k&2)*2 + (k&4)/2 + (k&8)/8;
}
AKITA_HD unsigned tile_index(unsigned high, unsigned middle, unsigned low) {
    return (128*high + 8*middle + low) ^ (8*(high&3) + (high&7));
}
AKITA_HD unsigned normal_index(unsigned k, unsigned t) {
    return tile_index(k,t/8,t%8);
}
AKITA_HD unsigned middle_index(unsigned k, unsigned t) {
    return tile_index(t/8,k,t%8);
}
AKITA_HD unsigned last_index(unsigned k, unsigned t) {
    return tile_index(t%8+8*(k/8),t/8,k%8);
}
AKITA_HD unsigned trim_prime(unsigned x, unsigned p) {
    return x >= p ? x-p : x;
}

template<bool Lazy, int Before, int Depth, int Step=0>
AKITA_HD void digit(unsigned* a, unsigned prefix, unsigned p, const CommitTwiddle* roots) {
    constexpr int gap = 1 << (Depth-Step-1);
    #pragma unroll
    for (unsigned g=0; g<(1u<<Step); ++g) {
        const unsigned k = prefix + ((reverse4(g) >> (4-Step)) << Before);
        const CommitTwiddle w = roots[(2*k+1) << (10-Before-Step)];
        #pragma unroll
        for (int j=0; j<gap; ++j) {
            const int i=2*g*gap+j;
            unsigned x=a[i], y=a[i+gap];
            if constexpr (Lazy) {
                x=trim_prime(x,2*p);
                const unsigned q=uint64_t(y)*w.shoup >> 32;
                const unsigned v=y*w.value-q*p;
                a[i]=x+v;
                a[i+gap]=x+2*p-v;
            } else {
                const unsigned v=commit_mul(y,w,p);
                a[i]=commit_add(x,v,p);
                a[i+gap]=commit_sub(x,v,p);
            }
        }
    }
    if constexpr (Step+1<Depth) digit<Lazy,Before,Depth,Step+1>(a,prefix,p,roots);
}

template<bool Lazy>
AKITA_HD void column_pass(unsigned* a, unsigned t, unsigned p, const CommitTwiddle* roots) {
    #pragma unroll
    for (unsigned j=0; j<2; ++j) {
        unsigned prefix=reverse4(t%8+8*j)+16*reverse4(t/8);
        digit<Lazy,8,3>(a+8*j,prefix,p,roots);
    }
}

#ifdef __CUDACC__
template<bool Lazy>
__global__ void signed_twist(Transform tr, const int16_t* src, size_t size, size_t start,
                             size_t polynomials, uint32_t* out) {
    __shared__ unsigned left[2048], right[2048];
    const unsigned t=threadIdx.x;
    const unsigned p=tr.crt.primes[blockIdx.y].value;
    const auto* roots=tr.roots+8192*blockIdx.y+4096;
    const size_t base=start+2048*size_t(blockIdx.x);
    unsigned a[16];
    #pragma unroll
    for (int i=0; i<16; ++i) {
        const size_t j=base+128*i+t;
        const int v=j<size ? src[j] : 0;
        a[i]=Lazy ? unsigned(v)+p : (v<0 ? unsigned(v)+p : unsigned(v));
    }
    digit<Lazy,0,4>(a,0,p,roots);
    #pragma unroll
    for (int i=0; i<16; ++i) left[normal_index(i,t)]=a[i];
    __syncthreads();
    #pragma unroll
    for (int i=0; i<16; ++i) a[i]=left[middle_index(i,t)];
    digit<Lazy,4,4>(a,reverse4(t/8),p,roots);
    #pragma unroll
    for (int i=0; i<16; ++i) right[middle_index(i,t)]=a[i];
    __syncthreads();
    #pragma unroll
    for (int i=0; i<16; ++i) a[i]=right[last_index(i,t)];
    column_pass<Lazy>(a,t,p,roots);
    #pragma unroll
    for (int i=0; i<16; ++i) left[last_index(i,t)]=a[i];
    __syncthreads();
    const size_t output=(polynomials*blockIdx.y+blockIdx.x)*2048;
    #pragma unroll
    for (int i=0; i<16; ++i) {
        unsigned x=left[normal_index(i,t)];
        if constexpr (Lazy) x=trim_prime(trim_prime(x,2*p),p);
        out[output+128*i+t]=x;
    }
}
#endif
