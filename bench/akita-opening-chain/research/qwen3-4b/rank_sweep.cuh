// Host remainders here are test vectors, outside the GPU proof transaction.
namespace q4 {
struct Sweep { Ext x,y; };
struct SweepOut { Ext back,sum,delta,prod,mark,quotient,bits,raw,up,small,acc,limit; unsigned err; };
G void run_sweep(const Sweep* in,SweepOut* out,int n){
    for(int i=gid(); i<n; i+=stride()){
        auto x=in[i].x,y=in[i].y;
        E a=inside({x.c0%modulus,x.c1%modulus}),b=inside({y.c0%modulus,y.c1%modulus});
        out[i].err=0;
        E u=zero(a)?ONE:a;
        E inverse=reciprocal(u,&out[i].err);
        E v{~U(0),modulus};
        WeightedDot acc{};
        int ways=i%1024?1+i%16:256;
        for(int j=0;j<ways;j++)acc.put(a,b);
        unsigned top=(1u<<20)-1;
        Ext limit{fold59(x.c0,x.c1,top),fold59(y.c0,y.c1,top)};
        out[i]={outside(a),outside(a+b),outside(a-b),outside(a*b),outside(at_mark(a)),
                outside(u*inverse),wire_field(&a,0,-16),wire_field(&v,0,0),outside(scale_signed(a,int(y.c0))),
                outside(scale_gap(a,U32(y.c1)&((1u<<26)-1))),outside(acc.value()),limit,out[i].err};
    }
}
inline int test_sweep(){
    using Big=__uint128_t;
    std::vector<Sweep> src;
    const U edge[]={0,1,2,58,59,60,0xfffffffe,0xffffffff,1ULL<<32,
        (1ULL<<32)+1,1ULL<<63,modulus-59,modulus-1,modulus,modulus+1,~U(0)};
    for(U a:edge)for(U b:edge)for(U c:edge)for(U d:edge)src.push_back({{a,b},{c,d}});
    for(U x:edge)for(U y:edge)for(int k:{INT_MIN,INT_MAX,-1,0,1}){
        src.push_back({{x,y},{U(k),(1ull<<26)-1}});
    }
    U seed=0xaabbed023ffe9073ULL;
    auto next=[&](){seed^=seed<<13;seed^=seed>>7;seed^=seed<<17;return seed;};
    for(int j=0;j<262144;j++)src.push_back({{next(),next()},{next(),next()}});
    auto in=device::alloc<Sweep>(src.size());
    auto out=device::alloc<SweepOut>(src.size());
    GPU(cudaMemcpy(in,src.data(),src.size()*sizeof(Sweep),cudaMemcpyHostToDevice));
    run_sweep<<<blocks(src.size()),256>>>(in,out,int(src.size()));
    GPU(cudaGetLastError());
    auto got=device::download(out,src.size());
    auto mul=[](U a,U b){return Big(a)*b%modulus;};
    for(size_t i=0;i<src.size();i++){
        auto x=src[i].x,y=src[i].y;
        const auto& t=got[i];
        auto check=[&](Ext v,Big a,Big b){
            need(v.c0==a%modulus&&v.c1==b%modulus,"rank arithmetic");
        };
        check(t.back,x.c0,x.c1);
        check(t.bits,x.c0,x.c1);
        need(t.raw.c0==~U(0)&&t.raw.c1==modulus,"raw commitment");
        check(t.sum,Big(x.c0)+y.c0,Big(x.c1)+y.c1);
        check(t.delta,Big(x.c0)+modulus-y.c0%modulus,Big(x.c1)+modulus-y.c1%modulus);
        check(t.prod,mul(x.c0,y.c0)+2*mul(x.c1,y.c1),mul(x.c0,y.c1)+mul(x.c1,y.c0));
        int ways=i%1024?1+i%16:256;
        check(t.acc,ways*(mul(x.c0,y.c0)+2*mul(x.c1,y.c1)),ways*(mul(x.c0,y.c1)+mul(x.c1,y.c0)));
        auto high=[](Ext v){return Big(v.c0)+59*Big(v.c1)+3481ULL*((1u<<20)-1);};
        check(t.limit,high(x),high(y));
        check(t.mark,Big(2)*x.c1,x.c0);
        I k=int(y.c0);
        U m=k>=0?U(k):modulus-U(-k), u=y.c1&((1ull<<26)-1);
        check(t.up,mul(x.c0,m),mul(x.c1,m));
        check(t.small,mul(x.c0,u),mul(x.c1,u));
        need(t.err==0,"inverse");
        check(t.quotient,1,0);
    }
    GPU(cudaFree(out));GPU(cudaFree(in));
    printf("ok rank %d %zu\n",Q4_ARITH,src.size());
    return 0;
}
} // namespace q4
