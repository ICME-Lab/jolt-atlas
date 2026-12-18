#include "fp64.cuh"
#include <random>
#include <cstdio>
#include <cstdlib>
using namespace akita_cuda;
using U=uint64_t;
using U32=uint32_t;
using E=Ext;
using Z=__uint128_t;
#define D inline
#include "carry.cuh"
E ref(E a,E b,E c={}){
    auto x=[](U i,U j){return (Z(i)*j)%modulus;};
    return {U((x(a.c0,b.c0)+2*x(a.c1,b.c1)+c.c0)%modulus),
            U((x(a.c0,b.c1)+x(a.c1,b.c0)+c.c1)%modulus)};
}
void check(E x,E y){if(x.c0!=y.c0||x.c1!=y.c1)std::abort();}
int main(){
    U edge[]={0,1,2,58,59,60,~0u,1ull<<32,modulus-7021,modulus-1};
    std::mt19937_64 g(5537);
    auto draw=[&](){return E{g()%modulus,g()%modulus};};
    unsigned long n=0;
    auto test=[&](E a,E b,E c,E d){
        check(cross59(a,b,c,d),ref(a,b,ref(c,d)));
        check(fma59(a,b,c),ref(b,c,a));
        E delta{U((Z(b.c0)+modulus-a.c0)%modulus),U((Z(b.c1)+modulus-a.c1)%modulus)};
        check(aff59<true>(a,b,c),ref(delta,c,a));
        n++;
    };
    for(U a:edge)for(U b:edge)for(U c:edge)for(U d:edge)
        test({a,b},{c,d},{d,c},{b,a});
    for(int i=0;i<1<<21;i++){
        auto a=draw(),b=draw(),c=draw(),d=draw();test(a,b,c,d);
    }
    Dot59 dp{};E total{};
    E max{modulus-1,modulus-1};
    for(int i=0;i<1<<19;i++){
        E x=i<(1<<18)?max:draw(),y=i<(1<<18)?max:draw();
        dp.add_product(x,y);
        total=ref(x,y,total);
        check(dp.finish(),total);
    }
    Column59 v{~0ull,0,0};
    U z=58;
    for(int i=0;i<1<<20;i++){
        v.push(wide(~0ull,~0ull));
        z=(z+58*58)%modulus;
        if(v.done()!=z)std::abort();
    }
    printf("%lu operations per pattern, 524288 extension partial sums and 1048576 maximal raw products agree.\n",n);
}
