#include "fp64.fold"
#include <array>
#include <cstdio>
#include <random>
using namespace akita_cuda;
using Z = __uint128_t;
unsigned long checked;
void check(Wide a, Wide b) {
    auto canonical=[](Wide x){ return ((Z(x.hi)<<64) | x.lo)%modulus; };
    if(reduce(a)!=canonical(a)||reduce_pair(a,b)!=(canonical(a)+canonical(b))%modulus)
        std::abort();
    ++checked;
}
int main() {
    uint64_t edge[]={0,1,2,58,59,60,~0u,1ull<<32,modulus-7021,
                    modulus-1,modulus,modulus+1,~0ull};
    for(auto i:edge) for(auto j:edge) for(auto k:edge) for(auto l:edge)
        check({i,j},{k,l});
    std::mt19937_64 gen(33);
    for(int i=0;i<(1<<22);i++) check({gen(),gen()},{gen(),gen()});
    std::printf("%lu wide sums and single reductions agree with uint128 remainders\n",checked);
}
