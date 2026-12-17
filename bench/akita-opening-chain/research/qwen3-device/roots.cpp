// Run after device/prepare.py. Exercise all signed words and every
// prefix boundary used by the dense reader before invoking a GPU.
#include "commitment_math.cuh"
#include <cassert>
#include <cstdio>
#include <vector>

int main(){
    using namespace akita_cuda;
    constexpr size_t n=65536;
    std::vector<int16_t> stored(n);
    std::vector<uint64_t> dense(2*n);
    for(size_t i=0;i<n;i++){
        int x=int(i)-32768;
        stored[i]=int16_t(x);
        dense[i]=uint64_t(x<0?__int128(modulus)+x:x);
        assert(root_coefficient(dense.data(),0,i)==dense[i]);
        assert(root_coefficient(stored.data(),n,i)==dense[i]);
        assert(root_coefficient(stored.data(),n,n+i)==0);
    }
    for(size_t live=1;live<n;live+=2){
        assert(root_coefficient(stored.data(),live,live-1)==dense[live-1]);
        assert(root_coefficient(stored.data(),live,live)==0);
    }
    for(unsigned bits=1;bits<=16;bits++){
        unsigned count=(16+bits-1)/bits;
        auto d=commit_decomposition(count,bits);
        for(unsigned level=0;level<count;level++){
            assert(commit_digit(0,level,d)==0);
            for(size_t i=0;i<n;i++)
                assert(commit_digit(root_coefficient(stored.data(),n,i),level,d)==commit_digit(dense[i],level,d));
        }
    }
    puts("65536 signed words, 32768 odd lengths, zero suffix and widths 1 through 16 passed");
}
