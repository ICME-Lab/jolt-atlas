// Compare the three register traversals with the staged twist and DIF.
#include "commitment_math.cuh"
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdio>
#include <random>
#include <set>
#include <vector>
using namespace akita_cuda;
#include "signed_twist.cuh"

constexpr int N=2048;
using Poly=std::array<unsigned,N>;
using In=std::array<int16_t,N>;
template<bool Lazy>
Poly regs(const In& in,unsigned p,const CommitTwiddle* w){
    Poly tmp{},out{};
    for(int t=0;t<128;t++){
        unsigned a[16];
        for(int j=0;j<16;j++){
            int v=in[t+128*j];
            a[j]=Lazy ? unsigned(v)+p : (v<0 ? unsigned(v)+p : unsigned(v));
        }
        digit<Lazy,0,4>(a,0,p,w);
        for(int j=0;j<16;j++)tmp[normal_index(j,t)]=a[j];
    }
    for(int t=0;t<128;t++){
        unsigned a[16];
        for(int j=0;j<16;j++)a[j]=tmp[middle_index(j,t)];
        digit<Lazy,4,4>(a,reverse4(t/8),p,w);
        for(int j=0;j<16;j++)tmp[middle_index(j,t)]=a[j];
    }
    for(int t=0;t<128;t++){
        unsigned a[16];
        for(int j=0;j<16;j++)a[j]=tmp[last_index(j,t)];
        column_pass<Lazy>(a,t,p,w);
        for(int j=0;j<16;j++)tmp[last_index(j,t)]=a[j];
    }
    for(int i=0;i<N;i++){
        unsigned x=tmp[normal_index(i/128,i%128)];
        out[i]=Lazy ? trim_prime(trim_prime(x,2*p),p) : x;
    }
    return out;
}

int main(){
    for(auto f:{normal_index,middle_index,last_index}){
        std::set<unsigned> set;
        for(int k=0;k<16;k++)for(int w=0;w<4;w++){
            unsigned banks=0;
            for(int t=32*w;t<32*(w+1);t++){
                unsigned i=f(k,t);
                assert(i<N&&set.insert(i).second);
                banks|=1u<<(i%32);
            }
            assert(banks==~0u);
        }
        assert(set.size()==N);
    }
    std::mt19937 gen(0x0534f815);
    for(unsigned p:{commit_primes[0],commit_primes[1]}){
        unsigned psi=1;
        for(unsigned z=2;psi==1;z++){
            unsigned t=commit_pow(z,(p-1)/(2*N),p);
            if(commit_pow(t,N,p)!=1)psi=t;
        }
        assert(commit_pow(psi,N,p)==p-1&&p<(1u<<30)&&p>32768);
        std::array<CommitTwiddle,N> roots;
        for(int i=0;i<N;i++)roots[i]=commit_twiddle(commit_pow(psi,i,p),p);
        unsigned cases=0;
        for(int kind=0;kind<352;kind++){
            In x{};
            for(int i=0;i<N;i++){
                if(kind<=3)x[i]=std::array<int,4>{0,32767,-32768,-1}[kind];
                else if(kind<10)x[i]=(i>>(kind-4))&1?32767:-32768;
                else if(kind<32)x[i]=i==(1<<((kind-10)%11))-(kind>=21)?-1:0;
                else x[i]=int(gen()%65536)-32768;
            }
            if(kind>=32&&kind<96)std::fill(x.begin()+(kind-32)*32+13,x.end(),0);
            Poly ref{};
            for(int i=0;i<N;i++)ref[i]=uint64_t(int(p)+x[i])*roots[i].value%p;
            for(int h=N/2;h;h/=2){
                for(int b=0;b<N;b+=2*h)for(int i=0;i<h;i++){
                    uint64_t l=ref[b+i],r=ref[b+i+h];
                    ref[b+i]=(l+r)%p;
                    ref[b+i+h]=(l+p-r)*roots[i*(N/h)].value%p;
                }
            }
            assert(regs<false>(x,p,roots.data())==ref);
            assert(regs<true>(x,p,roots.data())==ref);
            if(kind==133)for(unsigned k=0;k<N;k++){
                unsigned rev=0;
                for(int j=0;j<11;j++)rev=(rev<<1)+((k>>j)&1);
                const unsigned w=commit_pow(psi,2*rev+1,p);
                uint64_t z=0;
                for(int i=N-1;i>=0;i--)z=(z*w+int(p)+x[i])%p;
                assert(z==ref[k]);
            }
            cases++;
        }
        printf("prime %u psi %u polynomials %u coordinates %u horner %d\n",p,psi,cases,cases*N,N);
    }
}
