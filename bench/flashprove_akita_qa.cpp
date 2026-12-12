// c++ -std=c++17 -O3 -Icuda/qwen/build/akita-grouped bench/flashprove_akita_qa.cpp -o /tmp/qa && /tmp/qa
// Algebra only. Synthetic packed qa and test challenges, no transcript or PCS proof.
#include "fp64.cuh"
#include <cassert>
#include <iostream>
#include <random>
#include <vector>
using namespace akita_cuda;
using V = std::vector<Ext>;
constexpr Ext one{1,0};
bool same(Ext x, Ext y) {return x.c0==y.c0 && x.c1==y.c1;}
Ext power(Ext a,uint64_t n){
    Ext v=one;
    for(;n;n>>=1,a=square(a)) if(n&1) v=v*a;
    return v;
}
Ext inv(Ext a){
    Ext conj{a.c0,sub(0,a.c1)};
    Ext v=conj*power(a*conj,modulus-2);
    assert(same(a*v,one));
    return v;
}
V eq(const V& point){
    V t{one};
    for(auto r:point){
        int m=t.size(); t.resize(2*m);
        for(int i=0;i<m;i++){t[i+m]=t[i]*r;t[i]=t[i]-t[i+m];}
    }
    return t;
}
Ext dot(const V& a,const V& b){
    Ext v{};
    for(size_t i=0;i<a.size();i++) v=v+a[i]*b[i];
    return v;
}
int main(){
    constexpr int rows=(65536+2)/3, cols=1536, chunk=512;
    std::mt19937_64 gen(423);
    auto challenge=[&](){return Ext{gen()%modulus,gen()%modulus};};
    std::vector<uint64_t> qa(rows*cols);
    for(auto& v:qa) v=gen()&((1ULL<<58)-1);
    for(int j=0;j<cols;j++) qa[(rows-1)*cols+j]&=(1<<18)-1;
    for(int segment=0;segment<2;segment++){
        Ext chi=challenge(), x=power(chi,128), scale=one;
        V rp;
        for(Ext a=x;rp.size()<15;a=square(a)){
            scale=scale*(one+a); rp.push_back(a*inv(one+a));
        }
        V rw=eq(rp), L(cols), P(cols);
        for(auto& l:L) for(int u=0;u<128;u++) l=l*chi+signed_digit(int(gen()%3)-1);
        Ext direct{},w=one;
        for(int i=0;i<rows;i++,w=w*x){
            assert(same(w,scale*rw[i]));
            Ext t{};
            for(int j=0;j<cols;j++){
                Ext v{qa[i*cols+j],0};
                P[j]=P[j]+rw[i]*v;
                t=t+L[j]*v;
            }
            direct=direct+w*t;
        }
        assert(same(direct,scale*dot(P,L)));
        assert(!same(L[0]*L[3],L[1]*L[2]));
        // Three simultaneous dot products. Sumcheck only the nine low column bits.
        V cp;
        Ext target=direct;
        for(int n=chunk;n>1;n/=2){
            Ext g[3]{};
            for(int b=0;b<3;b++) for(int j=0;j<n;j+=2){
                int k=b*chunk+j;
                for(int u=0;u<3;u++){
                    Ext z{uint64_t(u),0};
                    g[u]=g[u]+scale*fold(P[k],P[k+1],z)*fold(L[k],L[k+1],z);
                }
            }
            assert(same(target,g[0]+g[1]));
            Ext z=challenge(); cp.push_back(z);
            target=g[0]+z*(g[1]-g[0])+z*(z-one)*inv({2,0})*(g[2]-g[1]-g[1]+g[0]);
            for(int b=0;b<3;b++) for(int j=0;j<n/2;j++){
                int k=b*chunk+2*j;
                for(auto t:{&P,&L}) (*t)[b*chunk+j]=fold((*t)[k],(*t)[k+1],z);
            }
        }
        V cw=eq(cp);
        Ext final{};
        for(int b=0;b<3;b++){
            Ext y{};
            for(int i=0;i<rows;i++) for(int j=0;j<chunk;j++)
                y=y+rw[i]*cw[j]*Ext{qa[i*cols+b*chunk+j],0};
            assert(same(y,P[b*chunk]));
            final=final+scale*L[b*chunk]*y;
        }
        assert(same(final,target));
        std::cout<<"case="<<segment<<" live="<<rows*cols<<" row_bits=15 column_rounds="<<cp.size()
                 <<" final_values=3 direct="<<direct.c0<<","<<direct.c1<<" PASS\n";
    }
}
