// I0278. Compare exact dyadic partitions and compact prefixes on real Q10 data.
#include <cassert>
#include <cmath>
#include <cstdint>
#include <algorithm>
using I = int64_t;
using Z = __int128_t;
constexpr Z p=(Z(1)<<64)-59;
constexpr I T=63<<20;
static Z H(I x){ return Z(x)*(x-1)/2; }
static I ceilroot(Z n){
    I r=std::sqrt((long double)n);
    while(Z(r)*r<n)++r;
    while(r && Z(r-1)*(r-1)>=n)--r;
    return r;
}
// Families: uncentered, mean centered, free triangular center.
// The extra width at index 11 is the mixed tree. Five counters are
// candidate blocks, raw passes, lifted passes, participating rows and pairs.
using Counters = I[3][12][3][5];
extern "C" void assess(int n,const I *scores,const I *delta,I q2,I k2,I v2,Counters &out) {
    assert(n<=1024);
    I A[]={ceilroot(Z(q2)*k2),ceilroot(Z(q2)*v2)};
    assert(A[0]<(1L<<54) && A[1]<(1L<<54));
    bool pass[11][256][3]{};
    for(int i=0;i<n;++i){
        auto s=scores+n*i;
        I m=*std::max_element(s,s+i+1);
        I base[]={m-T,m-T-delta[i]};
        Z R[1025]={};
        I S[1025]={};
        for(int j=0;j<=i;++j){
            I d=m-T-s[j];
            assert(-T<=d && d+T<(1L<<32));
            assert(std::abs(s[j])<=A[0] && std::abs(s[j]-delta[i])<=A[1]);
            R[j+1]=R[j]+Z(d)*d;
            S[j+1]=S[j]+d;
        }
        for(int b=2;b<=10;++b){
            int B=1<<b, blocks=(i+1)/B;
            I used[3]={};
            for(int j=0;j<blocks;j++){
                Z r=R[(j+1)*B]-R[j*B]; I a=S[(j+1)*B]-S[j*B];
                for(int z=0;z<3;z++){
                    I c=z==2?(a+1)/(B-1):base[z];
                    Z val=r-(2*Z(c)+1)*a+Z(B)*c*(c+1);
                    assert(val>=0 && val%2==0);
                    bool ok=(a>=0 && c>=0 && val/2<H(-1-c));
                    bool valid=(z==2 || (c<(1L<<30) && B*H(-A[z])+(Z(1)<<60)-1<p));
                    pass[b][j][z]=ok && valid;
                    auto v=out[z][b][0];
                    ++v[0];v[1]+=ok;
                    if(pass[b][j][z]){
                        assert(z==2 || H(-1-c)-1-val/2<(Z(1)<<60));
                        for(int t=j*B;t<(j+1)*B;t++)assert(m-s[t]>=T);
                        v[2]++;v[4]+=B;used[z]++;
                    }
                }
            }
            for(int z=0;z<3;z++){
                out[z][b][0][3]+=used[z]>0;
                int count=0, cap=std::max(0,blocks-1), small=0;
                while(count<cap && pass[b][count+1][z])++count;
                for(int r=1;r<=3;r++)if(cap*r/3<=count)small=cap*r/3;
                for(int j=1;j<=2;j++){
                    int c=j==1?count:small;
                    auto v=out[z][b][j];
                    v[0]+=cap;v[1]+=count;v[2]+=c;v[3]+=c>0;v[4]+=B*c;
                }
            }
        }
        for(int z=0;z<3;z++){
            auto v=out[z][11][0];
            int num=0;
            for(int j=0;j+4<=i+1;){
                int b=10;
                for(;b>=2;b--){
                    int B=1<<b;
                    if(j%B==0 && j+B<=i+1 && pass[b][j/B][z])break;
                }
                if(b<2){j+=4;continue;}
                num++;v[4]+=1<<b;j+=1<<b;
            }
            v[2]+=num;v[3]+=num>0;
        }
    }
}
