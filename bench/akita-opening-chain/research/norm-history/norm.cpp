// I0501. Integer hidden and final normalization, 1024 channels per row.
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdlib>
using i=int64_t;
using u=unsigned __int128;
constexpr int w=1024;
constexpr i B=65536,Q=65437,J=4294639621,K=i(1)<<28;
static i root(i d) {
    i r=i(std::sqrt(double(d)));
    while((r+1)*(r+1)<=d)++r;
    while(r*r>d)--r;
    return r;
}
static i near(i p,i d) {
    assert(p!=INT64_MIN);
    u a=std::abs(p);
    assert(a<(u(1)<<63));
    u t=4*a*a;
    i x=i(double(a)/std::sqrt(double(d))+0.5);
    while(u(2*x+1)*(2*x+1)*d<=t)++x;
    while(x && u(2*x-1)*(2*x-1)*d>t)--x;
    return p<0?-x:x;
}
static i scale(i x,i q) {
    return x>=0?(x+q/2)/q:-((-x+(q-1)/2)/q);
}
extern "C" void forward(int mode,int shift,int n,const int32_t* gain,const int32_t* in,
           int32_t* out,int32_t* prev,i* stats) {
    auto high=[&](int k,i v){stats[k]=std::max(stats[k],v);};
    // 0 existing, 1 large, 2..4 dense, 5..7 nonadjacent. Correct, plain, switch.
    int depth[w]={},digit[w][8]={};
    bool naf=mode>=5;
    if(naf) for(int j=0;j<w;++j) {
        int g=gain[j];
        for(int b=0;g;++b) {
            int f=(g&1)?2-(g&3):0;
            if(f) {
                assert(b<19 && depth[j]<5);
                digit[j][depth[j]++]=(b+1)*f;
            }
            g=(g-f)/2;
        }
    }
    for(int k=0;k<n;++k,in+=w,out+=w,prev+=w) {
        i S=0,envelope=0,raw=0;
        for(int j=0;j<w;++j) {
            i x=in[j],h=(x+B/2)>>16;
            assert(std::abs(x)<(1<<25));
            S+=x*x;
            i hi=std::abs(h)*B+B/2;
            envelope+=hi*hi;
            raw+=(x-h*B)*(x-h*B);
        }
        assert(S<=envelope);
        high(0,S);high(1,envelope);high(2,raw);
        i d=4*S+4295,h=root(d),slopes[19]={};
        i m=mode==0?((i(65536)<<shift)+h/2)/h:mode==1?(64*J+h/2)/h:0;
        if(naf)for(int b=0;b<19;++b)slopes[b]=near(64*Q*(i(1)<<b),d);
        if(mode>=2 && !naf)m=near(64*Q*K,d);
        bool over=S>(naf?1578516837212LL:39405177363940LL);
        bool adjust=mode>=2 && ((mode-2)%3==0 || ((mode-2)%3==2 && over));
        stats[11]+=adjust;
        stats[12]+=over && mode>=2;
        if(!adjust)high(9,S);
        i q=mode==0?(i(1024)<<shift):mode==1?J:Q;
        double f=64./std::sqrt(double(d)),ss=0;
        for(int j=0;j<w;++j) {
            i g=gain[j],x=in[j],u0=(x+B/2)>>16,lo=x-u0*B;
            assert(std::abs(g)<=196608);
            i a=0,v=0;
            if(mode<2)v=(x*m)*g;
            else {
                if(naf) for(int p=0;p<depth[j];++p) {
                    int b=digit[j][p];
                    a+=b<0?-slopes[-b-1]:slopes[b-1];
                } else a=(m*g+K/2)>>28;
                if(adjust && u0) {
                    __int128 prod=__int128(64*Q*B)*u0*g;
                    assert(prod>=-INT64_MAX && prod<=INT64_MAX);
                    v=lo*a+near(i(prod),d);
                    ++stats[13];
                } else v=x*a;
            }
            i y=scale(v,q),h1=(y+B/2)>>16;
            assert(y>=INT32_MIN && y<=INT32_MAX);
            out[j]=int32_t(y);
            i delta=std::abs(u0-i(prev[j]));
            prev[j]=int32_t(u0);
            high(3,std::abs(x));high(4,std::abs(y));high(5,std::abs(u0));high(6,std::abs(h1));
            high(7,delta);high(8,std::abs(v));
            stats[14]+=u0!=0;stats[15]+=h1!=0;
            stats[16]+=std::abs(u0)>127;stats[17]+=std::abs(h1)>127;stats[18]+=delta>127;
            stats[19]+=std::abs(u0)>=112;stats[20]+=delta>=96;
            double err=double(y)-f*x*g;
            ss+=err*err;
        }
        high(10,i(std::ceil(std::sqrt(ss)*1000000.)));
        stats[21]+=ss>4096;
        if(mode>=2 && (adjust || !over))assert(ss<4096);
    }
}
