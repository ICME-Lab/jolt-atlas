// I0513. Integer multipliers for six alternatives to the hidden normalizer.
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdlib>
using i=int64_t;
using u=unsigned __int128;
constexpr i B=65536,K=i(1)<<28,W=1024;
static i root(i d){
    i h=i(std::sqrt(double(d)));
    while((h+1)*(h+1)<=d)++h;
    while(h*h>d)--h;
    return h;
}
static i nearest(u n,u d){
    i a=i(std::sqrt(double(n)/double(d))+.5);
    while(u(2*a+1)*(2*a+1)*d<=4*n)++a;
    while(a && u(2*a-1)*(2*a-1)*d>4*n)--a;
    return a;
}
static i need(i s,i a,i c){
    const u num=u(s)*a*a,den=u(48*c)*(48*c);
    return std::max(B,1+root(i((num?num-1:0)/den)));
}
static i scale(i x,i q){
    return x>=0?(x+q/2)/q:-((-x+(q-1)/2)/q);
}
extern "C" void forward(int mode,int shift,int n,const int32_t* gain,const int32_t* in,
            int32_t* out,int32_t* prev,i* st){
    auto high=[&](int k,i v){st[k]=std::max(st[k],v);};
    int digit[W][5]={},size[W]={};
    i G=0;
    for(int j=0;j<W;++j){
        int g=gain[j];
        G=std::max(G,std::abs(i(g)));
        for(int b=0;g;++b){
            int z=(g&1)?2-(g&3):0;
            if(z){
                assert(b<19 && size[j]<5);
                digit[j][size[j]++]=(b+1)*z;
            }
            g=(g-z)/2;
        }
    }
    assert(G<=196608 && shift==16);
    for(int pos=0;pos<n;++pos,in+=W,out+=W,prev+=W){
        i s=0;
        for(int j=0;j<W;++j){i x=in[j];assert(std::abs(x)<(1<<25));s+=x*x;}
        assert(s<=(i(1)<<56));
        i d=4*s+4295,q=0,a=0,lut[19]={},h=root(d);
        int kind=mode;
        i qs=need(s,5,2),qd=need(s,20495,40960);
        if(mode==5)kind=qs==B?4:3;
        if(mode==6)kind=qs==B?4:1;
        if(kind==0){
            q=1024<<shift;
            a=((B<<shift)+h/2)/h;
        }else if(kind==1 || kind==2){
            i p=64*B;
            a=root(p*p/d);
            q=nearest(u(a)*a*d,4096);
            if(kind==1 || !a || 32*G>96*q){
                a=1+root((p*p-1)/d);
                q=nearest(u(a)*a*d,4096);
                assert(q>=B);
            }else assert(q>=B/2 && q<=B);
            ++st[12];
        }else if(kind==3){
            q=qd;
            u p=u(64)*q*K;
            a=nearest(p*p,d);
            assert(u(a)*G+K/2< (u(1)<<63));
            ++st[13];
        }else{
            q=qs;
            for(int b=0;b<19;++b){u p=u(64)*q*(i(1)<<b);lut[b]=nearest(p*p,d);}
            ++st[14];
        }
        high(0,s);high(7,q);
        if(mode){
            assert(B/2<=q && q<=1<<24);
            st[10]+=q>B;
            st[11]+=q<B;
            for(i v=(q-1)/B;v;v>>=1)st[15]+=W;
        }
        const double t=64./std::sqrt(double(d));
        double ss=0,rr=0;
        for(int j=0;j<W;++j){
            i g=gain[j],x=in[j],v=0;
            if(kind==0 || kind==1 || kind==2)v=(x*a)*g;
            else if(kind==3)v=x*((a*g+K/2)>>28);
            else{
                i c=0;
                for(int b=0;b<size[j];++b){
                    int e=digit[j][b];
                    c+=(e>0?lut[e-1]:-lut[-e-1]);
                }
                v=x*c;
            }
            i y=scale(v,q),hx=(x+B/2)>>16,hy=(y+B/2)>>16;
            i delta=std::abs(hx-i(prev[j]));
            assert(y>=INT32_MIN && y<=INT32_MAX);
            out[j]=int32_t(y);
            prev[j]=int32_t(hx);
            high(1,std::abs(x));high(2,std::abs(y));high(3,std::abs(hx));high(4,std::abs(hy));
            high(5,delta);high(6,std::abs(v));
            if(mode){
                assert(std::abs(v)<=q*6291504);
                i r=v+q/2-y*q,off=(r/B)*B,w=std::min(q,B);
                i key=r-std::min(off,q-w);
                assert(0<=r && r<q && 0<=key && key<B && 0<=w-1-key && w-1-key<B);
                st[16]+=r>=B;
            }
            st[17]+=hx!=0;st[18]+=hy!=0;st[19]+=std::abs(hx)>127;
            st[20]+=std::abs(hy)>127;st[21]+=delta>127;
            double before=double(v)/q-t*x*g,err=double(y)-t*x*g;
            ss+=before*before;
            rr+=err*err;
        }
        high(8,i(std::ceil(std::sqrt(ss)*1e6)));
        high(9,i(std::ceil(std::sqrt(rr)*1e6)));
        if(mode)assert(ss<=48*48+.0001 && rr<=64*64+.0001);
    }
}
