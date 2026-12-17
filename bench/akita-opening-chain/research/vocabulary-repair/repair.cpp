// I0564. A fixed row can serve several complete layouts.
#include <algorithm>
#include <cstdlib>
#include <cassert>
#include <cstdint>
#include <thread>
using Z=int64_t;
constexpr int V=151936,F=14;
Z twice(Z x){return x*(x-1);}
struct Cut {
    Z gain;
    int id,a,b;
    bool shortform;
    bool operator<(const Cut& y)const{
        return gain==y.gain?id>y.id:gain<y.gain;
    }
};

static void row(const int *dot,const int *radius,int e,int L,Z *out){
    thread_local int r[V];
    Z sum=0;
    for(int i=0;i<V;i++){
        r[i]=L-e*radius[i]-dot[i];
        sum+=r[i];
    }
    int mu=(sum+V/2)/V;
    assert(mu>=128 && mu<(1<<23));
    int c=std::min(mu,65535),b0=mu-c,h=(c+15)/16;
    Z limit=Z(c)*(c+3);
    for(int start=0;start<V;start+=128){
        Cut options[3][128];
        Z cost[129]={},original[129]={};
        int small[129]={},fast[129]={};
        for(int i=0;i<128;i++){
            int x=r[start+i],b=x-c;
            assert(-(1<<24)<=b && b<(1<<24));
            Z old=twice(x-mu);
            cost[i+1]=cost[i]+old;
            original[i+1]=original[i]+twice(x-c);
            small[i+1]=small[i]+int(x<0);
            fast[i+1]=fast[i]+int(twice(x-c)>limit);
            options[0][i]={old,i,1,b,false};
            int a=x>=c?1:x>0?(c+x-1)/x:17;
            int j=a<=16?(a*x-c+h/2)/h:32;
            Cut alt=options[0][i];
            if(j<32){
                int u=a*x-j*h;
                assert(0<=j && u>=0 && 2*std::abs(u-c)<=h);
                alt={std::max<Z>(0,old-twice(u-c)),i,a,j*h,true};
            }
            options[1][i]=a==1?alt:options[0][i];
            options[2][i]=alt;
        }
        for(int k=0;k<5;k++){
            int n=8<<k;
            for(int i=0;i<128;i+=n){
                Z energy=cost[i+n]-cost[i];
                bool fail=energy>limit,prior=original[i+n]-original[i]>limit;
                int neg=small[i+n]-small[i];
                for(int arm=0;arm<3;arm++){
                    Z *s=out+(3*k+arm)*F;
                    s[0]++;
                    s[1]+=fail;
                    s[12]+=int(!fail && prior);
                    s[13]+=int(fail && !prior);
                    s[2]+=neg;
                    s[3]+=fast[i+n]-fast[i];
                    s[4]+=int(b0!=0);
                    if(!fail){assert(!neg);continue;}
                    Cut heap[128];
                    std::copy_n(options[arm]+i,n,heap);
                    std::make_heap(heap,heap+n);
                    int used=0,below=0;
                    Z z=energy;
                    while(z>limit){
                        assert(used<n);
                        std::pop_heap(heap,heap+n-used);
                        Cut v=heap[n-++used];
                        int x=r[start+v.id];
                        assert(v.id>=i && v.id<i+n && v.gain>0);
                        assert(1<=v.a && v.a<=16);
                        Z y=Z(v.a)*x-v.b;
                        assert(twice(x-mu)-twice(y-c)==v.gain);
                        if(v.b<0)assert(v.a==1 && x==v.b+c && !v.shortform);
                        if(v.shortform)assert(v.b>=0 && v.b%h==0 && v.b/h<32);
                        below+=int(x<0);
                        s[5]+=int(v.b<0);
                        s[6]+=int(!v.shortform);
                        s[7]+=int(v.a>1);
                        s[8]+=int(v.b>=0 && !v.shortform);
                        z-=v.gain;
                    }
                    assert(below==neg && 0<=z && (limit-z)%2==0 && (limit-z)/2<(Z(1)<<32));
                    s[9]+=used;
                    s[10]=std::max<Z>(s[10],used);
                    s[11]+=int(used==1);
                }
            }
        }
    }
}
extern "C" void repair(int rows,const int *scores,const int *radii,const int *err,const int *bound,Z *out){
    auto task=[&](int lane){
        for(int i=lane;i<rows;i+=3)
            row(scores+i*V,radii,err[i],bound[i],out+i*15*F);
    };
    std::thread a(task,1),b(task,2);
    task(0);
    a.join();b.join();
}
