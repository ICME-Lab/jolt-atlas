// I0452. Find the exact row and codes by three independent schedules.
#include <algorithm>
#include <array>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <string>
#include <vector>
using U=uint64_t;
using Z=int64_t;
using W=__uint128_t;
constexpr U B=65536,q=B-1,first=B*B*B,last=B*B+B,budget=128*2048*2048;
constexpr U unit=U(1)<<40;
constexpr int n=129;
using Row=std::array<Z,n>;
struct Out { U t; Row z; bool operator==(const Out&) const=default; };
struct Jump { U time,amount; bool operator<(const Jump& y)const{return time<y.time;} };
static U mag(Z x){return x<0 ? U(-x):U(x);}
static U code(Z x,U d){return (mag(x)+d/2-U(x<0 && d%2==0))/d;}
static Z value(Z x,U k){return x<0 ? -Z(k):Z(k);}
static U divs(U b){return first-b*q;}
static W norm(const Row& x){
    W sum=0;
    for(Z a:x)sum+=W(mag(a))*mag(a);
    return sum;
}
static std::pair<U,U> bracket(const Row& x){
    W e=norm(x);
    U m=U(std::sqrt(double(e)));
    m=U((m+e/m)/2);
    while(W(m)*m>e)--m;
    while(W(m+1)*(m+1)<=e)++m;
    U d0=1+q*((m-23164)/(q*23164)+1);
    U d1=1+q*((m-23177)/(q*23177));
    return {(first-d0)/q,(first-d1)/q};
}
static bool passes(const Row& x,U b){
    U d=divs(b),e=0;
    for(Z a:x){
        U k=code(a,d);
        if(k>23170)return false;
        e+=k*k;
        if(e>budget)return false;
    }
    return true;
}
static Out binary(const Row& x,bool local){
    auto [l,r]=local ? bracket(x):std::pair<U,U>(0,last);
    while(r-l>1){
        U mid=(r+l)/2;
        if(passes(x,mid)) l=mid; else r=mid;
    }
    Out a;
    U d=divs(l),e=0;
    for(int i=0;i<n;++i){
        U k=code(x[i],d);
        a.z[i]=value(x[i],k);
        e+=k*k;
    }
    for(int i=0;i<n;++i){
        U k=code(x[i],d-q);
        U prev=mag(a.z[i]);
        e+=k*k-prev*prev;
        if(e>budget){a.t=l*n+i;return a;}
        a.z[i]=value(x[i],k);
    }
    std::abort();
}
static U deadline(Z x,U k){return (2*mag(x)-U(x<0))/(2*k-1);}
static Out sorted(const Row& x,size_t* count=nullptr){
    auto [l,r]=bracket(x);
    const U d0=divs(l),d1=divs(r);
    std::array<Jump,299> ev;
    Out a;
    U e=0;
    size_t next=0;
    for(int i=0;i<n;++i){
        U h=code(x[i],d0),b=code(x[i],d1);
        a.z[i]=value(x[i],h);
        e+=h*h;
        for(U k=h+1;k<=b;++k){
            U d=deadline(x[i],k);
            U after=(first-d+q-1)/q;
            if(next>=ev.size())std::abort();
            ev[next++]={(after-1)*n+i,2*k-1};
        }
    }
    if(count)*count=next;
    std::sort(ev.begin(),ev.begin()+next);
    for(size_t j=0;j<next;++j){
        e+=ev[j].amount;
        if(e>budget){a.t=ev[j].time;return a;}
        size_t i=ev[j].time%n;
        a.z[i]+=x[i]<0 ? -1:1;
    }
    std::abort();
}
static void validate(const Row& x,const Out& a){
    assert(norm(x)<=W(5000000*unit)*(5000000*unit));
    assert(x[128]>=Z(536871*(U(1)<<26)));
    assert(a.t<n*last);
    auto [l,r]=bracket(x);
    assert(l*n<=a.t && a.t<r*n && passes(x,l) && !passes(x,r));
    U d=divs(a.t/n),p=a.t%n;
    assert(d>1540000000);
    W energy=norm(a.z);
    assert(energy<=budget && energy+46338>=budget);
    for(U i=0;i<n;++i){
        Z D=Z(d-(i<p?q:0));
        __int128 twice=2*(__int128(x[i])-__int128(a.z[i])*D);
        assert(-D<=twice && twice<D);
    }
    U k=mag(a.z[p]);
    assert(code(x[p],d-q)==k+1 && energy+2*k+1>budget);
    if(energy<budget){
        U delta=d/2-(d-q)/2, c=x[p]<0 ? delta:q-delta;
        U len=q*k+c;
        U y=U(__int128(x[p])+d/2-__int128(a.z[p])*d);
        U diff=y-(x[p]<0?0:d-len);
        assert(k>0 && diff<len);
        U h=k==1?0:std::min(q,diff/(k-1));
        U mid=diff-h*(k-1);
        U bit=mid>=B;
        assert(mid-bit*(c-1)<B);
    }
}
static U next64(U& s){
    s^=s<<13;
    s^=s>>7;
    s^=s<<17;
    return s;
}
static constexpr int cases=4096;
static std::vector<Row> panel(int family){
    std::vector<Row> rows(cases);
    U seed=3187+family;
    for(auto& x:rows){
        U g=512ULL<<(next64(seed)%12);
        U D=((1ULL<<17)+(next64(seed)%((1ULL<<17)+1)))<<22;
        Z eps=Z((D>>22)*g*536871);
        x[128]=eps;
        U amp=(1+next64(seed)%400000)*unit;
        auto pick=[&](U z){return Z(next64(seed)%(2*z+1))-Z(z);};
        switch(family){
        case 0: break;
        case 1:
            x[next64(seed)%128]=pick(4800000*unit);
            break;
        case 2:{
            Z tie=pick(amp);
            for(int i=0;i<128;++i)x[i]=(i%2 ? -tie:tie);
            break;
        }
        case 3:
            for(int i=0;i<128;++i)x[i]=pick(amp);
            break;
        case 4:
            for(int i=0;i<128;++i)x[i]=pick(amp/64);
            x[next64(seed)%128]=next64(seed)%2 ? Z(4799000*unit):-Z(4799000*unit);
            break;
        case 5:{
            U d=1+q*((U(eps)/16384+q/2-1)/q);
            x[1]=eps;
            x[0]=(next64(seed)%2 ? -1:1)*Z((d-1)/2);
            break;
        }
        }
    }
    return rows;
}
static void edge_checks(){
    int checks=0;
    for(U d:std::array<U,6>{1540000001,1540000002,B*B,B*B+q,first-q,first}){
        for(U k=1;k<=23171;++k)for(Z dx=-1;dx<=1;++dx)for(Z s:{-1,1}){
            Z v=s*(Z((d*(2*k-1))/2)+dx);
            assert((code(v,d)>=k)==(d<=deadline(v,k)));
            ++checks;
        }
    }
    std::fprintf(stderr,"%d edge checks\n",checks);
}
int main(int argc,char** argv){
    assert(argc==2);
    bool timed=std::string(argv[1])=="time";
    edge_checks();
    std::puts(timed?"family,rotation,method,rows,total_ns,digest":
                    "family,rows,min_jumps,mean_jumps,max_jumps,exact,pivot_zero,negative_pivot,eps_pivot");
    const char* names[]={"zero","one","tied","dense","outlier","plateau"};
    for(int family=0;family<6;++family){
        auto rows=panel(family);
        size_t mx=0,mn=300,total=0;
        int exact=0,zero=0,neg=0,stabilizer=0;
        for(auto& x:rows){
            size_t k=0;
            auto a=sorted(x,&k);
            validate(x,a);
            assert(binary(x,false)==a && binary(x,true)==a);
            mn=std::min(mn,k);
            mx=std::max(mx,k);
            total+=k;
            exact+=norm(a.z)==budget;
            zero+=a.z[a.t%n]==0;
            neg+=a.z[a.t%n]<0;
            stabilizer+=a.t%n==128;
        }
        if(family==5)assert(zero==cases);
        if(!timed){
            std::printf("%s,%d,%zu,%.10f,%zu,%d,%d,%d,%d\n",names[family],cases,mn,
                       double(total)/cases,mx,exact,zero,neg,stabilizer);
            continue;
        }
        for(int i=0;i<9;++i)for(int j=0;j<3;++j){
            int mode=(i+j)%3;
            U digest=0;
            auto t=std::chrono::steady_clock::now();
            for(const auto& x:rows){
                Out a=mode==2?sorted(x):binary(x,mode==1);
                digest=31*digest+a.t;
                for(Z v:a.z)digest=31*digest+U(v);
            }
            auto dt=std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now()-t);
            std::printf("%s,%d,%s,%d,%lld,%llu\n",names[family],i,
                        mode==2?"sorted":(mode?"bracket":"binary"),cases,(long long)dt.count(),
                        (unsigned long long)digest);
        }
    }
}
