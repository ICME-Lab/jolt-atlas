// I0295. Exact operation counts. No timings.
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <iostream>
#include <random>
#include <string>
#include <vector>
using namespace std;
using U = uint64_t;
using W = __uint128_t;
constexpr U P = U(-59);
struct Count { U add=0, mul=0, inv=0; } ops;
ostream& operator<<(ostream& o, Count r) {return o<<r.add<<','<<r.mul<<','<<r.inv;}
struct F {
    U x;
    F(U a=0):x(a<P?a:a-P) {}
    bool operator==(const F&) const = default;
};
F operator+(F a,F b){++ops.add;U c=a.x+b.x;return F(c+(c<a.x?59:0));}
F operator-(F a,F b){++ops.add;return F(a.x-b.x-(a.x<b.x?59:0));}
F operator*(F a,F b){++ops.mul;return F(W(a.x)*b.x%P);}
struct E {
    F a,b;
    E(F x=0,F y=0):a(x),b(y) {}
    bool operator==(const E&) const = default;
};
E operator+(E x,E y){return {x.a+y.a,x.b+y.b};}
E operator-(E x,E y){return {x.a-y.a,x.b-y.b};}
E operator*(E x,F y){return {x.a*y,x.b*y};}
E operator*(F x,E y){return y*x;}
E operator*(E x,E y){
    F u=x.a*y.a,v=x.b*y.b;
    return {u+v+v,(x.a+x.b)*(y.a+y.b)-u-v};
}
F inv(F a) {
    if(a==F()) throw 0;
    Count before=ops;
    F y=1,original=a;
    for(U t=P-2;t;t>>=1,a=a*a) if(t&1)y=y*a;
    assert(y*original==F(1));
    ops=before;++ops.inv;
    return y;
}
F square(F x){return x*x;}
E conjg(E x){return {x.a,F()-x.b};}
F norm2(E x){F y=square(x.b);return square(x.a)-y-y;}
using VF=vector<F>;
using VE=vector<E>;
void batch(VF& v) {
    int n=v.size();
    if(!n)return;
    VF p(n);
    p[0]=v[0];
    for(int i=1;i<n;++i)p[i]=p[i-1]*v[i];
    F z=inv(p.back());
    for(int i=n-1;i>0;--i){F t=z*p[i-1];z=z*v[i];v[i]=t;}
    v[0]=z;
}
int cutoff;
template<class A,class B> auto mid(const A* a,const B* b,int n)->vector<decltype(A()*B())>{
    vector<decltype(A()*B())> q(n);
    if(n<=cutoff) {
        for(int i=0;i<n;++i) {
            q[i]=a[0]*b[i];
            for(int j=1;j<n;++j)q[i]=q[i]+a[j]*b[i+j];
        }
    } else {
        int h=n/2;
        vector<A> d(h);
        vector<B> u(n-1),v(n-1);
        for(int i=0;i<h;++i)d[i]=a[i+h]-a[i];
        for(int i=0;i<n-1;++i){u[i]=b[i]+b[i+h];v[i]=b[i+h]+b[i+n];}
        auto c=mid(d.data(),b+h,h),x=mid(a,u.data(),h),y=mid(a+h,v.data(),h);
        for(int i=0;i<h;++i){q[i]=x[i]+c[i];q[i+h]=y[i]-c[i];}
    }
    return q;
}
template<class A,class B> auto conv(const A* a,const B* b,int n)->vector<decltype(A()*B())>{
    vector<decltype(A()*B())> q(2*n);
    if(n<=cutoff) {
        for(int i=0;i<n;++i)for(int j=0;j<n;++j)
            q[i+j]=q[i+j]+a[i]*b[j];
    } else {
        int h=n/2;
        vector<A> u(h);
        vector<B> v(h);
        for(int i=0;i<h;++i){u[i]=a[i]+a[h+i];v[i]=b[i]+b[h+i];}
        auto lo=conv(a,b,h),hi=conv(a+h,b+h,h),cross=conv(u.data(),v.data(),h);
        for(int i=0;i<n;++i){q[i]=lo[i];q[n+i]=hi[i];}
        for(int i=0;i<n;++i)q[h+i]=q[h+i]+cross[i]-lo[i]-hi[i];
    }
    return q;
}
VF monic(const VF& a,const VF& b){
    int n=a.size();
    VF c=conv(a.data(),b.data(),n);
    for(int i=0;i<n;++i)c[n+i]=c[n+i]+a[i]+b[i];
    return c;
}
VF sequence(VF p) {
    int n=p.size();
    VF g{1};
    reverse(p.begin(),p.end());
    for(int k=1;k<n;k*=2){
        VF a(g.rbegin(),g.rend()),u=mid(a.data(),p.data(),k);
        VF v=conv(g.data(),u.data(),k);
        for(int j=0;j<k;++j)g.push_back(F()-v[j]);
    }
    VF l(n-1);
    l.insert(l.end(),g.begin(),g.end());
    F last;
    for(int i=0;i<n;++i)last=last-p[i]*g[n-i-1];
    l.push_back(last);
    return l;
}
struct Grid {
    int n,m,tail,group;
    U within,stride;
    VF a,b;
    Grid(int n,int m,int tail,int group,U within,U stride):
        n(n),m(m),tail(tail),group(group),within(within),stride(stride),a(n),b(n) {
        assert(m%group==0 && m<=n && (!tail || m<n));
        for(int i=0;i<m+(tail!=0);++i)a[i]=U(i/group)*stride+U(i%group)*within;
        for(int j=0;j<n;++j)b[j]=j;
    }
};
struct Tree {
    int n;
    VF l,fac,rec;
    vector<VF> hi,lo,other;
    template<class A,class B> auto shift(const vector<A>& f,B x,bool top)const{
        int s=f.size();
        vector<B> p(s);
        vector<A> a(2*s);
        B t{F(1)};
        for(int j=0;j<s;++j){p[j]=t*rec[j];t=t*x;a[j]=f[j]*fac[j];}
        if(top)a[s]=A{fac[s]};
        auto out=mid(p.data(),a.data(),s);
        for(int j=0;j<s;++j)out[j]=out[j]*rec[j];
        if(top)out[0]=out[0]+decltype(A()*B()){F(1)}*t;
        return out;
    }
    Tree(const Grid& g):n(g.n),fac(n+1),rec(n+1),hi(2*n) {
        fac[0]=1;
        for(int i=1;i<=n;++i)fac[i]=fac[i-1]*F(i);
        rec[n]=inv(fac[n]);
        for(int i=n;i>0;--i)rec[i-1]=rec[i]*F(i);
        for(int i=0;i<n;++i)hi[i+n]={g.a[i]};
        for(int i=n-1;i>0;--i)hi[i]=monic(hi[2*i],hi[2*i+1]);
        l=sequence(hi[1]);
        VF d{0};
        for(int h=1;h<n;h*=2){
            lo.push_back(d);
            other.push_back(shift(d,F()-g.b[h],true));
            d=monic(d,other.back());
        }
        lo.push_back(d);
    }
    VE numerator(const VE& x,const VF& b)const{
        VE f{{1,0}};
        for(int h=1,k=0;h<n;h*=2,++k){
            auto g=shift(f,F()-b[h],false);
            auto r=conv(other[k].data(),f.data(),h);
            auto s=conv(lo[k].data(),g.data(),h);
            for(int i=0;i<h;++i){r[h+i]=r[h+i]+f[i];s[h+i]=s[h+i]+g[i];}
            for(int i=0;i<2*h;++i)r[i]=r[i]+x[k]*(s[i]-r[i]);
            f.swap(r);
        }
        return f;
    }
    void down(int v,int m,const E* src,E* dst)const{
        if(m==1){*dst=*src;return;}
        int h=m/2;
        for(int j=0;j<2;++j){
            int child=2*v+j;
            auto q=mid(hi[child^1].data(),src,h);
            for(int i=0;i<h;++i)q[i]=q[i]+src[h+i];
            down(child,h,q.data(),dst+j*h);
        }
    }
    VE evaluate(const VE& f,bool top)const{
        auto root=mid(f.data(),l.data(),n);
        if(top)for(int i=0;i<n;++i)root[i].a=root[i].a+l[n+i];
        VE dst(n);
        down(1,n,root.data(),dst.data());
        return dst;
    }
    U stored()const{
        U s=l.size()+fac.size()+rec.size();
        for(auto* t:{&hi,&lo,&other})for(auto& a:*t)s+=a.size();
        return s;
    }
};
VE weights(const VE& x){
    VE r{{1,0}};
    for(auto a:x){
        int n=r.size();
        r.resize(2*n);
        for(int i=0;i<n;++i){r[i+n]=a*r[i];r[i]=r[i]-r[i+n];}
    }
    return r;
}
E tail(const Grid& g,const VE& u,const VE& v,E z){
    if(!g.tail)return {};
    E t=z-E{g.a[g.m],0};
    VF q(g.tail);
    for(int j=0;j<g.tail;++j)q[j]=norm2(t-E{g.b[j],0});
    batch(q);
    E s;
    for(int j=0;j<g.tail;++j)s=s+v[j]*conjg(t-E{g.b[j],0})*q[j];
    return s*u[g.m];
}
E dual(const Grid& g,const Tree& tr,const VE& u,const VE& v,const VE& f,E z){
    auto b=tr.evaluate(tr.shift(tr.lo.back(),z,true),true);
    auto a=tr.evaluate(tr.shift(f,z,false),false);
    VF d(g.m);
    for(int i=0;i<g.m;++i)d[i]=norm2(b[i]);
    batch(d);
    E s=tail(g,u,v,z);
    for(int i=0;i<g.m;++i)s=s+u[i]*a[i]*conjg(b[i])*d[i];
    return s;
}
E scan(const Grid& g,const VE& u,const VE& v,E z){
    VF d(g.m*g.n);
    F h=F()-F(g.within),dd=square(h),yy=square(z.b);
    dd=dd+dd;yy=yy+yy;
    for(int j=0;j<g.n;++j)for(int i=0;i<g.m;i+=g.group){
        F x=z.a-g.b[j]-g.a[i],r=square(x)-yy,dx=h*(x+x+h);
        for(int k=0;k<g.group;++k){d[j*g.m+i+k]=r;r=r+dx;dx=dx+dd;}
    }
    batch(d);
    VE q(g.m);
    for(int j=0;j<g.n;++j){
        E step=v[j]*h;
        for(int i=0;i<g.m;i+=g.group){
            E b=v[j]*conjg(z-E{g.b[j]+g.a[i],0});
            for(int k=0;k<g.group;++k){q[i+k]=q[i+k]+b*d[j*g.m+i+k];b=b+step;}
        }
    }
    E s=tail(g,u,v,z);
    for(int i=0;i<g.m;++i)s=s+q[i]*u[i];
    return s;
}
E oracle(const Grid& g,const VE& u,const VE& v,E z){
    E s;
    for(int i=0;i<g.m+(g.tail!=0);++i)for(int j=0;j<(i==g.m?g.tail:g.n);++j){
        E d=z-E{g.a[i]+g.b[j],0};
        s=s+u[i]*v[j]*(conjg(d)*inv(norm2(d)));
    }
    return s;
}
void check(const char* name,Grid g){
    mt19937_64 rng(294);
    VE x,y;
    for(int i=1;i<g.n;i*=2){x.push_back({rng(),rng()});y.push_back({rng(),rng()});}
    VE z{{rng(),rng()},{rng(),rng()}};
    ops={};auto u=weights(y),v=weights(x);
    Count shared=ops;
    ops={};
    VE ref;
    for(E r:z)ref.push_back(scan(g,u,v,r));
    Count direct=ops;
    if(g.n<=128)for(int i:{0,1})assert(oracle(g,u,v,z[i])==ref[i]);
    for(int cut:{1,2,4,8,16,32}){
        if(cut>g.n)break;
        cutoff=cut;
        ops={};Tree t(g);
        Count setup=ops;
        ops={};VE f=t.numerator(x,g.b);
        for(int i:{0,1})assert(dual(g,t,u,v,f,z[i])==ref[i]);
        Count online=ops;
        if(cut==8){
            VE zero(x.size()),w=weights(zero),j=t.numerator(zero,g.b);
            E bad{g.a[g.m-1]+g.b.back(),0};
            bool hit=false;
            try{dual(g,t,w,w,j,bad);}catch(int){hit=true;}
            assert(hit);
            E good{g.a[0]-F(1),0};
            if(g.tail)good={g.a[g.m]+g.b[g.tail],0};
            assert(dual(g,t,w,w,j,good)==scan(g,w,w,good));
        }
        cout<<name<<','<<g.n<<','<<g.m<<','<<g.tail<<','<<cut<<','<<t.stored()<<','
            <<shared<<','<<direct<<','<<setup<<','<<online<<','<<ref[0].a.x<<','<<ref[0].b.x
            <<','<<ref[1].a.x<<','<<ref[1].b.x<<endl;
    }
}
int main(){
    cout<<"case,n,m,tail,cut,setup_words,mask_add,mask_mul,mask_inv,scan_add,scan_mul,scan_inv,"
          "setup_add,setup_mul,setup_inv,dual_add,dual_mul,dual_inv,r0,i0,r1,i1"<<endl;
    for(int n:{8,16,32,64,128,256,512,1024,2048})check("grid",Grid(n,n,0,n,n,n*n));
    check("q10_w8",Grid(2048,2048,0,512,2048,192ull<<20));
    check("q10_w9",Grid(2048,1024,0,512,2048,448ull<<20));
    for(int w=12;w<=16;++w){
        int s=(1<<w)-1-2307,k=1+(1072693504/128-2307)/s,n=128;
        while(n*n<k*128)n*=2;
        int m=k*128/n;
        Grid g(n,m,k*128%n,m,U(n)*s,U(m)*n*s);
        for(int j=0;j<n;++j)g.b[j]=(j/128)*s*128+j%128;
        check(("clip_w"+to_string(w)).c_str(),g);
    }
}
