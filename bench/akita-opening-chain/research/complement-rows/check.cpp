// I0582. Fixed challenges exercise a conditional reduction, without a PCS.
#include "fp64.cuh"
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <random>
#include <vector>
using namespace akita_cuda;
using namespace std;
using E=Ext;
using Vec=vector<E>;
bool operator==(E x,E y){return x.c0==y.c0 && x.c1==y.c1;}
E& operator+=(E& x,E y){return x=x+y;}
const E O{},I{1,0};
constexpr int K=1024,M=625,B=256,N=149;
mt19937_64 rng(3892);
E rnd(){return {rng()%akita_cuda::modulus,rng()%akita_cuda::modulus};}
Vec sample(int n){Vec w(n); for(auto &a:w)a=rnd();return w;}
Vec eq(const Vec& x){
    Vec a{I};for(auto t:x){int m=a.size();a.resize(2*m);
        for(int i=0;i<m;i++){a[m+i]=a[i]*t;a[i]=a[i]-a[m+i];}}
    return a;
}
E dot(const Vec& x,const Vec& y){
    E s{};assert(x.size()==y.size());for(size_t i=0;i<x.size();i++)s+=x[i]*y[i];return s;
}
struct L{E a,b;};
struct P{E a,b,c,d;};
P operator+(P x,P y){return {x.a+y.a,x.b+y.b,x.c+y.c,x.d+y.d};}
P operator*(L x,L y){return {x.a*y.a,x.a*y.b+x.b*y.a,x.b*y.b,{}};}
P operator*(P x,L y){assert(x.d==O);return {x.a*y.a,x.a*y.b+x.b*y.a,x.b*y.b+x.c*y.a,x.c*y.b};}
P operator*(E z,P x){return {z*x.a,z*x.b,z*x.c,z*x.d};}
struct Cell{E p{},q{},v{},b{},h{};};
using Grid=vector<Cell>;
enum Kind{TILE,PAIR,MOMENT};
L line(E x,E y){return {x,y-x};}
P curve(Cell x,Cell y,Kind k){
    L p=line(x.p,y.p),b=line(x.b,y.b);
    if(k==PAIR)return p*b;
    L q=line(x.q,y.q);
    if(k==MOMENT)return (p*b)*b+q*b;
    L v=line(x.v,y.v),h=line(x.h,y.h);
    return p*h+v*b+(q*h)*b;
}
P reduce1(Grid& a,E z,Kind k,const Vec& w={},int mask=0){
    assert(a.size()%2==0); P s{};
    for(size_t i=0;i<a.size()/2;i++){
        Cell x=a[2*i],y=a[2*i+1];P p=curve(x,y,k);
        s=s+(w.empty()?p:w[i&mask]*p);
        a[i]={fold(x.p,y.p,z),fold(x.q,y.q,z),fold(x.v,y.v,z),fold(x.b,y.b,z),fold(x.h,y.h,z)};
    }
    a.resize(a.size()/2);return s;
}
E total(const Grid& a,Kind k){
    E s{};for(auto x:a)s+=curve(x,x,k).a;return s;
}
struct Check{
    E s{},digest{};
    int sent=0;
    // Each test changes one transmitted value by +1. Later updates are
    // affine in the incoming total with nonzero coefficient (one or z).
    void wire(E x,E diff){assert(!(diff==O));sent++;digest=E{257,0}*digest+x;}
    void step(P p,E z,bool cubic=false,bool weighted=false,E x=O){
        E m=p.b+p.c+p.d;
        assert((cubic || p.d==O) && !(z==O));
        E next;
        if(weighted){
            assert(s==p.a+x*m);wire(m,z-x);next=s+(z-x)*m;
        }else{
            assert(s==p.a+p.a+m);wire(p.a,I-z-z);next=p.a+z*(s-p.a-p.a);
        }
        wire(p.c,z*(z-I));if(cubic)wire(p.d,z*(z*z-I));
        s=next+z*((z-I)*p.c+(z*z-I)*p.d);
        assert(s==p.a+z*(p.b+z*(p.c+z*p.d)));
    }
};
int gate(int b){return 373+9*(b/3)+b%3;}
int right(int b){return b<84?N+8*(b/3)+2+b%3:N+8*((b-84)/2)+b%2;}
Vec row=sample(10),r=eq(row),chan=sample(10),q=eq(chan),c=eq(sample(10));
Vec col[M],dir[M],raw[M],openings(M),values[56],heads[4];
E zeta=rnd();
void models(char** args){
    for(int b=0;b<N;b++)dir[b]=b?dir[0]:sample(K);
    for(int b=0;b<140;b++){
        int j=right(b);dir[j]=c;
        if(b<84){
            int g=gate(b);dir[g]=sample(K);dir[g+3]=dir[g+6]=sample(K);dir[j+3]=c;
        }else values[b-84]=sample(K);
    }
    vector<int16_t> small(K);vector<int32_t> v(K);
    for(int k=1,b=0;k<=3;k++){
        ifstream in(args[k],ios::binary);
        for(int end=k==1?N:k==2?373:M;b<end;b++){
            assert(dir[b].size()==K);col[b].resize(K);raw[b].resize(K);
            if(b<4)heads[b].resize(K*K);
            for(int i=0;i<K;i++){
                if(b>=M-9)assert(in.read((char*)v.data(),K*4));
                else if(b*K+i<151936||b>=N){assert(in.read((char*)small.data(),K*2));copy(small.begin(),small.end(),v.begin());}
                else fill(v.begin(),v.end(),0);
                E y{};
                for(int j=0;j<K;j++){
                    E e=signed_digit(v[j]);y+=e*dir[b][j];col[b][j]+=r[i]*e;
                    if(b<4)heads[b][i*K+j]=e;
                }
                raw[b][i]=y;
            }
            assert(dot(raw[b],r)==dot(dir[b],col[b]));
            openings[b]=dot(q,col[b]);
        }
        assert(in.good()&&in.peek()==EOF);
    }
}
int id(int j){return 200+7*j;}
void run(bool group,int a,int n,int t,int bad,bool late){
    E tag=rnd(),lambda=rnd(),omega=I;
    Vec x=sample(10),g,u,d;
    for(int j=0;j<10;j++){
        if(j<bad)x[j]=j%2?I:O;
        if(j>=bad)omega=omega*x[j]*(I-x[j]);
    }
    Vec h=eq(x);g=u=d=Vec(K,I);
    for(int i=0;i<K;i++){
        for(int j=0;j<10;j++){
            E w=(i>>j&1)?x[j]:I-x[j];
            if(j<bad)d[i]=d[i]*w;
            else {g[i]=g[i]*w;u[i]=u[i]*(I-w);}
        }
        assert(g[i]*d[i]==h[i]&&g[i]*u[i]==omega);
    }
    assert(!(omega==O));
    int slots=1<<a,panels=late?B:(a==7?2:1),tb=late?0:min(8,a);
    Vec starpt=sample(a),owner=eq(starpt),tilept=late?sample(8):Vec(starpt.end()-tb,starpt.end());
    Vec s=eq(tilept),timept=sample(t),time=eq(timept),ta=sample(1<<t),ty=sample(1<<t),tbias=sample(1<<t);
    Grid stars(slots*K),all(B*K),sparse(4*K),dense(N*K);
    Vec y(K),sel(4*K),mix(M);
    for(int i=0;i<n;i++)for(int j=0;j<K;j++){
        E v=rnd();y[j]+=owner[i]*v;
        stars[j*slots+i]={heads[id(i)/K][id(i)%K*K+j],{},{},v};
    }
    for(int i=0;i<n;i++)sel[id(i)]=owner[i];
    for(int i=0;i<K;i++)for(int b=0;b<B;b++){
        Cell &f=all[i*B+b];f.h=h[i];
        if(b>=140)continue;
        int j=right(b);f.b=raw[j][i];
        if(b<84){
            int l=gate(b);f.p=raw[l][i];f.q=raw[l+3][i]+zeta*raw[l+6][i];f.b+=zeta*raw[j+3][i];
        }else f.v=values[b-84][i];
    }
    Check ck;
    ck.s=total(stars,PAIR)+total(all,TILE);E delay=I;
    E pending=total(all,TILE);
    for(int j=0;j<a;j++){
        E z=starpt[j];P p=reduce1(stars,z,PAIR);
        if(j<a-tb){p.b+=delay*pending;delay=delay*z;}
        else p=p+delay*reduce1(all,z,TILE);
        ck.step(p,z);
    }
    assert(total(stars,PAIR)+delay*total(all,TILE)==ck.s);
    for(int i=0;i<4*K;i++){
        E v{};for(int j=0;j<K;j++)v+=y[j]*heads[i/K][i%K*K+j];
        sparse[i]={sel[i]*u[i%K],{},{},v};
    }
    E scatter{};
    for(int i=0;i<4*K;i++)scatter+=sel[i]*sparse[i].b;
    assert(scatter==total(stars,PAIR));
    Grid ff(panels*K);
    for(int b=0;b<panels;b++)for(int i=0;i<K;i++){
        Cell v=all[i*panels+b];
        ff[b*K+i]={delay*omega*v.p,delay*omega*v.q,delay*u[i]*v.v,v.b,d[i]};
    }
    E ma{},mb{};
    for(int i=0;i<(1<<t);i++){ma+=ta[i]*ty[i]*ty[i];mb+=tbias[i]*ty[i];}
    if(!group){ma=O;mb=I;}
    E basic{},prev{};int stride=group?4:1;
    for(int b=0;b<N;b++)for(int i=0;i<K;i++){
        if(i%stride==0)prev=group?rnd():O;
        E w=rnd(),v=raw[b][i];basic+=(ma*prev*v+mb*w)*v;
        dense[b*K+i]={u[i]*prev,u[i]*w,{},v};
    }
    ck.s=omega*(ck.s+tag*basic);
    auto moment=[&](Grid& a,E z,const Vec& w,int mask){
        Grid v=a;for(auto &p:v){p.p=ma*p.p;p.q=mb*p.q;}
        P res=reduce1(v,z,MOMENT,w,mask);reduce1(a,z,MOMENT);return res;
    };
    for(int j=0;j<10;j++){
        int mask=(K>>(j+1))-1;Vec w(mask+1,I);
        // Remaining coordinates are weighted independently of the prefix.
        for(int i=0;i<=mask;i++)for(int k=max(j+1,bad);k<10;k++)
            w[i]=w[i]*((i>>(k-j-1)&1)?x[k]:I-x[k]);
        E z=row[j];
        P p=reduce1(sparse,z,PAIR,w,mask)+reduce1(ff,z,TILE,w,mask)+tag*moment(dense,z,w,mask);
        ck.step(p,z,group||j<bad,j>=bad,x[j]);
    }
    E starDelay=I,tileDelay=I;
    if(group){
        Grid m((1<<t)*B);
        for(int k=0;k<(1<<t);k++)for(int b=0;b<N;b++){
            Cell v=dense[b];m[k*B+b]={v.p*ta[k],v.q*tbias[k],{},v.b*ty[k]};
        }
        dense.swap(m);
    }
    if(late){
        for(E z:tilept){
            P p=reduce1(ff,z,TILE);
            p.b+=starDelay*(total(sparse,PAIR)+(group?O:tag*total(dense,MOMENT)));
            starDelay=starDelay*z;
            if(group)p=p+tag*reduce1(dense,z,MOMENT);
            ck.step(p,z,group);
        }
    }
    if(group){
        assert(late);
        for(E z:timept){
            P p=tag*reduce1(dense,z,MOMENT);
            p.b+=starDelay*total(sparse,PAIR)+tileDelay*total(ff,TILE);
            starDelay=starDelay*z;tileDelay=tileDelay*z;ck.step(p,z,true);
        }
        Cell f=dense[0];E inc=(f.p*(f.b+f.b+I)+f.q);
        ck.wire(f.b,lambda-tag*inc);
        ck.s+=lambda*f.b-tag*total(dense,MOMENT);
        for(int b=0;b<N;b++)mix[b]=lambda*dot(time,ty)*s[b];
    }else for(int b=0;b<N;b++)mix[b]=tag*starDelay*dense[b].q;
    for(size_t i=0;i<ff.size();i++){
        Cell f=ff[i];E test=rnd();
        ck.wire(f.b,test-tileDelay*(f.v+f.h*f.q));
        ck.s+=test*f.b-tileDelay*f.b*f.v;
        for(int b=0;b<140;b++)if((b>>tilept.size())==int(i)){
            int j=right(b);E wt=s[b%s.size()];mix[j]=test*wt;
            if(b<84){
                int l=gate(b);
                mix[l]=tileDelay*delay*omega*dot(r,d)*wt;
                mix[l+3]=mix[l]*f.b;mix[l+6]=mix[l+3]*zeta;
                mix[j+3]=zeta*mix[j];
            }
        }
    }
    Grid proof(M*K);E expect{};
    for(int b=0;b<M;b++){
        Vec v(K);
        for(int j=0;j<K;j++){
            v[j]=mix[b]*dir[b][j];
            if(b<4)v[j]+=starDelay*sparse[b].p*y[j];
            proof[b*K+j]={v[j],{},{},col[b][j]};
        }
        expect+=dot(q,v)*openings[b];
    }
    assert(ck.s==total(proof,PAIR));
    for(E z:chan)ck.step(reduce1(proof,z,PAIR),z);
    assert(ck.s==expect&&ck.s==total(proof,PAIR));
    cout<<group<<','<<a<<','<<n<<','<<t<<','<<bad<<','<<late<<','<<ck.sent<<','<<ck.sent<<','
        <<ck.digest.c0<<','<<ck.digest.c1<<','<<expect.c0<<','<<expect.c1<<endl;
}
int main(int argc,char** argv){
    assert(argc==4);models(argv);
    cout<<"g,a,n,t,bad,late,sent,mutated,digest0,digest1,result0,result1\n";
    int g,a,n,t;
    while(cin>>g>>a>>n>>t)for(int bad:{0,3,10})for(int late=g;late<=1;late++)run(g,a,n,t,bad,late);
}
