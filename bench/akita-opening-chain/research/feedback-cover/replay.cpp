// I0537. Dense and coordinate causal feedback, including expiration.
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
using I=int64_t;
constexpr int V=128,N=4096,W=9;
constexpr I B=65536;
template<class A> void add(A* bank,const A* k,const A* u,A a,int p){
    for(int i=0;i<V;++i)if(p<0||i==p){
        A w=k[i]*a;
        for(int j=0;j<V;++j)bank[i*V+j]+=w*u[j];
    }
}
template<class A> void advance(A* bank,const A* K,const A* U,const I* e,
        const I* axis,int t,int& left,bool coord){
    if(!t || e[t]==e[t-1])return;
    I gap=e[t]-e[t-1];
    assert(gap>0);
    if(gap>W){std::fill_n(bank,V*V,A(0));left=t;return;}
    for(;left<t && e[t]-e[left]>W;++left){
        auto f=W-e[t-1]+e[left];
        assert(0<=f && f<=W);
        add(bank,K+V*left,U+V*left,-A(1<<f),coord?int(axis[left]):-1);
    }
    const A d=1<<gap;
    for(int i=0;i<V*V;++i)bank[i]/=d;
}
template<class A> void read(const A* bank,const A* k,const A* q,A* x,A* y,int p) {
    std::fill_n(x,V,A(0));std::fill_n(y,V,A(0));
    for(int i=0;i<V;++i)if(p<0||p==i){
        for(int j=0;j<V;++j){
            x[j]+=bank[i*V+j]*k[i];
            y[j]+=bank[i*V+j]*q[i];
        }
    }
}
extern "C" void real(int coord,const I* e,const I* s,const I* gate,const I* axis,
        const I* val,const double* K,const double* Q,double* U,double* out){
    double A[V*V]={};
    int left=0;
    for(int t=0;t<N;++t){
        advance(A,K,U,e,axis,t,left,coord);
        const double *k=K+V*t,*q=Q+V*t;
        const int p=coord?int(axis[t]):-1;
        double x[V],y[V],h=0;
        read(A,k,q,x,y,p);
        for(int i=0;i<V;++i)h+=k[i]*q[i];
        for(int j=0;j<V;++j){
            int u=t*V+j;
            U[u]=(gate[t]/256.)*(s[t]*val[u]-x[j]/512.);
            out[u]=(y[j]/512.+U[u]*h)/s[t];
        }
        add(A,k,U+t*V,512.,p);
    }
}
I rnd(I x,I d){I q=x+d/2;return q>=0?q/d:-((-q+d-1)/d);}
extern "C" void pairs(int mode,int coord,I gain,const I* e,const I* s,const I* gate,
        const I* axis,const I* val,const I* K,const I* Q,const I* h,const I* g,I* out){
    I A[V*V]={},*U=out,*Y=out+N*V,*M=out+2*N*V,*L=out+3*N*V;
    int left=0;
    for(int t=0;t<N;++t){
        advance(A,K,U,e,axis,t,left,coord);
        const I *k=K+V*t,*q=Q+V*t;
        I a=g[t],D=2*B*a;
        assert(1<=a&&a<=256&&h[t]*h[t]==gate[t]*a);
        if(mode)D+=((511-(D-B)%511)%511);
        const int p=coord?int(axis[t]):-1;
        I x[V],y[V],post=0;
        read(A,k,q,x,y,p);
        for(int j=0;j<V;++j)post+=k[j]*q[j]*512;
        for(int j=0;j<V;++j){
            int u=t*V+j;
            M[u]=B*s[t]*h[t]/128*gain*val[u]-x[j];
            U[u]=rnd(M[u],D);
            L[u]=y[j]+post*U[u];
            Y[u]=rnd(L[u],B*128);
            if(!gate[t])assert(!U[u]);
        }
        add(A,k,U+t*V,I(512),p);
        if((t%241==0||t==N-1)){
            int j=t%V;
            __int128 a0=0,b0=0;
            for(int i=0;i<=t;++i)if(e[t]-e[i]<=W){
                I kk=0,kq=0;
                for(int c=0;c<V;++c){kk+=K[i*V+c]*k[c];kq+=K[i*V+c]*q[c];}
                __int128 c=__int128(U[i*V+j])*(1<<(W-e[t]+e[i]));
                if(i<t)a0+=kk*c;
                b0+=kq*c;
            }
            assert(a0==x[j]&&b0==L[t*V+j]);
        }
    }
}
