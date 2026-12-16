// I0490. Evaluate the integer channels and rejoin exact Down sums.
#include <cstdint>
#include <cstdlib>
using Z=__int128_t;
using I=int64_t;
using W=int32_t;
constexpr I B=I(1)<<31;
constexpr Z P=(Z(1)<<64)-59;
extern "C" int fill(int t,int n,const W *g,const W *u,const I *a,const I *b,
                    const I *c,double *x,double *y,double *z) {
  int used=0;
  for(int i=0;i<t;i++)for(int j=0;j<n;j++){
    int p=i*n+j;
    Z v=a[j]+(b[j]+Z(c[j])*g[p])*g[p];
    v*=u[p];
    x[p]=I(v&(B-1));v>>=31;
    if(v>=-B && v<B){y[p]=I(v);z[p]=0;}
    else{
      y[p]=I(v&(B-1));v>>=31;
      if(v < -B || v >= B)std::abort();
      z[p]=I(v);
      used=1;
    }
  }
  return used;
}
static I ordinary(Z x,int k){return I((x+(Z(1)<<(k-1)))>>k);}
static I cyclic(Z x,int k){
  Z w=x+(Z(1)<<63)+(Z(1)<<(k-1));
  if(w<0||w>=P){w%=P;if(w<0)w+=P;}
  return I(w>>k)-(I(1)<<(63-k));
}
extern "C" void score(int n,int k,const I *kept,const W *target,const double *x,
                     const double *y,const double *z,I *log,I *out){
  Z cost[4]={};
  for(int p=0;p<n;p++){
    Z s=(Z(I(z[p]))*B+I(y[p]))*B+I(x[p]);
    Z w=s+Z(kept[p])*(Z(1)<<(k-32));
    I u=ordinary(w,k), c=cyclic(w,k), l=ordinary(s,k), m=cyclic(s,k);
    I v=ordinary(kept[p],32);
    I r[]={u,c,v+l,v+m};
    for(int i=0;i<4;i++){
      I e=std::abs(r[i]-target[p]);
      cost[i]+=Z(e)*e;
      if(e>log[4+i])log[4+i]=e;
    }
    log[8]+=u!=c;
    log[9]+=l!=m;
    log[10]+=v+l!=u;
    if(std::abs(u)>log[11])log[11]=std::abs(u);
    if(std::abs(l)>log[12])log[12]=std::abs(l);
    if(p==0||p==n-1){
      I *q=out+(p==0?0:6);
      q[0]=u;q[1]=c;q[2]=l;q[3]=m;q[4]=v;q[5]=target[p];
    }
  }
  for(int i=0;i<4;i++){
    Z s=cost[i]+log[i];
    if(s>INT64_MAX)std::abort();
    log[i]=I(s);
  }
}
