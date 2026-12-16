// I0491. Signed rows and columns followed by binary filters.
#include <algorithm>
#include <vector>
#include <random>
#include <cstdint>
#include <numeric>
#include <cstdlib>
using I=int64_t;
using W=int32_t;
using U=uint64_t;
using V=__uint128_t;
using A=__int128_t;
constexpr U p=~U(58);
constexpr int width=1024;
using bank=std::vector<std::vector<int>>;

static bank filters(std::mt19937_64 &rng,int rows,int n,int w){
  bank h(rows);
  std::vector<int> u(n);
  std::iota(u.begin(),u.end(),0);
  for(auto &s:h){
    if(!w){
      U x=0;
      for(int i=0;i<n;i++){
        if(i%64==0)x=rng();
        if((x>>(i%64))&1)s.push_back(i);
      }
    }else{
      for(int j=0;j<w;j++){
        U t=n-j,a=rng();
        while(a<(-t)%t)a=rng();
        std::swap(u[j],u[j+a%t]);
        s.push_back(u[j]);
      }
    }
  }
  return h;
}

extern "C" void probe(int m,int n,int b,int c,int f,int g,U seed,U z,
                      const W *h,I *answer,I *price,U *check){
  if(n!=width||m>1024)std::abort();
  std::mt19937_64 rng(seed);
  auto F=filters(rng,m,b,f),G=filters(rng,n,c,g);
  std::vector<W> proj(c*m);
  std::vector<W> row(c);
  I x=0,y=0;
  for(int j=0;j<n;j++){
    for(int i:G[j]){
      for(int k=0;k<m;k++)proj[i*m+k]+=h[j*m+k];
      x+=m;
    }
  }
  for(int k=0;k<m;k++){
    for(int j=0;j<c;j++)row[j]=proj[j*m+k];
    for(int i:F[k]){
      for(int j=0;j<c;j++)answer[i+j]+=row[j];
      y+=c;
    }
  }
  price[0]=x;price[1]=y;
  std::vector<U> power(std::max(b,c),1);
  for(size_t j=1;j<power.size();j++)power[j]=V(power[j-1])*z%p;
  auto eval=[&](const std::vector<int>& s){
    V v=0;
    for(int j:s)v+=power[j];
    return U(v%p);
  };
  std::vector<A> t(m);
  for(int j=0;j<n;j++){
    A w=eval(G[j]);
    for(int k=0;k<m;k++)t[k]+=w*h[j*m+k];
  }
  U total=0;
  for(int k=0;k<m;k++){
    U v=(t[k]%A(p)+p)%p;
    total=(V(v)*eval(F[k])+total)%p;
  }
  check[0]=total;
}
