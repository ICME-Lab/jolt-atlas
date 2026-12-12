// Check the FlashProve tail and a quadratic reduction against Mac-generated vectors.
#include "fp64.cuh"
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <utility>
using namespace akita_cuda;
using u64 = uint64_t;
constexpr int EDEG=2, ZERO_ELEMENT=1, N=65536, K=128, T=128;
__device__ int failed;
__device__ void raise_flags(int flag){atomicOr(&failed,flag);}
__device__ u64 gf_add(u64 x,u64 y){return add(x,y);}
__device__ u64 gf_sub(u64 x,u64 y){return sub(x,y);}
__device__ u64 coord(Ext v,int i){return i?v.c1:v.c0;}
__device__ Ext ext_from(u64 *s){return {s[0],s[1]};}
__host__ __device__ Ext ext_base(u64 a){return {a,0};}
#include "ga-tail.cuh"

#define CK(x) do{auto err=(x);if(err!=cudaSuccess){fprintf(stderr,"%d %s\n",__LINE__,cudaGetErrorString(err));exit(1);}}while(0)
template<class V> V* alloc(int n){
 V* ptr; CK(cudaMallocManaged(&ptr,n*sizeof(V))); return ptr;
}
void check(Ext a,Ext b,int i){
 if(a.c0!=b.c0||a.c1!=b.c1){fprintf(stderr,"mismatch at %d\n",i);exit(2);}
}
__global__ void tie(Ext* w,Ext* col,Ext* row,Ext* chi){
 int j=blockIdx.x,i=threadIdx.x;
 if(i<43) w[j*64+i]=Ext{}-(*chi)*row[i]*col[j];
}
__global__ void reduce_round(Ext *in,Ext *out,Ext *s,int n,Ext r){
 __shared__ Ext a[256],b[256];
 int t=threadIdx.x,i=blockIdx.x*256+t;
 Ext c{},d{};
 if(i<n/2)for(int k=0;k<4;k++){
  Ext *x=in+N*k,*w=x+4*N;
  Ext x0=x[2*i],x1=x[2*i+1],w0=w[2*i],w1=w[2*i+1];
  c=c+x0*w0;d=d+(x1-x0)*(w1-w0);
  out[k*N+i]=fold(x0,x1,r);out[(k+4)*N+i]=fold(w0,w1,r);
 }
 a[t]=c;b[t]=d;
 for(int j=128;j;j>>=1){__syncthreads();if(t<j){a[t]=a[t]+a[t+j];b[t]=b[t]+b[t+j];}}
 if(!t){s[2*blockIdx.x]=a[0];s[2*blockIdx.x+1]=b[0];}
}
int main(){
 auto chi=alloc<Ext>(1),p=alloc<Ext>(T+1),g=alloc<Ext>(K),row=alloc<Ext>(64),r=alloc<Ext>(6);
 auto cf=alloc<signed char>(K*T);
 auto x=alloc<Ext>(8*N),y=alloc<Ext>(8*N),s=alloc<Ext>(256);
 for(int seg=0;seg<2;seg++){
  auto f=fopen(seg?"ga1.bin":"ga0.bin","rb");if(!f)return 3;
  auto read=[&](auto* a,int n){if(fread(a,sizeof(*a),n,f)!=size_t(n))exit(4);};
  Ext l[K],msgs[52];read(chi,1);read(cf,K*T);read(l,K);read(x,8*N);read(msgs,52);
  if(fgetc(f)!=EOF)return 5;fclose(f);
  kf_powers<<<1,256>>>(chi,nullptr,T+1,p);
  kh_gam<T><<<16,256>>>(cf,K,p,g);
  kf_tie_powers<<<1,64>>>(p+T,6,64,r,row);
  tie<<<K,64>>>(x+4*N,g,row,chi);
  CK(cudaDeviceSynchronize());int bad;CK(cudaMemcpyFromSymbol(&bad,failed,sizeof(int)));if(bad)return 6;
  for(int j=0;j<K;j++)check(l[j],g[j],j);
  for(int n=N,i=0;n>1;n>>=1,i+=3){
   int blocks=(n/2+255)/256;
   reduce_round<<<blocks,256>>>(x,y,s,n,msgs[i+2]);CK(cudaDeviceSynchronize());
   for(int k=0;k<2;k++){
    Ext sum{};for(int b=0;b<blocks;b++)sum=sum+s[2*b+k];
    check(sum,msgs[i+k],i+k);
   }
   std::swap(x,y);
  }
  for(int k=0;k<4;k++)check(x[k*N],msgs[48+k],48+k);
  printf("reader=%d columns=128 round_coefficients=32 terminal_values=4 match=true\n",seg);
 }
}
