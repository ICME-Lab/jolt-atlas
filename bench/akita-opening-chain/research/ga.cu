// Check the FlashProve tail and a quadratic reduction against Mac-generated vectors.
#include "fp64.cuh"
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <utility>
using namespace akita_cuda;
using u64 = uint64_t;
#ifdef GA_MATRICES
#define GA_LOOKUP
constexpr int A=6;
#elif defined(GA_LOOKUP)
constexpr int A=5;
#else
constexpr int A=4;
#endif
constexpr int M=A==6?256:128;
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
#ifdef GA_LOOKUP
// Both calls use 10 address bits. The high digit table repeats every 256 rows.
__global__ void leaves(const Ext *z,const Ext *bits,Ext *keys,Ext *table,Ext shift,Ext alpha){
 int i=blockIdx.x*blockDim.x+threadIdx.x;
 if(i<2*M*T){
  int q=i/(2*M)*(2*M)+(i%2)*M+(i/2)%M;
  keys[i]=alpha-z[q]-(i%2?shift:Ext{});
 }
 int t=i/64;
 Ext val=(i/32)%2?shift+ext_base(t%256):ext_base(t);
 Ext b=bits[i];
 if(b.c0>1||b.c1) raise_flags(2);
 table[i]=ext_base(1)+b*(alpha-ext_base(1)-val);
}
__global__ void product(Ext *v,int n){
 int i=blockIdx.x*blockDim.x+threadIdx.x;
 if(i<n)v[i]=v[i]*v[i+n];
}
#include "ga-full.cuh"
void digit_lookup(Ext *x,Ext *scratch,Ext shift,Ext alpha){
 Ext *keys=scratch,*table=scratch+N;
 leaves<<<N/256,256>>>(x+2*N,x+3*N,keys,table,shift,alpha);
 for(int n=N/2;n;n>>=1){
  if(n>=32)product<<<(n+255)/256,256>>>(table,n);
  if(n<2*M*T)product<<<(n+255)/256,256>>>(keys,n);
 }
 CK(cudaDeviceSynchronize());
 Ext p=table[31];
 for(int j=30;j>=0;j--)p=square(p)*table[j];
 check(p,keys[0],-1);
 printf("key_leaves=%d table_leaves=65536 roots=32 product_match=true\n",2*M*T);
}
#endif
__global__ void tie(Ext* w,Ext* col,Ext* row,Ext* chi,int rows,int first){
 int j=blockIdx.x,i=threadIdx.x;
 if(i<(rows+2)/3)w[j*64+i]=Ext{}-tail_power(*chi,1+T*first)*row[i]*col[j];
}
// Independently recover the signed lanes of these small fixture entries
// and form each digit pair from the packed commitment source and trits.
__global__ void check_digits(const Ext *packed,const signed char *cf,
                             const Ext *zz,int off){
 int i=blockIdx.x,u=threadIdx.x;
 int value=1<<17;
 for(int j=0;j<K;j++){
  u64 a=packed[j*64+i/3].c0;
  long long n=a>modulus/2?-static_cast<long long>(modulus-a):static_cast<long long>(a);
  int digit=0;
  for(int d=0;d<=i%3;d++){
   digit=int((n+(1<<19))&((1<<20)-1))-(1<<19);
   n=(n-digit)/(1<<20);
  }
  value+=digit*cf[j*T+u];
 }
 int x=u*2*M+off+i;
 if(zz[x].c0!=u64(value%1024)||zz[x+M].c0!=u64(value/1024)||
    zz[x].c1||zz[x+M].c1)raise_flags(4);
}
__global__ void reduce_round(Ext *in,Ext *out,Ext *s,int n,Ext r){
 __shared__ Ext a[256],b[256];
 int t=threadIdx.x,i=blockIdx.x*256+t;
 Ext c{},d{};
 if(i<n/2)for(int k=0;k<A;k++){
  Ext *x=in+N*k,*w=x+A*N;
  Ext x0=x[2*i],x1=x[2*i+1],w0=w[2*i],w1=w[2*i+1];
  c=c+x0*w0;d=d+(x1-x0)*(w1-w0);
  out[k*N+i]=fold(x0,x1,r);out[(k+A)*N+i]=fold(w0,w1,r);
 }
 a[t]=c;b[t]=d;
 for(int j=128;j;j>>=1){__syncthreads();if(t<j){a[t]=a[t]+a[t+j];b[t]=b[t]+b[t+j];}}
 if(!t){s[2*blockIdx.x]=a[0];s[2*blockIdx.x+1]=b[0];}
}
int main(){
 auto chi=alloc<Ext>(1),p=alloc<Ext>(T+1),g=alloc<Ext>(9*K),row=alloc<Ext>(64),r=alloc<Ext>(6);
 auto cf=alloc<signed char>(9*K*T);
 auto x=alloc<Ext>(2*A*N),y=alloc<Ext>(2*A*N),s=alloc<Ext>(256);
 for(int seg=0;seg<2;seg++){
  auto f=fopen(seg?"ga1.bin":"ga0.bin","rb");if(!f)return 3;
  auto read=[&](auto* a,int n){if(fread(a,sizeof(*a),n,f)!=size_t(n))exit(4);};
  int matrices=A==6?(seg?5:9):1,cols=K*matrices;
  Ext l[9*K],msgs[48+A];read(chi,1);read(cf,cols*T);read(l,cols);read(x,2*A*N);read(msgs,48+A);
#ifdef GA_LOOKUP
  Ext shift,alpha;read(&shift,1);read(&alpha,1);
  digit_lookup(x,y,shift,alpha);
  if(seg==0 && A==5)full_shapes(*chi,shift,alpha);
#endif
  if(fgetc(f)!=EOF)return 5;fclose(f);
  kf_powers<<<1,256>>>(chi,nullptr,T+1,p);
  kh_gam<T><<<16,256>>>(cf,cols,p,g);
  kf_tie_powers<<<1,64>>>(p+T,6,64,r,row);
  const int feed[]={32,32,32,32,16,16,64,16,16},attn[]={64,32,64,32,64};
  int off=0,local=0,first=0;
  for(int mu=0;mu<matrices;mu++){
   int rows=A==6?(seg?attn:feed)[mu]:128;
   bool qa=matrices==1||mu==(seg?4:6);
   int base=qa?0:5*N+local++*K*64;
   tie<<<K,64>>>(x+A*N+base,g+mu*K,row,chi,rows,first);
   check_digits<<<rows,T>>>(x+base,cf+mu*K*T,x+2*N,off);
   int stride=1;while(stride<(rows+2)/3)stride*=2;
   off+=rows;first+=stride;
  }
  if(off!=M)return 7;
  CK(cudaDeviceSynchronize());int bad;CK(cudaMemcpyFromSymbol(&bad,failed,sizeof(int)));if(bad)return 6;
  for(int j=0;j<cols;j++)check(l[j],g[j],j);
  for(int n=N,i=0;n>1;n>>=1,i+=3){
   int blocks=(n/2+255)/256;
   reduce_round<<<blocks,256>>>(x,y,s,n,msgs[i+2]);CK(cudaDeviceSynchronize());
   for(int k=0;k<2;k++){
    Ext sum{};for(int b=0;b<blocks;b++)sum=sum+s[2*b+k];
    check(sum,msgs[i+k],i+k);
   }
   std::swap(x,y);
  }
  for(int k=0;k<A;k++)check(x[k*N],msgs[48+k],48+k);
  printf("reader=%d columns=%d digits=%d round_coefficients=32 terminal_values=%d match=true\n",seg,cols,2*T*M,A);
 }
}
