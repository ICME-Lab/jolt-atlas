// Synthetic row projection with a separable host oracle.
// 65536 cells per column, three signed digits per base element.
#include <algorithm>
constexpr int ROWS=21846;
__global__ void init_matrix(u64 *v,int n){
 for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<n;i+=gridDim.x*blockDim.x){
  int row=i%ROWS,col=i/ROWS;
  int cell=(row%31-15)+(col%47-23);
  u64 radix=row==ROWS-1?1:1+(1ULL<<20)+(1ULL<<40);
  v[i]=(signed_digit(cell)*ext_base(radix)).c0;
 }
}
__global__ void project(const u64 *v,const Ext *rw,Ext *out){
 __shared__ Ext sum[256];
 int c=blockIdx.x,t=threadIdx.x;
 Ext acc{};
 for(int r=t;r<ROWS;r+=256)acc=acc+ext_base(v[c*ROWS+r])*rw[r];
 sum[t]=acc;
 for(int d=128;d;d>>=1){
  __syncthreads();
  if(t<d)sum[t]=sum[t]+sum[t+d];
 }
 if(!t)out[c]=sum[0];
}
__global__ void full_keys(Ext *v,int mz,int stride,Ext shift,Ext alpha){
 for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<256*stride;i+=gridDim.x*blockDim.x){
  int c=i&1,x=(i>>1)%stride;
  v[i]=alpha-(c?shift:Ext{})-ext_base(x<mz?x%(c?256:1024):0);
 }
}
void full_shapes(Ext chi,Ext shift,Ext alpha){
 Ext step=tail_power(chi,128);
 auto rw=alloc<Ext>(ROWS),out=alloc<Ext>(7200);
 auto v=alloc<u64>(ROWS*7200);
 Ext a{},b{},power=ext_base(1);
 for(int i=0;i<ROWS;i++){
  rw[i]=power;
  Ext w=power*ext_base(i==ROWS-1?1:1+(1ULL<<20)+(1ULL<<40));
  a=a+w*signed_digit(i%31-15);b=b+w;power=power*step;
 }
 cudaEvent_t start,end;CK(cudaEventCreate(&start));CK(cudaEventCreate(&end));
 for(int k:{1536,5990,7200}){
  init_matrix<<<4096,256>>>(v,ROWS*k);
  project<<<k,256>>>(v,rw,out);CK(cudaDeviceSynchronize());
  float ms[9];
  for(float &x:ms){
   CK(cudaEventRecord(start));
   project<<<k,256>>>(v,rw,out);
   CK(cudaEventRecord(end));CK(cudaEventSynchronize(end));CK(cudaEventElapsedTime(&x,start,end));
  }
  std::sort(ms,ms+9);
  for(int j=0;j<k;j++)check(out[j],a+b*signed_digit(j%47-23),j);
  printf("rows=%d cols=%d projection_ms_median=%.4f min=%.4f max=%.4f trials=9 checked=%d\n",ROWS,k,ms[4],ms[0],ms[8],k);
 }
 CK(cudaFree(v));CK(cudaFree(rw));CK(cudaFree(out));
 for(int mz:{499712,221184}){
  int stride=mz==499712?524288:262144;
  auto keys=alloc<Ext>(256*stride);
  full_keys<<<8192,256>>>(keys,mz,stride,shift,alpha);CK(cudaDeviceSynchronize());
  CK(cudaEventRecord(start));
  for(int n=128*stride;n;n>>=1)product<<<(n+255)/256,256>>>(keys,n);
  CK(cudaEventRecord(end));CK(cudaEventSynchronize(end));float ms;
  CK(cudaEventElapsedTime(&ms,start,end));
  Ext oracle=ext_base(1);
  for(int c:{0,1}){
   int range=c?256:1024;
   Ext base=alpha-(c?shift:Ext{});
   oracle=oracle*tail_power(base,128*(stride-mz));
   for(int d=0;d<range;d++)oracle=oracle*tail_power(base-ext_base(d),128*(mz/range));
  }
  check(keys[0],oracle,mz);
  printf("mz=%d key_leaves=%d key_product_ms_single=%.4f padded_product_match=true\n",mz,256*stride,ms);
  CK(cudaFree(keys));
 }
 CK(cudaEventDestroy(start));CK(cudaEventDestroy(end));
}
