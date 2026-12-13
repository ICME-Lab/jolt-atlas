// Full-shape public-weight test. The model is synthetic. The Akita graph runs separately.
#include "sampled.h"
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>
#include <algorithm>
#include <fstream>
#include <chrono>
#include <cassert>
#include <cstring>
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#include <array>
using namespace sample;
using u=uint64_t;
using AK=akita_cuda::Ext;
using namespace std;
extern "C" unsigned char* SHA256(const unsigned char*,size_t,unsigned char*);
extern "C" void *EVP_MD_CTX_new();
extern "C" const void *EVP_shake128();
extern "C" int EVP_DigestInit_ex(void*,const void*,void*);
extern "C" int EVP_DigestUpdate(void*,const void*,size_t);
extern "C" int EVP_DigestFinalXOF(void*,unsigned char*,size_t);
extern "C" void EVP_MD_CTX_free(void*);
using Hash=array<unsigned char,32>;
#ifdef SAMPLE_PUBLIC_G
__device__ const u* public_g;
__device__ u bridge_coefficient(int,int h,int i){return public_g[3*i+h];}
#else
__device__ u bridge_coefficient(int c,int h,int i){return coefficient(c,h,i);}
#endif
void absorb(Hash& h,const void* data,size_t n){
    vector<unsigned char> buf(n+32);
    memcpy(buf.data(),h.data(),32);memcpy(buf.data()+32,data,n);
    assert(SHA256(buf.data(),buf.size(),h.data()));
}
// Single-request views open one leaf at every challenge. Domain tags distinguish leaves and nodes.
Hash tree(const void* data,size_t step,int B){
    Hash h[32]{};
    auto base=static_cast<const unsigned char*>(data);
    int n=B==1?1:32;
    for(int i=0;i<n;i++){
        h[i][0]=1;h[i][1]=i;
        if(i<B)absorb(h[i],base+step*i,step);
        else h[i][0]=3;
    }
    for(;n>1;n/=2)for(int i=0;i<n/2;i++){
        Hash t{};t[0]=2;
        absorb(t,&h[2*i],64);h[i]=t;
    }
    return h[0];
}
#define GPU(x) do{auto e=(x);if(e!=cudaSuccess){fprintf(stderr,"line %d %s\n",__LINE__,cudaGetErrorString(e));exit(3);}}while(0)
#define BLAS(x) do{auto status=(x);if(status!=CUBLAS_STATUS_SUCCESS){fprintf(stderr,"line %d blas %d\n",__LINE__,int(status));exit(4);}}while(0)
template<class T> T* dev(size_t n){T* p;GPU(cudaMalloc(&p,n*sizeof(T)));return p;}
template<class T> void get(T* h,const T* d,size_t n){GPU(cudaMemcpy(h,d,n*sizeof(T),cudaMemcpyDeviceToHost));}
template<class T> void send(T* d,const T* h,size_t n){GPU(cudaMemcpy(d,h,n*sizeof(T),cudaMemcpyHostToDevice));}
void readfile(string path,void* data,size_t n){
    ifstream in(path,ios::binary);assert(in.read((char*)data,n)&&in.peek()==EOF);
}
void dump(string path,const void* p,size_t n){ofstream out(path,ios::binary);out.write((const char*)p,n);assert(out);}
double now(){return chrono::duration<double,milli>(chrono::steady_clock::now().time_since_epoch()).count();}
constexpr int cut=65536,pad=((m+cut-1)/cut)*cut,tiles=pad/cut;
#ifdef SAMPLE_PACKED
// Two selected systematic columns. 13 bits per ordinary value. The embedding
// starts at the next word boundary and uses all 32 bits per entry.
constexpr size_t head=(ordinary*26+63)/64;
constexpr int packed=8*(head+5120);
#else
constexpr int packed=3076080;
#endif
__global__ void unpack(const unsigned char* src,const u *offsets,const unsigned char *shorts,u* x){
    int s=blockIdx.y;
    auto p=src+offsets[s]; bool small=shorts[s];
    for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<M;i+=gridDim.x*blockDim.x){
        u a=0;
        if(i<m){
#ifdef SAMPLE_PACKED
            if(small){
                const u* words=(const u*)p;
                if(i<ordinary){
                    int bit=26*i;
                    u v=words[bit/64]>>(bit%64);
                    if(bit%64>38)v|=words[bit/64+1]<<(64-bit%64);
                    a=(offset-4096+(v&8191))|((offset-4096+((v>>13)&8191))<<32);
                }else a=words[head+i-ordinary];
            }
#else
            if(small){short v=((const short*)p)[i];a=v<0?gold+v:u(v);}
#endif
            else a=((const u*)p)[i];
        }
        x[2*(size_t(s)*M+i)]=uint32_t(a);
        x[2*(size_t(s)*M+i)+1]=a>>32;
    }
}
__global__ void packY(const u* x,int8_t* y,int k){
    int j=blockIdx.y;
    for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<pad;i+=gridDim.x*blockDim.x){
        if(j==k){y[size_t(8*k)*pad+i]=1;continue;}
        auto ix=2*(size_t(j)*M+i);
        for(int l=0;l<2;l++){
            u a=x[ix+l];
            for(int h=0;h<4;h++)y[size_t(j*8+l*4+h)*pad+i]=int((a>>(8*h))&255)-128;
        }
    }
}
__global__ void packG(int8_t* g,int B,int cols){
    int row=blockIdx.y;
    for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<pad;i+=gridDim.x*blockDim.x){
        if(row==B*3){g[size_t(cols-16)*pad+i]=1; continue;}
        auto z=i<m?bridge_coefficient(row/3,row%3,i):0;
        for(int h=0;h<digits;h++,z>>=width){
            g[size_t(row*2*digits+h*2)*pad+i]=int(z&255)-128;
            g[size_t(row*2*digits+h*2+1)*pad+i]=int((z&digitMask)>>8)-128;
        }
    }
}
__global__ void recover(const int* products,int rows,int cols,int k,int n,u* out){
    int idx=blockDim.x*blockIdx.x+threadIdx.x;if(idx>=n)return;
    int l=idx%2,s=(idx/2)%k,d=idx/(k*2*bands),part=idx/(k*2)%bands;
    u total=0;
    for(int i=0;i<2;i++)for(int j=0;j<4;j++){
        int a=8*s+4*l+j,b=2*d+i;
        long long xy=0,x=0,y=0;
        for(int h=part*(tiles/bands);h<(part+1)*(tiles/bands);h++){
            const int* t=products+size_t(h)*rows*cols;
            xy+=t[b*rows+a]; x+=t[(cols-16)*rows+a];y+=t[b*rows+rows-16];
        }
        total+=u(xy+128*(x+y)+int64_t(pad/bands)*16384)<<(8*(i+j));
    }
    out[idx]=total;
}
__global__ void mixture(const u *x,int k,const Ext* weights,Ext* table){
    for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<M;i+=gridDim.x*blockDim.x){
        akita_cuda::DotProduct a{},b{};
        if(i<m) for(int s=0;s<k;s++)for(int l=0;l<2;l++){
            u v=x[2*(size_t(s)*M+i)+l];auto w=weights[2*s+l];
            a.accumulate(w.c0,v);b.accumulate(w.c1,v);
        }
        table[i]={a.value(),b.value()};
    }
}
__global__ void factors(const Ext* alpha,Ext* left){
    int c=blockIdx.y;auto e=alpha;alpha+=bandBits+D*c;
    for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<M;i+=gridDim.x*blockDim.x){
        akita_cuda::DotProduct a{},b{};
        if(i<m)for(int h=0;h<3;h++){
            u v=bridge_coefficient(c,h,i);
            for(int d=0;d<digits;d++,v>>=width){
                auto t=alpha[h*digits+d];a.accumulate(t.c0,v&digitMask);b.accumulate(t.c1,v&digitMask);
            }
        }
        Ext val{a.value(),b.value()};
        if(bandBits)val=val*eq_weight(i/bandRows,e,bandBits);
        left[size_t(c)*M+i]=val;
    }
}
__device__ Ext warpSum(Ext a){
    for(int w=16;w;w>>=1)a=a+Ext{__shfl_down_sync(0xffffffff,a.c0,w),__shfl_down_sync(0xffffffff,a.c1,w)};
    return a;
}
__device__ Ext blockSum(Ext a){
    __shared__ Ext tmp[8];
    int i=threadIdx.x;a=warpSum(a);
    if(!(i&31))tmp[i/32]=a;
    __syncthreads();
    a=warpSum(i<8?tmp[i]:Ext{});
    __syncthreads();
    return a;
}
__global__ void products(const Ext* x,const Ext* y,int pairs,Ext* tmp){
    x+=size_t(blockIdx.y)*2*pairs;
    Ext z[3]{};
    for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<pairs;i+=blockDim.x*gridDim.x){
        Ext a=x[2*i],b=x[2*i+1],c=y[2*i],d=y[2*i+1];
        z[0]=z[0]+a*c;z[1]=z[1]+b*d;z[2]=z[2]+(b-a)*(d-c);
    }
    for(int j=0;j<3;j++){
        Ext q=blockSum(z[j]);
        if(!threadIdx.x)tmp[(3*blockIdx.y+j)*gridDim.x+blockIdx.x]=q;
    }
}
__global__ void finishRound(const Ext* tmp,int n,Ext* out){
    Ext z{};
    for(int i=threadIdx.x;i<n;i+=blockDim.x)z=z+tmp[n*blockIdx.x+i];
    z=blockSum(z);
    if(!threadIdx.x)out[blockIdx.x]=z;
}
__global__ void bindVar(const Ext* x,Ext* y,int n,Ext r){
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i<n)y[i]=akita_cuda::fold(x[2*i],x[2*i+1],r);
}
void addword(vector<unsigned char>& v,const void* p,size_t n){
    auto b=(const unsigned char*)p;v.insert(v.end(),b,b+n);
}
int main(int argc,char** argv){
    assert(argc==5);
    string dir=string(argv[1])+"/";
    int logk=atoi(argv[2])-22,k=1<<logk,B=atoi(argv[3]),reps=atoi(argv[4]);
    assert((B==1||B==24)&&logk>=6&&logk<=8);
#ifdef SAMPLE_PUBLIC_G
    assert(B==1&&k==128&&width==11);
    vector<u> host_g(3*m);readfile("public-g",host_g.data(),24*m);
    u* device_g=dev<u>(3*m);
    send(device_g,host_g.data(),3*m);
    GPU(cudaMemcpyToSymbol(public_g,&device_g,sizeof(device_g)));
#endif
    vector<uint32_t> idx(k);readfile(dir+"indices",idx.data(),4*k);
    Hash seal{};readfile(dir+"seal",seal.data(),32);
    vector<u> y(4*C);readfile("cycles",y.data(),y.size()*8);
    vector<u> offsets(k);vector<unsigned char> small(k);
    size_t bytes=0;for(int s=0;s<k;s++){
        offsets[s]=bytes;
#ifdef SAMPLE_PACKED
        small[s]=s<sample::pairs;
#else
        small[s]=idx[s]<C;
#endif
        bytes+=small[s]?packed:8*m;
    }
    unsigned char* pinned;GPU(cudaMallocHost(&pinned,bytes));
    memset(pinned,0,bytes);
    for(int s=0;s<k;s++)for(int i=0;i<m;i++){
        auto a=encoded(y.data(),idx.data(),s,i);auto p=pinned+offsets[s];
#ifdef SAMPLE_PACKED
        if(small[s]){
            auto words=(u*)p;
            if(i<ordinary){
                unsigned lo=uint32_t(a)+4096-offset,hi=(a>>32)+4096-offset;
                assert(lo<8192&&hi<8192);
                int bit=26*i;
                u v=lo|(hi<<13);
                words[bit/64]|=v<<(bit%64);
                if(bit%64>38)words[bit/64+1]|=v>>(64-bit%64);
            }else words[head+i-ordinary]=a;
        }else ((u*)p)[i]=a;
#else
        if(small[s])((short*)p)[i]=short(a>4095?a-gold:a);else ((u*)p)[i]=a;
#endif
    }
    // Disjoint selected column extents only, never a full RS file. Cache residency is reported.
    int fd=open("subset.tmp",O_RDWR|O_CREAT|O_TRUNC,0600);assert(fd>=0);
    vector<off_t> file(k);off_t pos=0;
    for(int a=0;a<k;a++){
        int s=(73*a+7)&(k-1);file[s]=pos;size_t n=small[s]?packed:8*m;
        assert(pwrite(fd,pinned+offsets[s],n,pos)==ssize_t(n));
        pos+=((n+4095)/4096)*4096;
    }
    assert(!fsync(fd));
    int advise=posix_fadvise(fd,0,0,POSIX_FADV_DONTNEED);
    auto mapping=mmap(nullptr,pos,PROT_READ,MAP_SHARED,fd,0);vector<unsigned char> bits((pos+4095)/4096);
    int resident=-1;
    if(mapping!=MAP_FAILED){
        if(!mincore(mapping,pos,bits.data()))resident=count_if(bits.begin(),bits.end(),[](unsigned char v){return v&1;});
        munmap(mapping,pos);
    }
    double start=now();
    for(int s=0;s<k;s++){
        size_t n=small[s]?packed:8*m;
        assert(pread(fd,pinned+offsets[s],n,file[s])==ssize_t(n));
    }
    printf("io n=%d B=%d bytes=%zu selected_read_ms=%.3f cached_pages=%d total_pages=%zu advise=%d\n",22+logk,B,bytes,now()-start,resident,bits.size(),advise);
    close(fd);unlink("subset.tmp");
    auto input=dev<unsigned char>(bytes);auto flags=dev<unsigned char>(k);auto off=dev<u>(k);
    send(flags,small.data(),k);send(off,offsets.data(),k);
    u* x=dev<u>(2ULL*k*M);
    int rows=8*k+16,cols=(B*2*D+15)/16*16+16,nt=B*2*D*bands*k;
    auto ia=dev<int8_t>(size_t(pad)*rows),ib=dev<int8_t>(size_t(pad)*cols);
    GPU(cudaMemset(ia,0,size_t(pad)*rows));GPU(cudaMemset(ib,0,size_t(pad)*cols));
    auto raw=dev<int>(size_t(rows)*cols*tiles);auto dot=dev<u>(nt);
    cublasHandle_t blas;BLAS(cublasCreate(&blas));
    auto left=dev<Ext>(size_t(B+1)*M),work=dev<Ext>(size_t(B+1)*M/2);
    auto weights=dev<Ext>(2*k),alphas=dev<Ext>(bandBits+D*B),tmp=dev<Ext>(1024*3*B),res=dev<Ext>(3*B);
    vector<u> T(nt);vector<Ext>w(2*k),mix(1+logk+bandBits+D*B),z(3*B),point(22+logk),last(B+1),acc(B);
    int one=1,zero=0;
    for(int trial=0;trial<=reps;trial++){
        vector<unsigned char> out;
        GPU(cudaDeviceSynchronize());double t0=now();
        send(input,pinned,bytes);
        unpack<<<dim3(256,k),256>>>(input,off,flags,x);
        GPU(cudaDeviceSynchronize());double t1=now();
        packY<<<dim3(256,k+1),256>>>(x,ia,k);
        packG<<<dim3(256,3*B+1),256>>>(ib,B,cols);
        for(int i=0;i<tiles;i++)BLAS(cublasGemmEx(blas,CUBLAS_OP_T,CUBLAS_OP_N,rows,cols,cut,
            &one,ia+i*cut,CUDA_R_8I,pad,ib+i*cut,CUDA_R_8I,pad,&zero,raw+size_t(rows)*cols*i,CUDA_R_32I,rows,CUBLAS_COMPUTE_32I,CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        recover<<<(nt+255)/256,256>>>(raw,rows,cols,k,nt,dot);
        get(T.data(),dot,nt);
        double t2=now();
        Hash state=seal;
        uint32_t variant=width;
        absorb(state,&variant,4);
        auto root=tree(T.data(),T.size()*8/B,B);
        absorb(state,root.data(),32);
        addword(out,T.data(),T.size()*8);
        auto ctx=EVP_MD_CTX_new();
        assert(ctx&&EVP_DigestInit_ex(ctx,EVP_shake128(),nullptr)==1&&EVP_DigestUpdate(ctx,state.data(),32)==1);
        assert(EVP_DigestFinalXOF(ctx,(unsigned char*)mix.data(),16*mix.size())==1);EVP_MD_CTX_free(ctx);
        for(auto v:mix)assert(v.c0<akita_cuda::modulus&&v.c1<akita_cuda::modulus);
        point[0]=mix[0];copy_n(&mix[1],logk,&point[22]);
        for(int s=0;s<k;s++){
            Ext b=eq_weight(s,&mix[1],logk);
            w[2*s+1]=b*mix[0];w[2*s]=b-w[2*s+1];
        }
        const Ext* e=&mix[1+logk];const Ext* alpha=e+bandBits;
        send(weights,w.data(),w.size());send(alphas,e,bandBits+D*B);
        mixture<<<4096,256>>>(x,k,weights,left+size_t(B)*M);
        factors<<<dim3(2048,B),256>>>(alphas,left);
        for(int c=0;c<B;c++){
            acc[c]={};
            for(int d=0;d<D;d++)for(int band=0;band<bands;band++){
                Ext subtotal{};
                for(int j=0;j<2*k;j++){
                    u v=T[((c*D+d)*bands+band)*2*k+j];assert(v<=bound);
                    subtotal=subtotal+scale(w[j],v);
                }
                acc[c]=acc[c]+alpha[c*D+d]*subtotal*eq_weight(band,e,bandBits);
            }
        }
        GPU(cudaDeviceSynchronize());double t3=now();
        auto src=left,dst=work;
        for(int round=0;round<21;round++){
            int n=M>>(round+1),blocks=min(1024,(n+255)/256);
            products<<<dim3(blocks,B),256>>>(src,src+size_t(B)*2*n,n,tmp);
            finishRound<<<3*B,256>>>(tmp,blocks,res);
            get(z.data(),res,z.size());root=tree(z.data(),48,B);absorb(state,root.data(),32);
            addword(out,z.data(),z.size()*16);
            Ext r;memcpy(&r,state.data(),16);point[round+1]=r;
            assert(r.c0<akita_cuda::modulus&&r.c1<akita_cuda::modulus);
            for(int c=0;c<B;c++){
                auto a=z[3*c],b=z[3*c+1],d=z[3*c+2];auto e=a+b;
                assert(e.c0==acc[c].c0&&e.c1==acc[c].c1);
                acc[c]=akita_cuda::fold(a,b,r)+d*r*(r-Ext{1,0});
            }
            bindVar<<<((B+1)*n+255)/256,256>>>(src,dst,(B+1)*n,r);
            swap(src,dst);
        }
        get(last.data(),src,B+1);
        for(int c=0;c<B;c++){auto a=last[c]*last[B];assert(a.c0==acc[c].c0&&a.c1==acc[c].c1);}
        addword(out,last.data(),last.size()*16);
        vector<unsigned char> statement;
#ifdef SAMPLE_PLANAR
        string label="public-planes/v1";
        label.append((const char*)state.data(),32);
        assert(SHA256((const unsigned char*)label.data(),label.size(),state.data()));
        rotate(point.begin(),point.begin()+1,point.begin()+22);
#endif
        addword(statement,state.data(),32);addword(statement,point.data(),point.size()*16);
        addword(statement,&last[B],16);
        double t4=now();
        printf("bridge width=%d n=%d B=%d trial=%d transfer_ms=%.3f int8_ms=%.3f mix_ms=%.3f rounds_ms=%.3f total_ms=%.3f\n",
            width,22+logk,B,trial,t1-t0,t2-t1,t3-t2,t4-t3,t4-t0);
        if(trial==reps){
            dump(dir+"rounds",out.data(),out.size());dump(dir+"statement",statement.data(),statement.size());
        }
        fflush(stdout);
    }
    cublasDestroy(blas);GPU(cudaFreeHost(pinned));GPU(cudaDeviceReset());
}
