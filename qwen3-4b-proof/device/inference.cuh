#pragma once
#include "arithmetic.cuh"

namespace q4 {
struct Blas{
    cublasHandle_t handle{};
    double one=1,zero=0;
    static void test(cublasStatus_t r){if(r!=CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("cuBLAS "+std::to_string(int(r)));}
    Blas(cudaStream_t s,void* workspace){
        test(cublasCreate(&handle));test(cublasSetStream(handle,s));
        test(cublasSetWorkspace(handle,workspace,32<<20));
    }
    void product(int count,int foot,int cols,int inner,bool trans,const double* a,
                 const double* b,double* c,bool shared=false)const{
        test(cublasDgemmStridedBatched(handle,trans?CUBLAS_OP_T:CUBLAS_OP_N,CUBLAS_OP_N,
            foot,cols,inner,&one,a,trans?inner:foot,foot*inner,
            b,inner,shared?0:cols*inner,&zero,c,foot,foot*cols,count));
    }
    void product_ldc(int foot,int cols,int inner,const double* a,
                     const double* b,double* c,int ldc)const{
        test(cublasDgemm(handle,CUBLAS_OP_T,CUBLAS_OP_N,
            foot,cols,inner,&one,a,inner,b,inner,&zero,c,ldc));
    }
    ~Blas(){cublasDestroy(handle);}
};

G void expand_weights(const S* w,double* mat,int rows,int* maxima){
    for(int i=gid();i<rows*H;i+=stride()){
        int j=i/K%K,col=i%K,part=i/TILE;
        int row=part/5*K+j;
        mat[row*H+part%5*K+col]=w[i];
    }
    if(maxima){
        // One warp reads one part of a Down column.
        for(int row=gid()/32;row<rows;row+=stride()/32){
            int v=0;
            for(int c=lane();c<H;c+=32)v=max(v,abs(int(w[tile(row,c)])));
            v=int(maxw(I(v)));
            if(!lane())maxima[row]=v;
        }
    }
}
G void embed(Shape h,Model m,const U32* request,I* state,Mail* mail){
    for(int i=gid();i<T*H;i+=stride()){
        int t=i/H;
        U32 id=t<h.t?request[6+t]:0;
        if(id>=V){bad(&mail->err,1);id=0;}
        state[i]=I(m.w[tile(id,i%H)])*(1<<28);
    }
    if(!gid()){
        if(request[h.t+6]>=V||request[0]!=h.first()+1||request[1]!=h.r||
            request[2]<h.r||request[2]>T||request[3]!=(h.keep!=1))bad(&mail->err,1);
    }
}
// The active rotary inputs are already at their restored per-head scale.
// Pack the same-width U and L of F4489–F4495, including the direct branch.
G void rotate(Trace x,Model model,int l,Mail* m){
    int t=blockIdx.x%T,h=blockIdx.x/T,j=threadIdx.x;
    int k=idx(t,h*128+j);
    int power=1<<model.c->exp[l][h];
    I v=I(x.read(Y+12*l,k))*power;
    I mate=I(x.read(Y+12*l,k^64))*power;
    I norm=all(v*v);
    __shared__ Head head;
    if(!j)head=denominator(norm,m);
    __syncthreads();
    I n=mul_phase(model.c,l,h,t,j,v,mate);
    I o=rd(n,head.d),r=n-head.d*o+head.d/2;
    I up=head.stride?min(r/head.stride,I(head.upper-1)):0;
    I u=head.stride?up*(BASE/head.upper):r;
    I low=head.stride?r-up*head.stride:r+BASE-head.d;
    if(o < -32768||o>=32768||u<0||u>=BASE||low<0||low>=BASE)bad(&m->err,15);
    x.set(ROT+10*l,k,W(o+32768));
    x.set(AUX+10*l,k,W(u));
    x.set(LOW+10*l,k,W(low));
    if(!j){
        W words[15];
        head_words(head,norm,words,1);
        int col=idx(t,l*40+h);
        #pragma unroll
        for(int a=0;a<15;a++)x.set(a<12?HEAD+3*a:RHEAD+3*(a-12),col,words[a]);
    }
}
G void unpack_qkv(Trace x,Model m,int l,double* q,double* key,double* value){
    for(int i=gid();i<T*4096;i+=stride()){
        int h=i/(128*T),j=i%128,t=i/128%T;
        q[i]=x.read(ROT+10*l,idx(t,h*128+j));
        int col=h/4*128+j;
        key[i]=x.read(ROT+10*l+8,idx(t,col));
        value[i]=x.read(Y+12*l+10,idx(t,col))*(1<<m.c->exp[l][40+h/4]);
    }
}
// F5543-F5545. logf proposes an interior trial only. Every update
// and the two final inequalities use the exact integer table.
template<int N> D int reduce_sum(int a){
    int v=__reduce_add_sync(FULL,a);
    if constexpr(N==32)return v;
    else{
        __shared__ int part[N/32];
        __syncthreads();
        if(!lane())part[threadIdx.x/32]=v;
        __syncthreads();
        return __reduce_add_sync(FULL,lane()<N/32?part[lane()]:0);
    }
}
template<int N,int R> D int total_at(const W* lut,int (&d)[R],int mid){
    int total=0;
    #pragma unroll
    for(int i=0;i<R;i++)total+=lut[min(d[i]+mid,32768)];
    return reduce_sum<N>(total);
}
template<int N,int R> D int tighten(const W* lut,int (&d)[R],int units,int lo,int hi){
    while(lo+1<hi){
        int mid=(lo+hi)/2;
        if(total_at<N>(lut,d,mid)>units)lo=mid;else hi=mid;
    }
    return hi;
}

template<int N> G void narrow_soft(Trace x,const Constants* c,int l,double* scores,Mail* m){
    int j=threadIdx.x,t=blockIdx.x%T,head=l*32+blockIdx.x/T;
    auto a=scores+blockIdx.x*T;
    constexpr int R=T/N;
    I top=INT64_MIN;
    I obs[R];
    #pragma unroll
    for(int i=0;i<R;i++){
        int k=i*N+j;
        obs[i]=k<=t?I(a[k]):INT64_MIN;
        top=max(top,obs[i]);
    }
    top=maxblock(top);
    int d[R];
    #pragma unroll
    for(int i=0;i<R;i++){
        int k=i*N+j;
        U diff=U(top)-U(obs[i]);
        if(k<=t&&diff>=GAP)bad(&m->err,16);
        d[i]=k<=t?int(min(U(GAP),diff)):GAP;
    }
    auto lut=reinterpret_cast<const W*>(c->mass);
    int lo=-1,hi=17230;
    {
        int at=0,w=total_at<N>(lut,d,0);
        if(w<=MASS)hi=0;else lo=0;
        #pragma unroll 1
        for(int r=0;r<4&&lo+1<hi;r++){
            int step=__float2int_rn(1912.f*__logf(float(max(1,w))/MASS));
            at=max(lo+1,min(hi-1,at+step));
            w=total_at<N>(lut,d,at);
            if(w>MASS)lo=at;else hi=at;
        }
    }
    int s=tighten<N>(lut,d,MASS,lo,hi);
    int total=0,prev=0;
    #pragma unroll
    for(int i=0;i<R;i++){
        int g=d[i]+s;
        total+=lut[min(g,32768)];
        prev+=g?lut[min(g-1,32768)]:MASS+1;
        if(i*N+j<=t&&g>=GAP)bad(&m->err,16);
    }
    total=reduce_sum<N>(total);prev=reduce_sum<N>(prev);
    if(top+s<INT32_MIN||top+s>INT32_MAX||total>MASS||prev<=MASS||prev-MASS-1>=BASE)
        bad(&m->err,14);
    Row row{int(top+s),total,prev};
    if(!j){
        x.rows[head*T+t]=row;
        int dst=idx(t,head);
        U32 shift=U32(row.shift)^(1u<<31);
        x.set(ATT,dst,W(shift));x.set(ATT+3,dst,W(shift>>16));
        x.set(ATT+6,dst,W(MASS-row.total));x.set(ATT+9,dst,W(row.prev-MASS-1));
    }
    #pragma unroll
    for(int i=0;i<R;i++){
        int k=i*N+j,g=d[i]+s;
        a[k]=k<=t?double(lut[min(g,32768)]+(k==t?MASS-total:0)):0.;
        x.put_gap(head,t,k,k<=t?g:0);
    }
}
G void transpose_heads(const double* v,double* y){
    for(int i=gid();i<T*4096;i+=stride()){
        int t=i/4096,h=i%4096/128;
        y[i]=v[(h*T+t)*128+i%128];
    }
}
G void guard_down(const double* v,const int* maxima,B* redo){
    int t=blockIdx.x;
    double acc=0;
    for(int j=threadIdx.x;j<F;j+=256)acc+=fabs(v[t*F+j])*maxima[j];
    __shared__ double w[256];
    w[threadIdx.x]=acc;
    __syncthreads();
    for(int d=128;d;d>>=1){
        if(threadIdx.x<d)w[threadIdx.x]+=w[threadIdx.x+d];
        __syncthreads();
    }
    if(!threadIdx.x)redo[t]=w[0]>=0x1p53;
}
// F4470–F4474 bound every partial sum in a passing row. Recompute
// only flagged rows over integers using the signed model envelope.
G void update(I* state,const double* y,const S* down,const double* v,const B* redo){
    for(int i=gid();i<T*H;i+=stride()){
        I inc;
        if(!redo)inc=I(y[i])*64;
        else if(!redo[i/H])inc=I(y[i]);
        else{
            inc=0;
            for(int j=0;j<F;j++)inc+=I(down[tile(j,i%H)])*I(v[i/H*F+j]);
        }
        state[i]+=inc;
    }
}
G void readout_input(Shape h,Trace x,Model m,double* v){
    for(int i=gid();i<T*H;i+=stride()){
        int t=i/H,c=i%H;
        v[i]=double(I(x.height(72,idx(t,c)))*m.c->gain[c]);
    }
}
D I floor_div(I a,I b){return a>=0?a/b:-1-((-1-a)/b);}
G void leaders(Shape h,Trace x,const double* scores,const double* y,double* q,Mail* m){
    int t=blockIdx.x,j=threadIdx.x;
    auto a=scores+t*PAD;
    I largest=INT64_MIN,smallest=INT64_MIN;
    for(int i=j;i<V;i+=K){largest=max(largest,I(a[i]));smallest=max(smallest,-I(a[i]));}
    largest=maxblock(largest);smallest=-maxblock(smallest);
    I above=INT64_MAX,greedy=0,cut=0;
    for(int k=0;k<h.keep;k++){
        I best=INT64_MIN;
        for(int i=j;i<V;i+=K){
            I z=(I(a[i])+UNIT/2)>>22;
            I key=z*PAD-i;
            if(key<above)best=max(best,key);
        }
        above=maxblock(best);
        int id=int((-above%PAD+PAD)%PAD);
        I raw=I(a[id]),logit=(raw+UNIT/2)>>22;
        cut=logit*UNIT-UNIT/2-1;
        if(!k)greedy=cut;
        if(!j)x.top[t*20+k]={raw,id,int(logit)};
    }
    if(t<h.first()||t>=h.t){
        for(int i=j;i<H;i+=K)q[t*H+i]=0;
        return;
    }
    I mag=0;
    for(int i=j;i<H;i+=K){I z=I(y[t*H+i]);mag+=z*z;}
    mag=all(mag);
    I step=max(I(1),(greedy-smallest)/(I(RAD)*8192)+1);
    step=max(step,(largest-cut)/(I(RAD-2*26*6575-2)*8192)+1);
    step=max(step,rootfloor(mag)/(I(32767-26)*8192)+1);
    if(step>256){bad(&m->err,17);step=256;}
    I s=step*8192,err=0,norm=0;
    for(int i=j;i<H;i+=K){
        I z=I(y[t*H+i]),u=rd(z,s);
        q[t*H+i]=double(u);
        x.set(COARSE,idx(t,i),W(u+32768));
        norm+=u*u;err+=(z-u*s)*(z-u*s);
    }
    norm=all(norm);err=all(err);
    if(!j){
        int e=err?int(rootfloor(err-1)/s+1):0;
        if(e>26||norm>sq(min(I(32767),I(4294967295LL-517540608LL)/s)))bad(&m->err,18);
        x.screen[t]={cut,err,int(norm),int(step),e,0};
    }
}
G void gaps(Shape h,Trace x,Model m,const double* dots,B* flag,Mail* mail){
    int t=blockIdx.x;
    if(t<h.first()||t>=h.t)return;
    Screen sc=x.screen[t];
    I z=floor_div(sc.cut,I(sc.step)*8192),count=0;
    for(int id=threadIdx.x;id<PAD;id+=K){
        I d=id<V?z-I(sc.e)*m.c->radius[id]-I(dots[t*PAD+id]):0;
        if(d < -RAD||d>=RAD)bad(&mail->err,19);
        count+=d<0;
        flag[t*PAD+id]=d<0;
        x.set_wide(OUT,idx(t,id),int(d+(d<0?RAD:0)));
    }
    count=all(count);
    if(!threadIdx.x)x.screen[t].count=int(count);
}
G void prefix(Shape h,Trace x,Mail* mail){
    if(threadIdx.x)return;
    U32 cursor=0;
    for(int t=0;t<T;t++){
        x.offset[t]=cursor;
        if(t>=h.first()&&t<h.t)cursor+=x.screen[t].count;
    }
    x.offset[T]=cursor;
    if(cursor>EDGE)bad(&mail->err,20);
}
G void list_edges(Shape h,Trace x,const double* scores,const B* flag){
    int t=blockIdx.x;
    if(t<h.first()||t>=h.t||x.offset[T]>EDGE)return;
    using Scan=cub::BlockScan<int,K>;
    __shared__ typename Scan::TempStorage tmp;
    int first=x.offset[t];
    for(int id=threadIdx.x;id<PAD;id+=K){
        int take=flag[t*PAD+id],p,n;
        Scan(tmp).ExclusiveSum(take,p,n);
        if(take)x.edges[first+p]={t,id,I(scores[t*PAD+id])};
        first+=n;
        __syncthreads();
    }
}
// Exact 2 by 2 matrix of byte projections. F5531-F5534.
struct Left {int8_t* rows{};int* sum{};};
struct Product {
    Left a,x;
    int* d;
    int rows;
    const S* base;
    const Dir* dir;
    D I read(int t,int j)const {
        int i=2*t*rows+j,step=2*T*rows;
        I z=I(d[i])+256*I(d[i+rows]+d[i+step])+65536*I(d[i+step+rows])
            +128*I(a.sum[j]+x.sum[t]-128*H);
        #pragma unroll
        for(int k=0;k<2;k++){
            int e=dir[t].edit[k];
            if(e)z+=I(base[tile(j,abs(e)-1)])*(e<0?-65536:65536);
        }
        return z;
    }
};
template<bool Weight> G void bytes_to_rows(Left dst,int rows,const S* w,const W* x){
    int j=blockIdx.x;
    I sum=0;
    #pragma unroll
    for(int k=threadIdx.x;k<H;k+=256){
        int v=Weight?int(w[tile(j,k)]):int(S(x[(k/K)*M+j*K+k%K]));
        sum+=v;
        dst.rows[j*H+k]=int8_t((v&255)-128);
        dst.rows[(rows+j)*H+k]=int8_t(v>>8);
    }
    sum=all(sum);
    if(!threadIdx.x)dst.sum[j]=int(sum);
}
constexpr int QROWS=6144,FROWS=2*F;
// The edit equals ±65536, so the update can be added directly to the
// high product. Use the complete direction, including any signed carry.
G void edit_product(Model m,int l,int* z,const double* hv){
    int id=blockIdx.x;
    auto e=m.c->edits[id];
    U start=size_t(MD+l*STRIP+UM)*TILE;
    if(e.pos<start||e.pos>=start+U(F)*H)return;
    int i=int(e.pos-start),part=i/TILE;
    int j=F+part/5*K+i/K%K,c=part%5*K+i%K;
    for(int t=threadIdx.x;t<T;t+=blockDim.x)
        atomicAdd(z+2*FROWS*(T+t)+FROWS+j,(e.delta/65536)*int(hv[t*H+c]));
}
inline void gemm8(const Blas& b,int rows,int cols,int k,const int8_t* a,const int8_t* x,int* z){
    const int one=1,zero=0;
    Blas::test(cublasGemmEx(b.handle,CUBLAS_OP_T,CUBLAS_OP_N,rows,cols,k,
        &one,a,CUDA_R_8I,k,x,CUDA_R_8I,k,&zero,z,CUDA_R_32I,rows,
        CUBLAS_COMPUTE_32I,CUBLAS_GEMM_DEFAULT));
}
inline Product words(Program& p,const Blas& gemm,const double* hv,int l,bool ff){
    int rows=ff?FROWS:QROWS,sid=2*l+int(ff);
    const S* base=p.model.w+size_t(MD+l*STRIP+(ff?GM:0))*TILE;
    Left a{p.a.get<int8_t>(2*rows*H),p.a.get<int>(rows)};
    bytes_to_rows<true><<<rows,256,0,p.s>>>(a,rows,base,nullptr);
    Left x{p.a.get<int8_t>(2*T*H),p.a.get<int>(T)};
    bytes_to_rows<false><<<T,256,0,p.s>>>(x,T,nullptr,p.x.word_lo+5*sid*M);
    int* z=p.a.get<int>(4*rows*T);
    gemm8(gemm,2*rows,2*T,H,a.rows,x.rows,z);
    if(ff&&l>=34)edit_product<<<54,256,0,p.s>>>(p.model,l,z,hv);
    return {a,x,z,rows,base,p.x.dirs+sid*T};
}
G void word_qkv(Trace x,int l,Product y,Mail* m){
    for(int i=gid();i<T*QROWS;i+=stride()){
        int t=i/QROWS,col=i%QROWS,k=idx(t,col);
        I raw=y.read(t,col),z=(raw+32768)>>16;
        if(z < -32768||z>=32768)bad(&m->err,13);
        x.set(Y+12*l,k,W(z+32768));
        x.set(REM+12*l,k,W(raw+32768));
    }
}
G void word_activate(Trace x,Model m,int l,Product gu,double* v){
    for(int i=gid();i<F*T;i+=stride()){
        int t=i/F,col=i%F,at=l*19*M+idx(t,col);
        I g=gu.read(t,col),u=gu.read(t,F+col);
        x.gate[at]=int(g);x.up[at]=int(u);
        v[i]=double(I(m.activation(int(g)))*u);
    }
}
G void clear_lo(W* lo){
    for(int i=gid();i<(1<<30);i+=stride())lo[i]=0x8000u;
}
inline void infer(Program& p,const Blas& gemm,I* audit=nullptr){
    auto h=p.h;auto s=p.s;auto x=p.x;auto model=p.model;auto m=p.mail;
    Scope frame(p.a);
    clear_lo<<<32768,256,0,s>>>(x.word_lo);
    GPU(cudaMemsetAsync(x.word_hi,0,size_t(1)<<31,s));
    GPU(cudaMemsetAsync(x.high,0,size_t(WORDS-WIDE)*M,s));
    GPU(cudaMemsetAsync(x.screen,0,sizeof(Screen)*T,s));
    GPU(cudaMemsetAsync(x.gap+A*M/2,0,A*M/8,s));
    auto state=p.a.get<I>(H*T);
    auto hv=p.a.get<double>(H*T);
    embed<<<blocks(T*H),256,0,s>>>(h,model,p.request,state,m);
    direction<true><<<T,K,0,s>>>(0,x,state,hv,m);
    {
        Scope tmp(p.a);
        auto w=p.a.get<double>(F*H);
        auto y=p.a.get<double>(4096*T);
        auto q=p.a.get<double>(4096*T*3);
        auto att=p.a.get<double>(32*T*T);
        auto maxima=p.a.get<int>(F);
        auto redo=p.a.get<B>(T);
        for(int l=0;l<L;l++){
            auto base=model.w+size_t(MD+STRIP*l)*TILE;
            {
                Scope part(p.a);
                auto d=words(p,gemm,hv,l,false);
                word_qkv<<<blocks(12*M),256,0,s>>>(x,l,d,m);
            }
            rotate<<<40*T,128,0,s>>>(x,model,l,m);
            unpack_qkv<<<blocks(T*4096),256,0,s>>>(x,model,l,q,q+T*4096,q+2*T*4096);
            gemm.product(32,T,T,128,true,q+T*4096,q,att);
            narrow_soft<128><<<32*T,128,0,s>>>(x,model.c,l,att,m);
            gemm.product(32,128,T,T,false,q+2*T*4096,att,y);
            transpose_heads<<<blocks(T*4096),256,0,s>>>(y,q);
            expand_weights<<<blocks(4096*H),256,0,s>>>(base+OM*TILE,w,4096,nullptr);
            gemm.product(1,H,T,4096,false,w,q,y);
            update<<<blocks(T*H),256,0,s>>>(state,y,nullptr,nullptr,nullptr);
            direction<true><<<T,K,0,s>>>(2*l+1,x,state,hv,m);
            {
                Scope part(p.a);
                auto d=words(p,gemm,hv,l,true);
                word_activate<<<blocks(T*F),256,0,s>>>(x,model,l,d,q);
            }
            expand_weights<<<blocks(F*H),256,0,s>>>(base+DM*TILE,w,F,maxima);
            guard_down<<<T,256,0,s>>>(q,maxima,redo);
            gemm.product(1,H,T,F,false,w,q,y);
            update<<<blocks(T*H),256,0,s>>>(state,y,base+DM*TILE,q,redo);
            if(audit)GPU(cudaMemcpyAsync(audit+size_t(l)*H*T,state,size_t(T)*H*8,cudaMemcpyDeviceToDevice,s));
            direction<true><<<T,K,0,s>>>(2*l+2,x,state,hv,m);
        }
    }
    bank_indices<<<1,256,0,s>>>(x,m);
    bank_pack<<<4096,K,0,s>>>(x);
    constexpr int VCHUNK=75;
    auto w=p.a.get<double>(size_t(VCHUNK)*K*H);
    auto logits=p.a.get<double>(PAD*T);
    auto dots=p.a.get<double>(PAD*T);
    auto coarse=p.a.get<double>(T*H);
    auto flag=p.a.get<B>(T*PAD);
    readout_input<<<blocks(T*H),256,0,s>>>(h,x,model,hv);
    for(int t0=0;t0<EMB;t0+=VCHUNK){
        int rows=min(VCHUNK,EMB-t0)*K;
        expand_weights<<<blocks(size_t(rows)*H),256,0,s>>>(model.w+size_t(t0)*5*TILE,w,rows,nullptr);
        gemm.product_ldc(rows,T,H,w,hv,logits+t0*K,PAD);
    }
    leaders<<<T,K,0,s>>>(h,x,logits,hv,coarse,m);
    for(int t0=0;t0<EMB;t0+=VCHUNK){
        int rows=min(VCHUNK,EMB-t0)*K;
        expand_weights<<<blocks(size_t(rows)*H),256,0,s>>>(model.w+size_t(t0)*5*TILE,w,rows,nullptr);
        gemm.product_ldc(rows,T,H,w,coarse,dots+t0*K,PAD);
    }
    gaps<<<T,K,0,s>>>(h,x,model,dots,flag,m);
    prefix<<<1,32,0,s>>>(h,x,m);
    list_edges<<<T,K,0,s>>>(h,x,logits,flag);
    GPU(cudaGetLastError());
}
} // namespace q4
