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

// Exact multi-byte INT8 Tensor Core GEMM (full signed 8*P-bit x 8*Q-bit -> exact int64_t).
template<int B> constexpr I byte_bias(){
    I c=0,pw=1;
    for(int p=0;p<B-1;p++){c+=128*pw;pw*=256;}
    return c;
}
template<int P> D void split_signed(I v,int8_t* dst,int rows,int k,int r,int col){
    #pragma unroll
    for(int p=0;p<P-1;p++)
        dst[(size_t(p)*rows+r)*k+col]=int8_t(((v>>(8*p))&255)-128);
    dst[(size_t(P-1)*rows+r)*k+col]=int8_t(v>>(8*(P-1)));
}
inline void gemm8_batched(const Blas& b,int batch,int rows,int cols,int k,
                          const int8_t* a,long long sa,const int8_t* x,long long sx,
                          int* z,long long sz){
    const int one=1,zero=0;
    Blas::test(cublasGemmStridedBatchedEx(b.handle,CUBLAS_OP_T,CUBLAS_OP_N,rows,cols,k,
        &one,a,CUDA_R_8I,k,sa,x,CUDA_R_8I,k,sx,&zero,z,CUDA_R_32I,rows,sz,batch,
        CUBLAS_COMPUTE_32I,CUBLAS_GEMM_DEFAULT));
}
// Pack Q[32][2*T][128] and K[8][2*T][128] (GQA 4:1 shared KV heads) into 2-byte INT8 planes for QK^T.
G void pack_k_bytes(Trace x,int l,int8_t* kb,I* ksum){
    int row=blockIdx.x,kh=row/T,t=row%T,j=threadIdx.x;
    I kv=x.read(ROT+10*l+8,idx(t,kh*128+j));
    split_signed<2>(kv,kb+size_t(kh)*2*T*128,T,128,t,j);
    I ks=all(kv);
    if(!j)ksum[row]=ks;
}
G void pack_q_bytes(Trace x,int l,int8_t* qb,I* qsum){
    int row=blockIdx.x,h=row/T,t=row%T,j=threadIdx.x;
    I qv=x.read(ROT+10*l,idx(t,h*128+j));
    split_signed<2>(qv,qb+size_t(h)*2*T*128,T,128,t,j);
    I qs=all(qv);
    if(!j)qsum[row]=qs;
}
// Recombine batched QK^T [32][T][T] into int64_t att scores (lower causal triangle s <= t only).
G void recombine_qk(const int* z,const I* ksum,const I* qsum,I* att){
    constexpr Z C2=byte_bias<2>();
    for(size_t i=gid();i<size_t(32)*T*T;i+=stride()){
        int h=int(i/(T*T)),rem=int(i%(T*T)),t=rem/T,s=rem%T;
        if(s>t)continue;
        int kh=h>>2;
        const int* zb=z+size_t(h)*(2*T)*(2*T);
        Z acc=Z(zb[size_t(t)*(2*T)+s])
            +Z(256)*(Z(zb[size_t(t)*(2*T)+T+s])+Z(zb[size_t(T+t)*(2*T)+s]))
            +Z(65536)*Z(zb[size_t(T+t)*(2*T)+T+s])
            +C2*(Z(ksum[kh*T+s])+Z(qsum[h*T+t])-Z(128)*C2);
        att[i]=I(acc);
    }
}
// Pack V transposed [8][3*128][T] via coalesced 32x32 shared-memory tile (8 KV heads, no 4x duplication).
G void pack_v_tiled(Trace x,Model m,int l,int8_t* vb,I* vsum){
    __shared__ int sh[32][33];
    int kh=blockIdx.x/4,j0=(blockIdx.x%4)*32,s0=blockIdx.y*32;
    int tx=threadIdx.x,ty=threadIdx.y;
    int scale=1<<m.c->exp[l][40+kh];
    #pragma unroll
    for(int i=0;i<32;i+=8)
        sh[ty+i][tx]=x.read(Y+12*l+10,idx(s0+ty+i,kh*128+j0+tx));
    __syncthreads();
    int8_t* dst=vb+size_t(kh)*3*128*T;
    #pragma unroll
    for(int i=0;i<32;i+=8){
        int j=j0+ty+i;
        I v=I(sh[tx][ty+i])*scale;
        dst[size_t(j)*T+(s0+tx)]=int8_t((v&255)-128);
        dst[(size_t(128)+j)*T+(s0+tx)]=int8_t(((v>>8)&255)-128);
        dst[(size_t(256)+j)*T+(s0+tx)]=int8_t(v>>16);
        I sm=warp(v);
        if(!tx)atomicAdd(reinterpret_cast<unsigned long long*>(vsum+kh*128+j),
                         static_cast<unsigned long long>(sm));
    }
}
G void pack_att_bytes(const I* att,int8_t* ab,I* asum){
    int row=blockIdx.x,h=row/T,t=row%T;
    const I* src=att+size_t(row)*T;
    I sum=0;
    for(int s=threadIdx.x;s<T;s+=256){
        I v=src[s];
        sum+=v;
        split_signed<2>(v,ab+size_t(h)*2*T*T,T,T,t,s);
    }
    sum=all(sum);
    if(!threadIdx.x)asum[row]=sum;
}
// Recombine V*att [32][128][T] directly into transposed q_o[T][4096] (int64_t).
G void recombine_vatt_transpose(const int* z,const I* vsum,const I* asum,I* qo){
    constexpr Z C3=byte_bias<3>(),C2=byte_bias<2>();
    for(int i=gid();i<T*4096;i+=stride()){
        int t=i/4096,h=(i%4096)/128,j=i%128;
        const int* zb=z+size_t(h)*(3*128)*(2*T);
        Z lo=Z(zb[size_t(t)*(3*128)+j])+Z(256)*Z(zb[size_t(t)*(3*128)+128+j])
            +Z(65536)*Z(zb[size_t(t)*(3*128)+256+j]);
        Z hi=Z(zb[size_t(T+t)*(3*128)+j])+Z(256)*Z(zb[size_t(T+t)*(3*128)+128+j])
            +Z(65536)*Z(zb[size_t(T+t)*(3*128)+256+j]);
        Z acc=lo+Z(256)*hi+C2*Z(vsum[(h>>2)*128+j])+C3*Z(asum[h*T+t])-Z(T)*C3*C2;
        qo[i]=I(acc);
    }
}
// Pack tiled int16 weights W[rows, H] transposed into [2*H, rows] via coalesced 32x32 shared-memory tile.
G void pack_weight_trans_tiled(const S* w,int rows,int8_t* ab,I* asum){
    __shared__ S sh[32][33];
    int col0=blockIdx.x*32,r0=blockIdx.y*32;
    int tx=threadIdx.x,ty=threadIdx.y;
    const S* wt=w+size_t((r0/K)*5+col0/K)*TILE+(r0%K)*K+(col0%K);
    #pragma unroll
    for(int i=0;i<32;i+=8)sh[ty+i][tx]=wt[(ty+i)*K+tx];
    __syncthreads();
    #pragma unroll
    for(int i=0;i<32;i+=8){
        int c=col0+ty+i;
        I v=sh[tx][ty+i];
        ab[size_t(c)*rows+(r0+tx)]=int8_t((v&255)-128);
        ab[(size_t(H)+c)*rows+(r0+tx)]=int8_t(v>>8);
        I sm=warp(v);
        if(!tx)atomicAdd(reinterpret_cast<unsigned long long*>(asum+c),
                         static_cast<unsigned long long>(sm));
    }
}
// Pack tiled int16 weights W[rows, H] non-transposed into [2*rows, H] (for readout: A[r, c] = w[tile(r, c)]).
G void pack_weight_rows_bytes(const S* w,int rows,int8_t* ab,I* asum){
    int r=blockIdx.x;
    I sum=0;
    for(int c=threadIdx.x;c<H;c+=256){
        I v=w[tile(r,c)];
        sum+=v;
        split_signed<2>(v,ab,rows,H,r,c);
    }
    sum=all(sum);
    if(!threadIdx.x)asum[r]=sum;
}
// Pack activations X[T, K] (int64_t) into Q signed bytes; optionally flag redo[t] if any |v| >= 2^(8*Q-1).
template<int Q,bool Guard>
G void pack_act_bytes(const I* x,int k,int8_t* xb,I* xsum,B* redo){
    int t=blockIdx.x;
    const I* src=x+size_t(t)*k;
    constexpr I lim=I(1)<<(8*Q-1);
    I sum=0;
    int ov=0;
    for(int r=threadIdx.x;r<k;r+=256){
        I v=src[r];
        if constexpr(Guard){
            if(v<-lim||v>=lim){ov=1;v=0;}
        }
        sum+=v;
        split_signed<Q>(v,xb,T,k,t,r);
    }
    sum=all(sum);
    if constexpr(Guard)ov=__syncthreads_or(ov);
    if(!threadIdx.x){
        xsum[t]=sum;
        if constexpr(Guard)redo[t]=B(ov!=0);
    }
}
// Recombine O-proj (shift=64, no redo) or Down-proj (shift=1, optional redo fallback) directly into state[T][H].
template<int Q,int Scale,bool HasRedo>
G void recombine_state(const int* z,const I* asum,const I* xsum,int k,
                       I* state,const S* down,const I* q_act,const B* redo){
    constexpr Z C2=byte_bias<2>(),CQ=byte_bias<Q>();
    for(int i=gid();i<T*H;i+=stride()){
        int t=i/H,c=i%H;
        I inc;
        if constexpr(HasRedo){
            if(redo[t]){
                inc=0;
                for(int j=0;j<F;j++)inc+=I(down[tile(j,c)])*q_act[size_t(t)*F+j];
                state[i]+=inc;
                continue;
            }
        }
        Z acc=0,pw=1;
        #pragma unroll
        for(int q=0;q<Q;q++){
            size_t col=size_t(q)*T+t;
            Z z0=Z(z[col*(2*H)+c]),z1=Z(z[col*(2*H)+H+c]);
            acc+=pw*(z0+Z(256)*z1);
            pw<<=8;
        }
        acc+=CQ*Z(asum[c])+C2*Z(xsum[t])-Z(k)*C2*CQ;
        inc=I(acc)*Scale;
        state[i]+=inc;
    }
}
// Recombine readout chunk [rows, T] into dst[t*PAD + row_off + r] (int64_t).
template<int Q>
G void recombine_readout(const int* z,const I* asum,const I* xsum,int rows,int row_off,I* dst){
    constexpr Z C2=byte_bias<2>(),CQ=byte_bias<Q>();
    for(size_t i=gid();i<size_t(T)*rows;i+=stride()){
        int t=int(i/rows),r=int(i%rows);
        Z acc=0,pw=1;
        #pragma unroll
        for(int q=0;q<Q;q++){
            size_t col=size_t(q)*T+t;
            Z z0=Z(z[col*(2*rows)+r]),z1=Z(z[col*(2*rows)+rows+r]);
            acc+=pw*(z0+Z(256)*z1);
            pw<<=8;
        }
        acc+=CQ*Z(asum[r])+C2*Z(xsum[t])-Z(H)*C2*CQ;
        dst[size_t(t)*PAD+row_off+r]=I(acc);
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

template<int N> G void narrow_soft(Trace x,const Constants* c,int l,I* scores,Mail* m){
    int j=threadIdx.x,t=blockIdx.x%T,head=l*32+blockIdx.x/T;
    auto a=scores+blockIdx.x*T;
    constexpr int R=T/N;
    I top=INT64_MIN;
    I obs[R];
    #pragma unroll
    for(int i=0;i<R;i++){
        int k=i*N+j;
        obs[i]=k<=t?a[k]:INT64_MIN;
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
        a[k]=k<=t?I(lut[min(g,32768)]+(k==t?MASS-total:0)):0;
        x.put_gap(head,t,k,k<=t?g:0);
    }
}
G void readout_input(Shape h,Trace x,Model m,I* v){
    for(int i=gid();i<T*H;i+=stride()){
        int t=i/H,c=i%H;
        v[i]=I(x.height(72,idx(t,c)))*m.c->gain[c];
    }
}
D I floor_div(I a,I b){return a>=0?a/b:-1-((-1-a)/b);}
G void leaders(Shape h,Trace x,const I* scores,const I* y,I* q,Mail* m){
    int t=blockIdx.x,j=threadIdx.x;
    auto a=scores+size_t(t)*PAD;
    I largest=INT64_MIN,smallest=INT64_MIN;
    for(int i=j;i<V;i+=K){largest=max(largest,a[i]);smallest=max(smallest,-a[i]);}
    largest=maxblock(largest);smallest=-maxblock(smallest);
    I above=INT64_MAX,greedy=0,cut=0;
    for(int k=0;k<h.keep;k++){
        I best=INT64_MIN;
        for(int i=j;i<V;i+=K){
            I z=(a[i]+UNIT/2)>>22;
            I key=z*PAD-i;
            if(key<above)best=max(best,key);
        }
        above=maxblock(best);
        int id=int((-above%PAD+PAD)%PAD);
        I raw=a[id],logit=(raw+UNIT/2)>>22;
        cut=logit*UNIT-UNIT/2-1;
        if(!k)greedy=cut;
        if(!j)x.top[t*20+k]={raw,id,int(logit)};
    }
    if(t<h.first()||t>=h.t){
        for(int i=j;i<H;i+=K)q[t*H+i]=0;
        return;
    }
    I mag=0;
    for(int i=j;i<H;i+=K){I z=y[t*H+i];mag+=z*z;}
    mag=all(mag);
    I step=max(I(1),(greedy-smallest)/(I(RAD)*8192)+1);
    step=max(step,(largest-cut)/(I(RAD-2*26*6575-2)*8192)+1);
    step=max(step,rootfloor(mag)/(I(32767-26)*8192)+1);
    if(step>256){bad(&m->err,17);step=256;}
    I s=step*8192,err=0,norm=0;
    for(int i=j;i<H;i+=K){
        I z=y[t*H+i],u=rd(z,s);
        q[t*H+i]=u;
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
G void gaps(Shape h,Trace x,Model m,const I* dots,B* flag,Mail* mail){
    int t=blockIdx.x;
    if(t<h.first()||t>=h.t)return;
    Screen sc=x.screen[t];
    I z=floor_div(sc.cut,I(sc.step)*8192),count=0;
    for(int id=threadIdx.x;id<PAD;id+=K){
        I d=id<V?z-I(sc.e)*m.c->radius[id]-dots[size_t(t)*PAD+id]:0;
        if(d < -RAD||d>=RAD)bad(&mail->err,19);
        count+=d<0;
        flag[size_t(t)*PAD+id]=d<0;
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
G void list_edges(Shape h,Trace x,const I* scores,const B* flag){
    int t=blockIdx.x;
    if(t<h.first()||t>=h.t||x.offset[T]>EDGE)return;
    using Scan=cub::BlockScan<int,K>;
    __shared__ typename Scan::TempStorage tmp;
    int first=x.offset[t];
    for(int id=threadIdx.x;id<PAD;id+=K){
        int take=flag[size_t(t)*PAD+id],p,n;
        Scan(tmp).ExclusiveSum(take,p,n);
        if(take)x.edges[first+p]={t,id,scores[size_t(t)*PAD+id]};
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
G void word_activate(Trace x,Model m,int l,Product gu,I* v){
    for(int i=gid();i<F*T;i+=stride()){
        int t=i/F,col=i%F,at=l*19*M+idx(t,col);
        I g=gu.read(t,col),u=gu.read(t,F+col);
        x.gate[at]=int(g);x.up[at]=int(u);
        v[i]=I(m.activation(int(g)))*u;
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
        auto att=p.a.get<I>(size_t(32)*T*T);
        auto q_act=p.a.get<I>(size_t(F)*T);
        auto ab=p.a.get<int8_t>(size_t(2)*H*F);
        auto xb=p.a.get<int8_t>(size_t(32)*2*T*T);
        auto asum=p.a.get<I>(32*T);
        auto xsum=p.a.get<I>(32*T);
        auto zbuf=p.a.get<int>(size_t(32)*(2*T)*(2*T));
        auto redo=p.a.get<B>(T);
        for(int l=0;l<L;l++){
            auto base=model.w+size_t(MD+STRIP*l)*TILE;
            {
                Scope part(p.a);
                auto d=words(p,gemm,hv,l,false);
                word_qkv<<<blocks(12*M),256,0,s>>>(x,l,d,m);
            }
            rotate<<<40*T,128,0,s>>>(x,model,l,m);
            pack_k_bytes<<<8*T,128,0,s>>>(x,l,ab,asum);
            pack_q_bytes<<<32*T,128,0,s>>>(x,l,xb,xsum);
            gemm8_batched(gemm,8,2*T,8*T,128,ab,2*T*128,xb,8*T*128,zbuf,16*T*T);
            recombine_qk<<<32768,256,0,s>>>(zbuf,asum,xsum,att);
            narrow_soft<128><<<32*T,128,0,s>>>(x,model.c,l,att,m);
            GPU(cudaMemsetAsync(asum,0,size_t(8)*128*sizeof(I),s));
            pack_v_tiled<<<dim3(32,T/32),dim3(32,8),0,s>>>(x,model,l,ab,asum);
            pack_att_bytes<<<32*T,256,0,s>>>(att,xb,xsum);
            gemm8_batched(gemm,8,3*128,8*T,T,ab,3*128*T,xb,8*T*T,zbuf,3*128*8*T);
            recombine_vatt_transpose<<<blocks(T*4096),256,0,s>>>(zbuf,asum,xsum,q_act);
            GPU(cudaMemsetAsync(asum,0,size_t(H)*sizeof(I),s));
            pack_weight_trans_tiled<<<dim3(H/32,4096/32),dim3(32,8),0,s>>>(base+OM*TILE,4096,ab,asum);
            pack_act_bytes<5,false><<<T,256,0,s>>>(q_act,4096,xb,xsum,nullptr);
            gemm8(gemm,2*H,5*T,4096,ab,xb,zbuf);
            recombine_state<5,64,false><<<blocks(T*H),256,0,s>>>(zbuf,asum,xsum,4096,state,nullptr,nullptr,nullptr);
            direction<true><<<T,K,0,s>>>(2*l+1,x,state,hv,m);
            {
                Scope part(p.a);
                auto d=words(p,gemm,hv,l,true);
                word_activate<<<blocks(T*F),256,0,s>>>(x,model,l,d,q_act);
            }
            GPU(cudaMemsetAsync(asum,0,size_t(H)*sizeof(I),s));
            pack_weight_trans_tiled<<<dim3(H/32,F/32),dim3(32,8),0,s>>>(base+DM*TILE,F,ab,asum);
            pack_act_bytes<5,true><<<T,256,0,s>>>(q_act,F,xb,xsum,redo);
            gemm8(gemm,2*H,5*T,F,ab,xb,zbuf);
            recombine_state<5,1,true><<<blocks(T*H),256,0,s>>>(zbuf,asum,xsum,F,state,base+DM*TILE,q_act,redo);
            if(audit)GPU(cudaMemcpyAsync(audit+size_t(l)*H*T,state,size_t(T)*H*8,cudaMemcpyDeviceToDevice,s));
            direction<true><<<T,K,0,s>>>(2*l+2,x,state,hv,m);
        }
    }
    bank_indices<<<1,256,0,s>>>(x,m);
    bank_pack<<<4096,K,0,s>>>(x);
    constexpr int VCHUNK=32,VROWS=VCHUNK*K;
    auto logits=p.a.get<I>(size_t(PAD)*T);
    auto dots=p.a.get<I>(size_t(PAD)*T);
    auto hv_i=p.a.get<I>(T*H);
    auto coarse=p.a.get<I>(T*H);
    auto flag=p.a.get<B>(size_t(T)*PAD);
    auto ab=p.a.get<int8_t>(size_t(2)*VROWS*H);
    auto xb=p.a.get<int8_t>(size_t(4)*T*H);
    auto asum=p.a.get<I>(VROWS);
    auto xsum=p.a.get<I>(T);
    auto zbuf=p.a.get<int>(size_t(2)*VROWS*(4*T));
    readout_input<<<blocks(T*H),256,0,s>>>(h,x,model,hv_i);
    pack_act_bytes<4,false><<<T,256,0,s>>>(hv_i,H,xb,xsum,nullptr);
    for(int t0=0;t0<EMB;t0+=VCHUNK){
        int rows=min(VCHUNK,EMB-t0)*K;
        pack_weight_rows_bytes<<<rows,256,0,s>>>(model.w+size_t(t0)*5*TILE,rows,ab,asum);
        gemm8(gemm,2*rows,4*T,H,ab,xb,zbuf);
        recombine_readout<4><<<32768,256,0,s>>>(zbuf,asum,xsum,rows,t0*K,logits);
    }
    leaders<<<T,K,0,s>>>(h,x,logits,hv_i,coarse,m);
    pack_act_bytes<2,false><<<T,256,0,s>>>(coarse,H,xb,xsum,nullptr);
    for(int t0=0;t0<EMB;t0+=VCHUNK){
        int rows=min(VCHUNK,EMB-t0)*K;
        pack_weight_rows_bytes<<<rows,256,0,s>>>(model.w+size_t(t0)*5*TILE,rows,ab,asum);
        gemm8(gemm,2*rows,2*T,H,ab,xb,zbuf);
        recombine_readout<2><<<32768,256,0,s>>>(zbuf,asum,xsum,rows,t0*K,dots);
    }
    gaps<<<T,K,0,s>>>(h,x,model,dots,flag,m);
    prefix<<<1,32,0,s>>>(h,x,m);
    list_edges<<<T,K,0,s>>>(h,x,logits,flag);
    GPU(cudaGetLastError());
}
} // namespace q4
