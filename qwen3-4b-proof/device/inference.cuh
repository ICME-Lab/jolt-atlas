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
G void restore_up(Model m,int l,double* mat){
    int j=threadIdx.x;
    if(j>=54)return;
    auto e=m.c->edits[j];
    U start=size_t(MD+l*STRIP+UM)*TILE;
    if(e.pos<start||e.pos>=start+U(F)*H)return;
    int i=int(e.pos-start),part=i/TILE;
    mat[(F+part/5*K+i/K%K)*H+part%5*K+i%K]+=e.delta;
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
G void qkv(Trace x,int l,const double* y,Mail* m){
    for(int i=gid();i<12*M;i+=stride()){
        int t=i/(12*K),col=i%(12*K),k=idx(t,col);
        I raw=I(y[i]),z=(raw+32768)>>16;
        if(z < -32768 || z>=32768)bad(&m->err,13);
        *x.at(Y+12*l,k)=W(z+32768);
        *x.at(REM+12*l,k)=W(raw+32768);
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
    *x.at(ROT+10*l,k)=W(o+32768);
    *x.at(AUX+10*l,k)=W(u);
    *x.at(LOW+10*l,k)=W(low);
    if(!j){
        W words[15];
        head_words(head,norm,words,1);
        int col=idx(t,l*40+h);
        #pragma unroll
        for(int a=0;a<15;a++)*x.at(a<12?HEAD+3*a:RHEAD+3*(a-12),col)=words[a];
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
G void soft(Trace x,const Constants* c,int l,double* scores,Mail* m){
    int j=threadIdx.x,t=blockIdx.x%T,head=l*32+blockIdx.x/T;
    double* a=scores+blockIdx.x*T;
    I obs[4];
    #pragma unroll
    for(int i=0;i<4;i++){int k=i*256+j;obs[i]=k<=t?I(a[k]):-(I(1)<<46);}
    Row row;
    shift_row(c,obs,t,row,m);
    if(!j){
        x.rows[head*T+t]=row;
        int dst=idx(t,head);
        U32 shift=U32(row.shift)^(1u<<31);
        *x.at(ATT,dst)=W(shift);*x.at(ATT+3,dst)=W(shift>>16);
        *x.at(ATT+6,dst)=W(MASS-row.total);*x.at(ATT+9,dst)=W(row.prev-MASS-1);
    }
    #pragma unroll
    for(int i=0;i<4;i++){
        int k=i*256+j;
        I g=row.shift-obs[i];
        if(k<=t&&(g<0||g>=GAP)){bad(&m->err,16);g=0;}
        a[k]=k<=t?double(mass(c,g)+(k==t?MASS-row.total:0)):0.;
        x.gap[(head*T+t)*T+k]=k<=t?int(g):0;
    }
}
G void transpose_heads(const double* v,double* y){
    for(int i=gid();i<T*4096;i+=stride()){
        int t=i/4096,h=i%4096/128;
        y[i]=v[(h*T+t)*128+i%128];
    }
}
G void activate(Trace x,Model m,int l,const double* gu,double* v){
    for(int i=gid();i<F*T;i+=stride()){
        int t=i/F,col=i%F,at=l*19*M+idx(t,col);
        int g=int(gu[t*2*F+col]),u=int(gu[t*2*F+F+col]);
        x.gate[at]=g;x.up[at]=u;
        v[i]=double(I(m.activation(g))*u);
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
        *x.at(COARSE,idx(t,i))=W(u+32768);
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
inline void infer(Program& p,const Blas& gemm,I* audit=nullptr){
    auto h=p.h;auto s=p.s;auto x=p.x;auto model=p.model;auto m=p.mail;
    Scope frame(p.a);
    GPU(cudaMemsetAsync(x.word,0,size_t(WORDS)*M*2,s));
    GPU(cudaMemsetAsync(x.high,0,size_t(WORDS-WIDE)*M,s));
    GPU(cudaMemsetAsync(x.screen,0,sizeof(Screen)*T,s));
    auto state=p.a.get<I>(H*T);
    auto hv=p.a.get<double>(H*T);
    embed<<<blocks(T*H),256,0,s>>>(h,model,p.request,state,m);
    direction<true><<<T,K,0,s>>>(0,x,state,hv,m);
    {
        Scope tmp(p.a);
        auto w=p.a.get<double>(2*F*H);
        auto y=p.a.get<double>(2*F*T);
        auto q=p.a.get<double>(4096*T*3);
        auto att=p.a.get<double>(32*T*T);
        auto maxima=p.a.get<int>(F);
        auto redo=p.a.get<B>(T);
        for(int l=0;l<L;l++){
            auto base=model.w+size_t(MD+STRIP*l)*TILE;
            expand_weights<<<blocks(6144*H),256,0,s>>>(base,w,6144,nullptr);
            gemm.product(1,6144,T,H,true,w,hv,y);
            qkv<<<blocks(12*M),256,0,s>>>(x,l,y,m);
            rotate<<<40*T,128,0,s>>>(x,model,l,m);
            unpack_qkv<<<blocks(T*4096),256,0,s>>>(x,model,l,q,q+T*4096,q+2*T*4096);
            gemm.product(32,T,T,128,true,q+T*4096,q,att);
            soft<<<32*T,256,0,s>>>(x,model.c,l,att,m);
            gemm.product(32,128,T,T,false,q+2*T*4096,att,y);
            transpose_heads<<<blocks(T*4096),256,0,s>>>(y,q);
            expand_weights<<<blocks(4096*H),256,0,s>>>(base+OM*TILE,w,4096,nullptr);
            gemm.product(1,H,T,4096,false,w,q,y);
            update<<<blocks(T*H),256,0,s>>>(state,y,nullptr,nullptr,nullptr);
            direction<true><<<T,K,0,s>>>(2*l+1,x,state,hv,m);
            expand_weights<<<blocks(2*F*H),256,0,s>>>(base+GM*TILE,w,2*F,nullptr);
            if(l>=34)restore_up<<<1,64,0,s>>>(model,l,w);
            gemm.product(1,2*F,T,H,true,w,hv,y);
            activate<<<blocks(T*F),256,0,s>>>(x,model,l,y,q);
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
    auto w=p.a.get<double>(PAD*H);
    auto logits=p.a.get<double>(PAD*T);
    auto dots=p.a.get<double>(PAD*T);
    auto coarse=p.a.get<double>(T*H);
    auto flag=p.a.get<B>(T*PAD);
    expand_weights<<<blocks(PAD*H),256,0,s>>>(model.w,w,PAD,nullptr);
    readout_input<<<blocks(T*H),256,0,s>>>(h,x,model,hv);
    gemm.product(1,PAD,T,H,true,w,hv,logits);
    leaders<<<T,K,0,s>>>(h,x,logits,hv,coarse,m);
    gemm.product(1,PAD,T,H,true,w,coarse,dots);
    gaps<<<T,K,0,s>>>(h,x,model,dots,flag,m);
    prefix<<<1,32,0,s>>>(h,x,m);
    list_edges<<<T,K,0,s>>>(h,x,logits,flag);
    GPU(cudaGetLastError());
}
} // namespace q4
