#pragma once
#include "transcript.cuh"

namespace q3 {
constexpr I UNIT=65536, STEP=786432, MASS=4096;
constexpr Z EPS=Z(4295)<<46;
D I rd(I x,I d){ I y=x+d/2;return y>=0?y/d:-1-((-1-y)/d); }
D Z sq(I x){return Z(x)*x;}
D I rootfloor(Z x){
    I r=I(sqrt(double(x)));
    while(sq(r)>x)--r;
    while(sq(r+1)<=x)++r;
    return r;
}
D I maxw(I x){
    #pragma unroll
    for(int j=16;j;j>>=1)x=max(x,down(x,j));
    return x;
}
D I maxblock(I x){
    __shared__ I w[32];
    x=maxw(x);
    __syncthreads();
    if(!lane())w[threadIdx.x/32]=x;
    __syncthreads();
    if(threadIdx.x<32){
        I v=maxw(threadIdx.x<blockDim.x/32?w[lane()]:INT64_MIN);
        if(!threadIdx.x)w[0]=v;
    }
    __syncthreads();
    return w[0];
}
G void widen(Model m,double* dst,U* raw){
    for(int i=gid();i<(1<<30);i+=stride()){
        if(i<M*TILE){
            int val=m.w[i];
            if(raw)raw[i]=mod(val);
            int v=val*(1<<m.c->shift(i/TILE,i%K));
            #pragma unroll
            for(int j=0;j<3;j++)if(m.c->edits[j].index==unsigned(i))v+=m.c->edits[j].delta;
            dst[i]=double(v);
        }else if(raw)raw[i]=0;
    }
}
G void check_request(Shape h,const unsigned* input,Mail* m){
    int i=threadIdx.x;
    if(i==0 && (input[0]!=unsigned(h.t-h.r+1)||input[1]!=unsigned(h.r)||
      input[2]<input[1]||input[2]>K||input[3]!=(h.k==20)||
      (!input[3]&&(input[4]||input[5]))||((h.t&1)==0 && input[7+h.t])))bad(&m->err,1);
    for(;i<=h.t;i+=blockDim.x)if(input[6+i]>=V)bad(&m->err,1);
}
G void embed(Shape h,Model m,const unsigned* ids,I* state){
    for(int i=gid();i<h.m;i+=stride()){
        int j=i/K;
        unsigned id=j<h.t?ids[j]:0;
        state[i]=j<h.t && id<V?I(m.w[id*K+i%K])*(1<<24):0;
    }
}
struct Ladder {I d,a;int k,c;};
D Ladder ladder(I t){
    if(t<=UNIT)return {UNIT,0,0,0};
    int k=64-__clzll((t-1)>>16);
    I step=(I(1)<<k)-1,left=(UNIT<<k)/2;
    I first=(left-UNIT+step-1)/step+1;
    I c=max(first,(t-UNIT+step-1)/step),d=UNIT+step*c;
    return {d,c==first?left:d-step,k,int(c)};
}
G void direction(Shape h,int stage,Trace x,const I* state,double* hv,Mail* m){
    const int t=blockIdx.x,j=threadIdx.x,base=t*K;
    if(t>=h.t){
        #pragma unroll
        for(int l=0;l<4;l++)hv[base+l*256+j]=0;
        return;
    }
    I v[4];Z total=0;
    #pragma unroll
    for(int l=0;l<4;l++){
        I z=state[base+l*256+j];
        if(z<=-(I(1)<<55)||z>=(I(1)<<55)){bad(&m->err,2);z=0;}
        v[l]=z;total+=sq(z);
    }
    Z sum=EPS+all(total);
    const I radius=(stage&1)?8192:32768;
    const Z r2=sq(radius);
    auto& dir=x.dirs[stage*h.t+t];
    __shared__ Ladder plan;
    I q[4],norm=0,cross=0;
    Ladder p{};
    #pragma unroll 1
    for(int attempt=0;attempt<2;attempt++){
        if(!j){
            auto d=ladder(rootfloor((sum-1)/(r2+(attempt?0:256)))+1);
            if(d.d>=(I(1)<<40)){bad(&m->err,3);d={UNIT,0,0,0};}
            plan=d;
        }
        __syncthreads();
        p=plan;
        norm=cross=0;
        #pragma unroll
        for(int a=0;a<4;a++){
            I y=rd(v[a],p.d);
            if(y < -40000 || y>40000){bad(&m->err,4);y=0;}
            q[a]=y;
            norm+=y*y;cross+=y*(v[a]-p.d*y);
        }
        norm=all(norm);
        cross=all(cross);
        Z score=sq(p.d)*(Z(norm)-r2)+2*Z(p.d)*cross+EPS;
        if(score<=0)break;
        if(attempt && !j)bad(&m->err,5);
    }
    Z prev=2*Z(p.a)*(Z(p.d)*norm+cross)-sq(p.a)*(Z(norm)+r2)+EPS;
    int dif[4]{}; I improve=0;
    #pragma unroll
    for(int a=0;a<4;a++){
        int i=base+a*256+j;
        I y=q[a],w=v[a]-p.d*y+p.d/2;
        I u=p.c?min(w/p.c,(I(1)<<p.k)-1):0,lo=w-u*p.c;
        if(y<-32768||y>=32768||u<0||u>=1<<24||lo<0||lo>=UNIT||int(W(u))>=min(65536,1<<p.k))
            bad(&m->err,6);
        hv[i]=double(y);
        W* dst=x.word+4*stage*h.m+i;
        dst[0]=W(y+32768);dst[h.m]=W(u);
        dst[2*h.m]=W(W(u)+UNIT-min(65536,1<<p.k));dst[3*h.m]=W(lo);
        x.upper[stage*h.m+i]=B(u>>16);
        if(prev<=0 && p.a){
            int b=int(rd(v[a],p.a)-y);
            if(b < -2 || b>2)bad(&m->err,7);
            dif[a]=b;
            improve+=2*b*(v[a]-p.a*y)-p.a*b*b;
        }
    }
    if(!j){
        dir.d=p.d;dir.a=p.a;dir.c=p.c;dir.k=p.k;dir.norm=norm;dir.cross=cross;
        dir.nj=0;dir.imp=0;
        I cap=radius+16+(radius+16383)/16384;
        if(Z(norm)>sq(cap))bad(&m->err,8);
    }
    if(prev<=0){
        __shared__ int jump[K];
        for(int a=0;a<4;a++)jump[a*256+j]=dif[a];
        improve=all(improve);
        if(!j){
            int count=0;
            for(int col=0;col<K;col++)if(jump[col]){
                if(count<64){dir.j[count]=W(col);dir.v[count]=int8_t(jump[col]);}
                ++count;
            }
            if(count>64||prev+p.a*Z(improve)<=0)bad(&m->err,9);
            dir.nj=min(count,64);dir.imp=improve;
        }
    }
}
G void qkv(Shape h,Trace x,int l,const double* y,Mail* m){
    for(int k=gid();k<4*h.m;k+=stride()){
        int b=k/h.m,i=k%h.m;
        if(i>=h.t*K)continue;
        I raw=I(y[k]),v=(raw+32768)>>16;
        int z=4*l+b;
        if(v<=-(1<<21)||v>=(1<<21))bad(&m->err,10);
        x.y[z*h.m+i]=int(v);
        W* w=x.word+(228+z*2)*h.m+i;
        w[0]=W(v+32768);w[h.m]=W(raw+32768);
    }
}
D Head denominator(I norm,Mail* m){
    I z=rootfloor(32*Z(norm)+4295)*128;
    if(z<UNIT)return {norm,z,0,1};
    if(z>1+65535*32768LL){bad(&m->err,11);z=UNIT;}
    I q=max(I(1),(z-2)/(UNIT-1));
    for(int s=1;s<=8;s*=2)q|=q>>s;
    I c=(z-UNIT+q-1)/(2*q);
    return {norm,UNIT+(2*c+1)*q,int(2*c+1),int(q+1)};
}
G void rotate(Shape h,Trace x,Model model,int l,Mail* m){
    int b=blockIdx.x/(h.t*8),row=blockIdx.x%(h.t*8),t=row/8,j=threadIdx.x;
    int p=(3*l+b),off=row*128+j;
    auto y=x.y+(4*l+b)*h.m;
    I v=y[off];
    I norm=all(v*v);
    __shared__ Head head;
    if(!j)x.heads[p*h.t*8+row]=head=denominator(norm,m);
    __syncthreads();
    auto g=model.c->heads+128*(l*2+(b==2));
    auto phase=model.c->phases+128*t;
    I value=v*g[j]*phase[j%64]+I(y[off^64])*g[j^64]*phase[j%64+64]*(j<64?-1:1);
    I rot=rd(value,head.d);
    I r=value-rot*head.d+head.d/2;
    I up=head.stride?min(r/head.stride,I(head.upper-1)):0;
    I lo=r-up*head.stride;
    if(rot<-32768||rot>=32768||lo<0||lo>=min(UNIT,head.d))bad(&m->err,12);
    W* w=x.word+(452+5*p)*h.m+off;
    w[0]=W(rot+32768);w[h.m]=W(up);w[h.m*2]=W(up+UNIT-head.upper);
    w[h.m*3]=W(lo);w[h.m*4]=W(lo+UNIT-min(UNIT,head.d));
}
G void expand_attention(Shape h,Trace x,int l,double* q,double* key,double* v){
    for(int i=gid();i<2*h.m;i+=stride()){
        int j=i%128,t=i/128%h.n,f=i/(128*h.n);
        int col=t*K+(f/2)*128+j;
        q[i]=t<h.t?x.logical(ROT+3*l+f/8,t*K+f%8*128+j,h.m):0;
        key[i]=t<h.t?x.logical(ROT+3*l+2,col,h.m):0;
        v[i]=t<h.t?x.y[(l*4+3)*h.m+col]:0;
    }
}
D int mass(const Constants* c,I gap){
    return gap<0?4097:gap<GAP?c->mass[gap]:0;
}
G void soft(Shape h,Trace x,const Constants* c,int l,double* scores,Mail* m){
    int j=threadIdx.x,t=blockIdx.x%h.n,i=blockIdx.x/h.n;
    auto row=scores+blockIdx.x*h.n;
    if(t>=h.t){for(int k=j;k<h.n;k+=256)row[k]=0;return;}
    I obs[4],mx=INT64_MIN;
    #pragma unroll
    for(int a=0;a<4;a++){
        int k=j+256*a;
        obs[a]=k<=t?I(row[k]):-(I(1)<<46);
        mx=max(mx,obs[a]);
    }
    I top=maxblock(mx),lo=top-1,hi=top+32768;
    while(hi>lo+1){
        I mid=lo+(hi-lo)/2,w=0;
        #pragma unroll
        for(int a=0;a<4;a++)w+=mass(c,mid-obs[a]);
        w=all(w);
        if(w>MASS)lo=mid;else hi=mid;
    }
    I total=0,prev=0;
    for(int a=0;a<4;a++){total+=mass(c,hi-obs[a]);prev+=mass(c,lo-obs[a]);}
    total=all(total);
    prev=all(prev);
    int head=16*l+i;
    if(!j){
        if(hi<INT32_MIN||hi>INT32_MAX||total>MASS||prev<=MASS)bad(&m->err,14);
        x.rows[head*h.t+t]={int(hi),int(total),int(prev)};
    }
    for(int a=0;a<4;a++){
        int k=j+a*256;
        if(k<h.n)row[k]=k<=t?double(mass(c,hi-obs[a])+(k==t?MASS-total:0)):0.;
        if(k<=t){
            I gap=hi-obs[a];
            if(gap<0||gap>=GAP){bad(&m->err,15);gap=0;}
            x.gap[(head*h.n+t)*h.n+k]=int(gap);
        }
    }
}
G void unhead(Shape h,const double* a,double* b){
    for(int i=gid();i<2*h.m;i+=stride()){
        int half=i/h.m,t=i%h.m/K,j=i%K;
        b[i]=a[((half*8+j/128)*h.n+t)*128+j%128];
    }
}
G void activation(Shape h,Trace x,const Constants* c,int l,const double* g,double* split,Mail* m){
    for(int i=gid();i<3*h.m;i+=stride()){
        I r=I(g[i]),u=I(g[i+3*h.m]),v=I(g[i+6*h.m]);
        if(r<-(1<<30)||r>1<<30||u<INT32_MIN||u>INT32_MAX||v<INT32_MIN||v>INT32_MAX)
            bad(&m->err,16);
        int idx=l*3*h.m+i;
        x.gate[idx]=int(r);x.u0[idx]=int(u);x.u1[idx]=int(v);
        int2 f=c->label(int(r));
        I a=u*f.y+v*f.x,b=u*f.x;
        int off=(i/h.m)*2*h.m+i%h.m;
        split[off]=double(a>>22);split[off+h.m]=double(a&((1<<22)-1));
        split[off+6*h.m]=double(b>>22);split[off+7*h.m]=double(b&((1<<22)-1));
    }
}
template<int Count, bool Split> G void update(I* x,const double* y,int size){
    for(int i=gid();i<size;i+=stride()){
        I z=x[i];
        #pragma unroll
        for(int j=0;j<Count;j++){
            auto p=y+i+j*size*(1+Split);
            z+=Split?I(*p)*(1<<22)+I(p[size]):I(*p);
        }
        x[i]=z;
    }
}
constexpr int GRID=8192;
G void readout_input(Shape h,Trace x,const Constants* c,double* in){
    for(int i=gid();i<h.r*K;i+=stride()){
        int a=x.logical(ST-1,(h.t-h.r)*K+i,h.m)*int(c->gain[i%K]);
        x.raw[i]=a;
        in[i]=a;
    }
}
D I threshold(Shape h,const Top* top,int t){
    return I(top[(t+1)*h.k-1].rounded)*(1<<20)-(1<<19)-1;
}
// Only the short comparison vector uses this step. The exact leaders are
// already fixed. F3951-F3954 separate the cost estimate from the norm guard.
G void project_readout(Shape h,Trace x,Model model,const Top* top,const double* scores,
                       double* in,int* errors,I* limits,Mail* m){
    int t=blockIdx.x;
    I cut=threshold(h,top,t);
    __shared__ int hist[256],scale;
    if(h.grid){
        if(threadIdx.x<256)hist[threadIdx.x]=0;
        I norm=0;
        for(int j=threadIdx.x;j<K;j+=blockDim.x){
            I v=x.raw[t*K+j];norm+=v*v;
        }
        I total=all(norm);
        for(int id=threadIdx.x;id<V;id+=blockDim.x){
            I gap=cut-I(scores[(id/K)*h.m+t*K+id%K]);
            int a=gap>0?int((gap/GRID)/(65536+10*model.radius[id])):0;
            atomicAdd(hist+min(255,a),1);
        }
        __syncthreads();
        if(!threadIdx.x){
            int k=total?int(rootfloor(total-1)/(1008*GRID)+1):1;
            int tail=0;
            for(int j=255;j>=0;j--){
                tail+=hist[j];
                if(tail>256){k=max(k,j+1);break;}
            }
            if(k>256){bad(&m->err,18);k=256;}
            scale=k*GRID;
        }
    }else if(!threadIdx.x)scale=int(STEP);
    __syncthreads();
    I s=scale,sqerr=0,sqq=0;
    for(int j=threadIdx.x;j<K;j+=blockDim.x){
        int i=t*K+j;
        I a=x.raw[i],q=rd(a,s),d=a-q*s;
        x.coarse[i]=int(q);
        in[i]=double(q);
        sqerr+=d*d;sqq+=q*q;
    }
    I err=all(sqerr),normq=all(sqq);
    if(!threadIdx.x){
        int e=err?int(rootfloor(err-1)/s+1):0;
        if(normq>K*K||e>16)bad(&m->err,18);
        x.step[t]=int(s);
        errors[t]=e;
        limits[t]=cut>=0?cut/s:-1-((-1-cut)/s);
    }
}
G void leaders(Shape h,const double* scores,Top* top,Edge* edges,Mail* m){
    int t=blockIdx.x;
    I last=INT64_MAX;
    for(int j=0;j<h.k;j++){
        I best=INT64_MIN;
        for(int id=threadIdx.x;id<V;id+=blockDim.x){
            I s=I(scores[(id/K)*h.m+t*K+id%K]);
            I z=(s+(1<<19))>>20;
            I key=z*(1<<20)-id;
            if(key<last)best=max(best,key);
        }
        last=maxblock(best);
        if(!threadIdx.x){
            int id=int((-last)&((1<<20)-1));
            if(id>=V){bad(&m->err,17);id=0;}
            I s=I(scores[(id/K)*h.m+t*K+id%K]);
            top[t*h.k+j]={s,id,int((s+(1<<19))>>20)};
            edges[t*h.k+j]={t,id};
        }
    }
}
G void compare_vocab(Shape h,Trace x,Model m,const I* limits,const int* errors,const double* scores,int8_t* edit,Mail* out){
    for(int i=gid();i<EMB*h.m;i+=stride()){
        int id=(i/h.m)*K+i%K,t=i%h.m/K;
        if(id>=V||t>=h.r){edit[i]=0;continue;}
        I z=limits[t]-errors[t]*m.radius[id]-I(scores[i]);
        I d=z>>16;
        if(d<-128||d>127)bad(&out->err,18);
        edit[i]=int8_t(d); x.word[OUT*h.m+i]=W(z);
    }
}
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
inline void infer(Program& p,const Blas& gemm,Top* top,int8_t* edit,const double*& logits){
    Shape h=p.h;auto x=p.x;auto model=p.model;auto s=p.s;
    auto scores=p.a.get<double>(size_t(2)*EMB*h.m);
    logits=scores;
    Scope temp(p.a);
    I* state=p.a.get<I>(h.m);
    auto hv=p.a.get<double>(2*h.m);
    auto v=p.a.get<double>(12*h.m);
    auto in=p.a.get<double>(12*h.m);
    auto out=p.a.get<double>(12*h.m);
    auto mat=p.a.get<double>(16*h.n*h.n);
    auto errors=p.a.get<int>(h.r);
    auto limits=p.a.get<I>(h.r);
    GPU(cudaMemsetAsync(x.word,0,size_t(1024)*h.m*sizeof(W),s));
    GPU(cudaMemsetAsync(x.upper,0,size_t(ST)*h.m,s));
    GPU(cudaMemsetAsync(x.y,0,size_t(4*L)*h.m*sizeof(int),s));
    check_request<<<1,256,0,s>>>(h,p.request,p.mail);
    embed<<<blocks(h.m),256,0,s>>>(h,model,p.request+6,state);
    direction<<<h.n,256,0,s>>>(h,0,x,state,hv,p.mail);
    for(int l=0;l<L;l++){
        auto w=model.mat+size_t(EMB+21*l)*TILE;
        gemm.product(4,K,h.n,K,true,w,hv,v,true);
        qkv<<<blocks(4*h.m),256,0,s>>>(h,x,l,v,p.mail);
        rotate<<<24*h.t,128,0,s>>>(h,x,model,l,p.mail);
        expand_attention<<<blocks(2*h.m),256,0,s>>>(h,x,l,in,in+2*h.m,in+4*h.m);
        gemm.product(16,h.n,h.n,128,true,in+2*h.m,in,mat);
        soft<<<16*h.n,256,0,s>>>(h,x,model.c,l,mat,p.mail);
        gemm.product(16,128,h.n,h.n,false,in+4*h.m,mat,v);
        unhead<<<blocks(2*h.m),256,0,s>>>(h,v,in);
        gemm.product(2,K,h.n,K,false,w+4*TILE,in,out);
        update<2,false><<<blocks(h.m),256,0,s>>>(state,out,h.m);
        direction<<<h.n,256,0,s>>>(h,l*2+1,x,state,hv,p.mail);
        gemm.product(9,K,h.n,K,true,w+6*TILE,hv,v,true);
        activation<<<blocks(3*h.m),256,0,s>>>(h,x,model.c,l,v,in,p.mail);
        gemm.product(6,K,2*h.n,K,false,w+15*TILE,in,out);
        update<6,true><<<blocks(h.m),256,0,s>>>(state,out,h.m);
        direction<<<h.n,256,0,s>>>(h,l*2+2,x,state,hv,p.mail);
    }
    GPU(cudaMemsetAsync(hv,0,size_t(2)*h.m*sizeof(double),s));
    readout_input<<<blocks(h.r*K),256,0,s>>>(h,x,model.c,hv);
    gemm.product(EMB,K,h.n,K,true,model.mat,hv,scores,true);
    leaders<<<h.r,512,0,s>>>(h,scores,top,x.edges,p.mail);
    project_readout<<<h.r,512,0,s>>>(h,x,model,top,scores,hv+h.m,errors,limits,p.mail);
    auto coarse=scores+EMB*h.m;
    gemm.product(EMB,K,h.n,K,true,model.mat,hv+h.m,coarse,true);
    compare_vocab<<<blocks(EMB*h.m),256,0,s>>>(h,x,model,limits,errors,coarse,edit,p.mail);
    GPU(cudaGetLastError());
}
} // namespace q3
