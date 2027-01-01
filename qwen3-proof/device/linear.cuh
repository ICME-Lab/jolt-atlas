#pragma once
#include "moments.cuh"

namespace q3 {
constexpr int COARSE=4*L,RAW=COARSE+EMB,GATES=RAW+EMB,INPUT=GATES+2*F,VALUE=INPUT+EMB;
constexpr int TERMS=VALUE+2*L, READS=TERMS+F;
struct Projection {E *tags,*mix,*row,*col;};
D int read_id(int term){
    if(term<GATES)return term;
    if(term<INPUT)return term+(term-GATES)/2;
    return term+F;
}
D int tile_of(int term){
    if(term<COARSE)return EMB+21*(term/4)+term%4;
    if(term<GATES)return (term-COARSE)%EMB;
    if(term<INPUT)return ff_tile((term-GATES)/2)+(term%2?9:6);
    if(term<VALUE)return term-INPUT;
    return out_tile(term-VALUE);
}
G void inputs(Shape h,Test a,Coeff o,const unsigned* ids,Bins dst){
    for(int t=gid();t<h.t;t+=stride()){
        unsigned id=ids[t];
        if(id<V)dst.put(id,times(*o.eta*a.stage[0]*a.p[t],-(1<<24)));
    }
}
// Fold each model read over its time axis before either matrix sumcheck.
// Value reads have no matrix on the left and reuse the output projection.
G void read_vectors(Shape h,Trace x,Ranges r,Exact e,Test a,Coeff o,E* coords,E* value){
    for(int i=gid();i<TERMS*K;i+=stride()){
        int term=i/K,j=i%K;
        int rid=read_id(term);
        E acc{};
        if(term<COARSE){
            auto u=r.time+(229+2*term)*h.n;
            for(int t=0;t<h.t;t++)addto(acc,times(u[t],x.logical(2*(term/4),t*K+j,h.m)));
        }else if(term<RAW){
            auto u=r.time+(OUT+term-COARSE)*h.n;
            for(int t=0;t<h.r;t++)addto(acc,times(u[t],x.coarse[t*K+j]));
        }else if(term<GATES){
            acc=e.col[j];
        }else if(term<INPUT){
            int k=term-GATES;
            auto u=o.time(h,k);
            for(int t=0;t<h.t;t++)addto(acc,times(u[t],x.logical(2*(k/6)+1,t*K+j,h.m)));
            if(k%2)coords[(rid+1)*K+j]=a.c[j];
        }else{
            acc=a.c[j];
            if(term>=VALUE){
                int b=term-VALUE,head=b*8+j/128;
                int col=head%16/2*128+j%128;
                E s{};
                for(int t=0;t<h.t;t++)addto(s,times(o.value[head*h.n+t],x.y[
                    (b/2*4+3)*h.m+t*K+col]));
                value[b*K+j]=s;
            }
        }
        coords[rid*K+j]=acc;
    }
}
G void read_rows(Model m,Ranges r,Exact e,Test a,Coeff o,Bins ids,
                 const E* coords,const E* value,E* table,E* partial){
    E share{};
    for(int i=gid()/32;i<TERMS*K;i+=stride()/32){
        int term=i/K,j=i%K,tile=tile_of(term);
        int rid=read_id(term);
        E u,v=ONE,b;
        if(term<VALUE)u=project(m.mat,tile,j,coords+rid*K);
        if(term<COARSE)b=r.channel[(229+2*term)/r.group*K+j];
        else if(term<RAW)b=neg(r.channel[(OUT+term-COARSE)/r.group*K+j]);
        else if(term<GATES)b=e.beta[(term-RAW)*K+j];
        else if(term<INPUT){
            int k=term-GATES;
            b=o.gate_beta[k*K+j];
            if(k%2){
                addto(u,*a.z*project(m.mat,tile+3,j,coords+rid*K));
                v=a.down[k/2*K+j]+*a.z*a.down[(F+k/2)*K+j];
            }
        }else if(term<VALUE)b=ids.at((term-INPUT)*K+j);
        else{
            u=value[(term-VALUE)*K+j];
            v=a.down[(2*F+term-VALUE)*K+j];
            b=ONE;
        }
        if(!lane()){
            table[3*i]=u;table[3*i+1]=v;table[3*i+2]=b;
            addto(share,u*v*b);
        }
    }
    share=all(share);
    if(!threadIdx.x)partial[blockIdx.x]=share;
}
G void physical(Model m,const E* r,E* reduced){
    for(int j=gid();j<M*K;j+=stride()){
        auto w=m.w+j/K*TILE+j%K;
        E v{};
        #pragma unroll 4
        for(int i=0;i<K;i++)addto(v,times(r[i],w[i*K]));
        reduced[j]=v;
    }
}
D E adjusted(Model m,const E* reduced,const E* r,int tile,int j){
    E v=reduced[tile*K+j];
    #pragma unroll
    for(int i=0;i<3;i++){
        auto e=m.c->edits[i];
        if(e.index/TILE==unsigned(tile)&&e.index%K==unsigned(j))
            addto(v,times(r[e.index/K%K],e.delta));
    }
    return v;
}
G void read_columns(Model m,Test a,const E* coords,const E* reduced,Projection q,E* table){
    for(int i=gid();i<READS*K;i+=stride()){
        int rid=i/K,j=i%K,t=rid-GATES;
        int term=t<0?rid:t<3*F?GATES+2*(t/3)+int(t%3>0):rid-F;
        bool mixed=t>=0&&t<3*F&&t%3;
        bool right=(mixed&&t%3==2)||term>=VALUE;
        int tile=tile_of(term)+(mixed&&right?6:0);
        E v=adjusted(m,reduced,q.row,tile,j);
        if(mixed)addto(v,*a.z*adjusted(m,reduced,q.row,tile+3,j));
        table[3*i]=v;
        table[3*i+1]=coords[i];
        table[3*i+2]=times(q.tags[2*term+int(right)],1<<m.c->shift(tile,j));
    }
}
G void matrix_eval(E* out,const E* w,const E* q){
    E v{};
    for(int j=threadIdx.x;j<K;j+=blockDim.x)addto(v,w[blockIdx.x*K+j]*q[j]);
    v=all(v);
    if(!threadIdx.x)out[blockIdx.x]=v;
}
G void concatenate(E* point,const E* col,const E* row){
    int i=threadIdx.x;
    if(i<20)point[i]=i<10?col[i]:row[i-10];
}
inline Projection matrix(Program& p,Ranges r,Exact e,Test a,Coeff o,bool single,Query& query){
    auto h=p.h;auto s=p.s;
    auto row=p.a.get<E>(K),col=p.a.get<E>(K),point=p.grab(20);
    Scope tmp(p.a);
    Projection q{nullptr,nullptr,row,col};
    auto ids=empty(p,EMB*K,single);
    inputs<<<blocks(h.t),256,0,s>>>(h,a,o,p.request+6,ids);
    auto coords=p.a.get<E>(READS*K),value=p.a.get<E>(2*L*K);
    auto table=p.a.get<E>(3*READS*K),sums=p.a.get<E>(8192);
    read_vectors<<<blocks(TERMS*K),256,0,s>>>(h,p.x,r,e,a,o,coords,value);
    read_rows<<<8192,256,0,s>>>(p.model,r,e,a,o,ids,coords,value,table,sums);
    p.total<1>(p.emit(),sums,8192);
    auto rows=batch<3>(p,table,TERMS,10);
    expand_eq<<<4,256,0,s>>>(row,rows.point,10,K);
    q.tags=p.draw(TERMS*2);
    auto w=p.a.get<E>(M*K);
    physical<<<blocks(M*K),256,0,s>>>(p.model,row,w);
    read_columns<<<blocks(READS*K),256,0,s>>>(p.model,a,coords,w,q,table);
    auto cols=batch<3>(p,table,READS,10);
    expand_eq<<<4,256,0,s>>>(col,cols.point,10,K);
    auto y=p.emit(M);
    matrix_eval<<<M,256,0,s>>>(y,w,col);
    concatenate<<<1,32,0,s>>>(point,cols.point,rows.point);
    query={point,y};
    q.mix=p.draw(READS);
    GPU(cudaGetLastError());
    return q;
}

struct Forms {
    Ranges r;
    Exact e;
    Prescribed fixed;
    Test a;
    Coeff o;
    Moments m;
    Projection q;
};
G void normal_times(Shape h,Forms f,E* v){
    for(int i=gid();i<ST*h.n;i+=stride()){
        int s=i/h.n,t=i%h.n;
        E z{};
        if(s%2==0 && s<ST-1){
            #pragma unroll
            for(int k=0;k<4;k++){
                int b=2*s+k;
                addto(z,f.q.mix[b]*f.r.time[(229+2*b)*h.n+t]);
            }
        }else if(s%2){
            #pragma unroll
            for(int k=0;k<6;k++){
                int b=6*(s/2)+k;
                addto(z,f.q.mix[read_id(GATES+b)]*f.o.time(h,b)[t]);
            }
        }
        v[i]=z;
    }
}
D E state_form(Shape h,Trace x,Forms f,const E* w,int id,int pos){
    int s=id%ST,t=pos/K,j=pos%K;
    auto r=f.r;auto a=f.a;auto m=f.m;
    int i=s*h.t+t;
    auto& d=x.dirs[i];
    E step=*f.o.eta*(a.stage[s]-(s+1<ST?a.stage[s+1]:E{}))*a.p[t]*a.c[j];
    E moment=m.time[t]*m.channels[j];
    E v=moment*m.tags[2*s+1];
    if(id<ST){
        E y=r.coeff(4*s,pos,h)+times(step,d.d)+moment*m.tags[2*s]+v*m.dirs[2*i]
             +w[s*h.n+t]*f.q.col[j];
        if(s==ST-1&&t>=h.t-h.r)addto(y,f.fixed.time[t-h.t+h.r]*f.fixed.col[j]);
        return y;
    }
    E z=step+v*m.dirs[2*i+1];
    if(id<2*ST)return r.coeff(4*s+1,pos,h)+r.coeff(4*s+2,pos,h)+times(z,d.c);
    return r.coeff(4*s+3,pos,h)+z;
}
D E qkv_form(Shape h,const Constants* c,Forms f,int b,int pos){
    int l=b/4,j=pos%K,t=pos/K,head=j/128;
    E y=f.r.coeff(228+2*b,pos,h)-times(f.r.coeff(229+2*b,pos,h),UNIT);
    if(b%4==3){
        int target=2*l+head/4;
        E v{};
        for(int u=0;u<2;u++){
            int src=head%4*2+u;
            addto(v,f.o.value[(target*8+src)*h.n+t]*f.q.row[src*128+j%128]);
        }
        return y+v*f.q.tags[2*(VALUE+target)];
    }
    int g=3*l+b%4,id=g+ST;
    auto m=f.m;
    E test=m.tags[2*id]+m.tags[2*id+1]*m.heads[g*8*h.t+pos/128];
    addto(y,test*m.time[t]*m.channels[j]);
    auto ph=c->phases+128*t+j%64;
    int gain=c->heads[(l*2+(b%4==2))*128+j%128];
    for(int word=455+5*g;word<457+5*g;word++){
        E z=times(f.r.coeff(word,pos,h),ph[0])
            +times(f.r.coeff(word,pos^64,h),j&64?-ph[64]:ph[64]);
        addto(y,times(z,gain));
    }
    return y;
}
D E rotation_form(Shape h,Trace x,Forms f,int id,int pos){
    int b=id>=HIGH?id-HIGH:id-ROT,w=452+5*b,j=pos%K,t=pos/K;
    auto head=x.heads[b*8*h.t+pos/128];
    auto r=f.r;auto m=f.m;
    E a=r.coeff(w+3,pos,h)+r.coeff(w+4,pos,h);
    if(id>=HIGH)return r.coeff(w+1,pos,h)+r.coeff(w+2,pos,h)-times(a,head.stride);
    E y=r.coeff(w,pos,h)-times(a,head.d);
    if(b%3<2)return y+m.tags[2*(HEADS+2*(b/3)+b%3)]*m.time[t]*m.channels[j];
    int k=(16*(b/3)+2*(j/128))*h.n+t;
    return y+(m.keys[k]+m.keys[k+h.n])*m.local[j%128];
}
G void trace_coefficients(Shape h,Trace x,Forms f,const Constants* c,const E* w,E* table){
    for(int i=gid();i<PLANES*h.m;i+=stride()){
        int id=i/h.m,pos=i%h.m;
        E y{};
        if(pos<h.t*K)
            y=id<Y?state_form(h,x,f,w,id,pos):id<ROT?qkv_form(h,c,f,id-Y,pos):
                                                             rotation_form(h,x,f,id,pos);
        table[trace_slot(h,i)]=y;
    }
}
// F4000-F4007. A direction row has 1024 channels. The three output
// planes share two tests, each with a single time coefficient.
struct StateRow { E step,scaled,energy,tail; };
G void prepare_states(Shape h,Trace x,Forms f,StateRow* rows){
    for(int i=gid();i<ST*h.t;i+=stride()){
        int s=i/h.t,t=i%h.t;
        auto a=f.a;auto m=f.m;
        E step=*f.o.eta*(a.stage[s]-(s+1<ST?a.stage[s+1]:E{}))*a.p[t];
        E p=m.tags[2*s],q=m.tags[2*s+1];
        rows[i]={step,times(step,x.dirs[i].d),
            m.time[t]*(p+q*m.dirs[2*i]),m.time[t]*q*m.dirs[2*i+1]};
    }
}
G void state_columns(Shape h,Trace x,Forms f,const E* w,const StateRow* rows,E* out){
    for(int i=gid();i<ST*h.m;i+=stride()){
        int s=i/h.m,t=i%h.m/K,j=i%K;
        E value{},high{},low{};
        if(t<h.t){
            int b=s*h.t+t;
            StateRow z=rows[b];
            E a=f.a.c[j],m=f.m.channels[j],u=z.step*a+z.tail*m;
            E channel=f.r.channel[4*s/f.r.group*K+j];
            auto r=f.r.time+4*s*h.n+t;
            value=r[0]*channel+z.scaled*a+z.energy*m+w[s*h.n+t]*f.q.col[j];
            if(s==ST-1&&t>=h.t-h.r)addto(value,f.fixed.time[t-h.t+h.r]*f.fixed.col[j]);
            high=(r[h.n]+r[2*h.n])*channel+times(u,x.dirs[b].c);
            low=r[3*h.n]*channel+u;
        }
        out[trace_slot(h,i)]=value;
        out[trace_slot(h,i+ST*h.m)]=high;
        out[trace_slot(h,i+2*ST*h.m)]=low;
    }
}
// Head rows serve 128 channels. The value projection instead stores the
// two weights of the query heads sharing one value head.
struct ProjectionRow { E range,test,turn,low,high,extra; };
G void prepare_projections(Shape h,Trace x,Forms f,ProjectionRow* rows){
    for(int i=gid();i<4*L*h.t*8;i+=stride()){
        int b=i/8/h.t,l=b/4,t=i/8%h.t,head=i%8;
        auto r=f.r.time+t;
        ProjectionRow a{};
        a.range=r[(228+2*b)*h.n]-times(r[(229+2*b)*h.n],UNIT);
        if(b%4==3){
            int target=2*l+head/4,k=target*8+2*(head%4);
            auto y=f.o.value+k*h.n+t;
            E tag=f.q.tags[2*(VALUE+target)];
            a.test=y[0]*tag;a.turn=y[h.n]*tag;
        }else{
            int g=3*l+b%4,w=452+5*g,k=(g*h.t+t)*8+head;
            auto m=f.m;auto d=x.heads[k];
            a.test=m.time[t]*(m.tags[2*(ST+g)]+m.tags[2*(ST+g)+1]*m.heads[k]);
            a.turn=r[(w+3)*h.n]+r[(w+4)*h.n];
            a.low=r[w*h.n]-times(a.turn,d.d);
            a.high=r[(w+1)*h.n]+r[(w+2)*h.n]-times(a.turn,d.stride);
            if(b%4<2)a.extra=m.tags[2*(HEADS+2*l+b%4)]*m.time[t];
            else{
                int id=(16*l+2*head)*h.n+t;
                a.extra=m.keys[id]+m.keys[id+h.n];
            }
        }
        rows[i]=a;
    }
}
G void projection_columns(Shape h,Forms f,const Constants* c,const ProjectionRow* rows,E* out){
    for(int i=gid();i<4*L*h.m;i+=stride()){
        int b=i/h.m,pos=i%h.m,t=pos/K,j=i%K,g=3*(b/4)+b%4;
        E y{},lo{},hi{};
        if(t<h.t){
            ProjectionRow a=rows[(b*h.t+t)*8+j/128];
            auto r=f.r;
            y=a.range*r.channel[(228+2*b)/r.group*K+j];
            if(b%4==3){
                int src=2*(j/128%4)*128+j%128;
                addto(y,a.test*f.q.row[src]+a.turn*f.q.row[src+128]);
            }else{
                int w=452+5*g,k=(w+3)/r.group;
                auto channel=r.channel+k*K;auto ph=c->phases+128*t+j%64;
                E z=channel[j];
                int gain=c->heads[(b/4*2+(b%4==2))*128+j%128];
                E turn=times(z,ph[0])+times(channel[j^64],j&64?-ph[64]:ph[64]);
                addto(y,a.test*f.m.channels[j]+times(a.turn*turn,gain));
                lo=a.low*z+a.extra*(b%4<2?f.m.channels[j]:f.m.local[j%128]);
                hi=a.high*z;
                // Only groups 37 and 63 can cross, and the two inner
                // words always share a channel even at a crossing.
                if(w/r.group!=k)
                    addto(lo,r.time[w*h.n+t]*(r.channel[w/r.group*K+j]-z));
                if((w+1)/r.group!=k)
                    addto(hi,(r.time[(w+1)*h.n+t]+r.time[(w+2)*h.n+t])*
                        (r.channel[(w+1)/r.group*K+j]-z));
            }
        }
        out[trace_slot(h,Y*h.m+i)]=y;
        if(b%4!=3){
            out[trace_slot(h,(ROT+g)*h.m+pos)]=lo;
            out[trace_slot(h,(HIGH+g)*h.m+pos)]=hi;
        }
    }
}
G void jumps(Shape h,Trace x,Prescribed f,E* v){
    int i=blockIdx.x,j=threadIdx.x;
    auto& d=x.dirs[i];
    if(j>=d.nj)return;
    int k=i/h.t*h.m+i%h.t*K+d.j[j];
    E z=times(f.tags[i],2*d.v[j]);
    addto(v[trace_slot(h,k)],times(z,d.d-d.a));
    addto(v[trace_slot(h,ST*h.m+k)],times(z,d.c));
    addto(v[trace_slot(h,2*ST*h.m+k)],z);
}
inline Query finish_trace(Program& p,Forms f,const device::Stack& trace){
    Scope tmp(p.a);
    auto h=p.h;auto s=p.s;
    auto point=p.coins+p.nc;
    auto table=p.a.get<E>(size_t(PLANES)*h.m);
    {
        Scope first(p.a);
        auto w=p.a.get<E>(ST*h.n),coef=h.compact?table:p.a.get<E>(size_t(PLANES)*h.m);
        normal_times<<<blocks(ST*h.n),256,0,s>>>(h,f,w);
        if(std::getenv("Q3_DIRECT_FORMS"))
            trace_coefficients<<<blocks(PLANES*h.m),256,0,s>>>(h,p.x,f,p.model.c,w,coef);
        else{
            need(h.m==h.n*K && h.n<=1024 && f.r.group%128==0,"range grouping");
            auto d=p.a.get<StateRow>(ST*h.t);
            auto a=p.a.get<ProjectionRow>(4*L*8*h.t);
            prepare_states<<<blocks(ST*h.t),256,0,s>>>(h,p.x,f,d);
            state_columns<<<blocks(ST*h.m),256,0,s>>>(h,p.x,f,w,d,coef);
            prepare_projections<<<blocks(4*L*8*h.t),256,0,s>>>(h,p.x,f,a);
            projection_columns<<<blocks(4*L*h.m),256,0,s>>>(h,f,p.model.c,a,coef);
        }
        jumps<<<ST*h.t,64,0,s>>>(h,p.x,f.fixed,coef);
        if(!h.compact){
            int grid=blocks(PLANES*h.m/2);
            auto part=p.a.get<E>(2*grid);
            integer_start<false,false><<<grid,256,0,s>>>(h,p.x,coef,part,nullptr);
            p.total<2>(p.emit(2),part,grid);
            integer_start<false,true><<<grid,256,0,s>>>(h,p.x,coef,table,p.draw());
        }
    }
    if(h.compact)compact_product<false>(p,table);
    else batch<2>(p,table,PLANES,h.b+9);
    auto y=p.grab(PLANES);
    signed_eval(p,trace.source,PLANES,h.b+10,point,y);
    GPU(cudaGetLastError());
    return {point,y};
}
} // namespace q3
