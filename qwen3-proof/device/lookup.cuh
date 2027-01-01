#pragma once
#include "advice.cuh"
#include "sumcheck.cuh"

namespace q3 {
// DeviceBins.lean proves that each atomic operation consumes exactly
// one modulus of potential. A correction can overflow a second time.
using Word = unsigned long long;
struct Bins {
    Word* data;
    bool single;
    D void update(int i,U v)const{
        if(single){
            auto p=data+i;
            while(v){
                U before=atomicAdd(p,Word(v));
                v=before+v<before?59:0;
            }
        }else{
            atomicAdd(data+2*i,Word(U32(v)));
            atomicAdd(data+2*i+1,Word(v>>32));
        }
    }
    D U value(int i)const{
        if(single){
            U v=data[i];
            return v>=modulus?v-modulus:v;
        }
        U lo=data[2*i],hi=data[2*i+1],sum=lo+(hi<<32);
        return reduce({sum,(hi>>32)+(sum<lo)});
    }
    D void put(int i,E v)const{update(2*i,v.c0);update(2*i+1,v.c1);}
    D E at(int i)const{return {value(2*i),value(2*i+1)};}
};
inline Bins empty(Program& p,int n,bool single){
    size_t count=n*(single?2:4);
    Word* a=p.a.get<Word>(count);
    GPU(cudaMemsetAsync(a,0,count*sizeof(Word),p.s));
    return {a,single};
}
G void combine_rows(Trace x,Model m,const E* tags,Bins target){
    int n=*x.nedge;
    for(int j=gid();j<n*K;j+=stride()){
        auto e=x.edges[j/K];
        target.put(e.t*K+j%K,times(tags[j/K],m.w[e.id*K+j%K]));
    }
}
G void raw_pairs(Shape h,Trace x,Bins source,E* out,int n){
    for(int i=gid();i<K*n;i+=stride()){
        int t=i%n,k=t*K+i/n;
        out[2*i]=t<h.r?source.at(k):E{};
        out[2*i+1]=t<h.r?num(x.raw[k]):E{};
    }
}
G void combine_ids(Trace x,Bins ids,const E* tags,const E* time){
    for(int j=gid();j<*x.nedge;j+=stride()){
        auto e=x.edges[j];
        ids.put(e.id,time[e.t]*tags[j]);
    }
}
G void raw_terms(Shape h,Trace x,const E* time,Bins ids,const E* merge,E* beta,E* col){
    for(int i=gid();i<EMB*K;i+=stride())beta[i]=*merge*ids.at(i);
    int j=gid()/32;
    if(j>=K)return;
    E v{};
    for(int t=lane();t<h.r;t+=32)addto(v,times(time[t],x.raw[t*K+j]));
    v=warp(v);
    if(!lane())col[j]=v;
}
struct Exact { E *beta,*col; };
inline Exact exact(Program& p,bool single){
    Exact e{p.a.get<E>(EMB*K),p.a.get<E>(K)};
    Scope tmp(p.a);
    auto h=p.h;int n=ceil2(h.r);
    auto tags=p.draw(EDGE);
    auto table=p.a.get<E>(2*n*K);
    {
        Scope local(p.a);
        Bins target=empty(p,h.r*K,single);
        combine_rows<<<4096,256,0,p.s>>>(p.x,p.model,tags,target);
        raw_pairs<<<blocks(n*K),256,0,p.s>>>(h,p.x,target,table,n);
    }
    auto last=batch<2>(p,table,K,bits(n),false);
    auto time=p.eq(last.point,bits(n));
    auto merge=p.draw();
    Bins ids=empty(p,EMB*K,single);
    combine_ids<<<blocks(EDGE),256,0,p.s>>>(p.x,ids,tags,time);
    raw_terms<<<blocks(EMB*K),256,0,p.s>>>(h,p.x,time,ids,merge,e.beta,e.col);
    return e;
}

struct Prescribed { E *tags,*col,*time; };
inline Prescribed prescribed(Program& p){
    return {p.draw(ST*p.h.t),p.h.vectors?p.draw(K):p.eq(p.draw(10),10),p.draw(p.h.r)};
}
D int ff_tile(int b){return EMB+21*(b/3)+b%3;}
D int out_tile(int b){return EMB+21*(b/2)+4+b%2;}
D E project(const double* w,int tile,int row,const E* c){
    auto a=w+tile*TILE+row*K;
    E v{};
    for(int j=lane();j<K;j+=32)addto(v,times(c[j],I(a[j])));
    return warp(v);
}
struct Test {
    E *p,*c,*stage,*masses,*down,*values,*z;
    D E ff(int b,int t)const{return p[t]*stage[b/3*2+2];}
    D E att(int head,int t)const{return p[t]*stage[head/16*2+1];}
    D E* tags(int head,int t)const{return masses+2*(t*A+head);}
    D E gate(Shape h,Trace x,int b,int t,int col)const{
        int j=b*K+col,i=b*h.m+t*K+col;
        E up=num(x.u0[i])+times(*z,x.u1[i]);
        return ONE+*z*ff(b,t)*up*(down[j]+*z*down[F*K+j]);
    }
    D E gap(Shape h,int head,int t,int k)const{
        auto q=tags(head,t);
        return ONE+*z*(att(head,t)*values[head*h.n+k]+q[0]+*z*q[1]);
    }
};
inline Test make_test(Program& p){
    auto h=p.h;
    E* time=h.vectors?p.draw(h.n):p.eq(p.draw(h.b),h.b,h.t);
    if(h.vectors&&h.t<h.n)GPU(cudaMemsetAsync(time+h.t,0,(h.n-h.t)*sizeof(E),p.s));
    return {time,h.vectors?p.draw(K):p.eq(p.draw(10),10),p.draw(ST),p.draw(A*h.t*2),
            p.a.get<E>((2*F+2*L)*K),p.a.get<E>(A*h.n),nullptr};
}
G void down_rows(Model m,Test a){
    for(int i=gid()/32;i<(2*F+2*L)*K;i+=stride()/32){
        int b=i/K;
        int tile=b<2*F?ff_tile(b%F)+15+3*(b/F):out_tile(b-2*F);
        E v=project(m.mat,tile,i%K,a.c);
        if(!lane())a.down[i]=v;
    }
}
G void out_values(Shape h,Trace x,Test a){
    for(int i=gid()/32;i<A*h.n;i+=stride()/32){
        int b=i/h.n,t=i%h.n;
        E v{};
        if(t<h.t){
            auto y=x.y+(4*(b/16)+3)*h.m+t*K+b%16/2*128;
            auto w=a.down+2*F*K+b*128;
            #pragma unroll
            for(int j=lane();j<128;j+=32)addto(v,times(w[j],y[j]));
            v=warp(v);
        }
        if(!lane())a.values[i]=v;
    }
}
// Only the four coefficients outside the readout degree are transmitted.
G void ff_other(E* out,Shape h,Trace x,const Constants* c,Test a){
    E y[4]{};
    for(int i=gid();i<F*h.m;i+=stride()){
        int b=i/h.m,t=i%h.m/K;
        if(t>=h.t)continue;
        auto f=c->label(x.gate[i]);
        I v=f.x,w=f.y,r=x.u0[i],s=x.u1[i];
        E u=a.ff(b,t),d=a.down[b*K+i%K],g=a.down[(F+b)*K+i%K];
        addto(y[0],num(v));
        addto(y[1],num(w)+u*times(d,r*v));
        addto(y[2],u*(times(d,s*w)+times(g,r*w+s*v)));
        addto(y[3],u*times(g,s*w));
    }
    sums(y,out+4*blockIdx.x);
}
G void att_other(E* out,Shape h,Trace x,const Constants* c,Test a){
    E y[4]{};
    for(int i=gid();i<A*h.n*h.n;i+=stride()){
        int k=i%h.n,t=i/h.n%h.n,b=i/h.n/h.n;
        if(t>=h.t||k>t)continue;
        int s=mass(c,x.gap[i]-1);
        if(s)addto(y[1],times(a.att(b,t)*a.values[b*h.n+k],s));
        if(!k){
            auto r=x.rows[b*h.t+t];auto tags=a.tags(b,t);
            addto(y[0],num(r.prev));addto(y[1],num(r.total)+times(tags[0],r.prev));
            addto(y[2],times(tags[1],r.total));
        }
    }
    sums(y,out+4*blockIdx.x);
}
inline void other(Program& p,Test& a){
    Scope tmp(p.a);
    auto h=p.h;auto s=p.s;
    down_rows<<<4096,256,0,s>>>(p.model,a);
    out_values<<<4096,256,0,s>>>(h,p.x,a);
    int g=blocks(F*h.m),b=blocks(A*h.n*h.n);
    auto part=p.a.get<E>(4*(g+b));
    ff_other<<<g,256,0,s>>>(part,h,p.x,p.model.c,a);
    att_other<<<b,256,0,s>>>(part+4*g,h,p.x,p.model.c,a);
    p.total<4>(p.emit(4),part,g+b);
    a.z=p.draw();
}
struct Alphabet {
    E* hist;
    D static int count(Shape h,Trace x){return GAP+2*h.core+*x.ntail;}
    D static int index(Shape h,Trace x,int g,unsigned* err){
        if(-h.core<=g && g<h.core)return GAP+h.core+g;
        int lo=0,hi=*x.ntail;
        while(lo<hi){
            int mid=(lo+hi)/2;
            if(x.tails[mid]<g)lo=mid+1;else hi=mid;
        }
        if(lo>=*x.ntail||x.tails[lo]!=g){bad(err,21);return 0;}
        return GAP+2*h.core+lo;
    }
    D static E label(Shape h,Trace x,const Constants* c,E z,int i,E& key){
        if(i<GAP){
            key=MARK+num(i);
            return num(mass(c,i-1))+times(z,c->mass[i]);
        }
        int j=i-GAP,g=j<2*h.core?j-h.core:x.tails[j-2*h.core];
        key=num(g);
        int2 v=c->label(g);
        return num(v.x)+times(z,v.y);
    }
};
G void ff_hist(Shape h,Trace x,Test a,Bins bin,Mail* m){
    for(int i=gid();i<F*h.m;i+=stride()){
        int b=i/h.m,t=i%h.m/K;
        if(t<h.t)bin.put(Alphabet::index(h,x,x.gate[i],&m->err),a.gate(h,x,b,t,i%K));
    }
}
G void att_hist(Shape h,Trace x,Test a,Bins bin){
    for(int i=gid();i<A*h.n*h.n;i+=stride()){
        int k=i%h.n,t=i/h.n%h.n,b=i/h.n/h.n;
        if(t<h.t&&k<=t)bin.put(x.gap[i],a.gap(h,b,t,k));
    }
}

constexpr int CELLS=DB*DICT;
G void pack_hist(Shape h,Trace x,Test a,const Constants* c,Bins bin,Alphabet d,void* raw,E* sums_out){
    E total{};
    for(int i=gid();i<CELLS;i+=stride()){
        E v=bin.at(i);
        d.hist[i]=v;
        if(i<Alphabet::count(h,x)){
            E key;
            addto(total,v*Alphabet::label(h,x,c,*a.z,i,key));
        }
        int start=(i/DICT)*8*DICT+i%DICT;
        #pragma unroll
        for(int j=0;j<8;j++)
            write_root_word(raw,h.narrow,start+j*DICT,int(W((j<4?v.c0:v.c1)>>(16*(j%4))))-32768);
    }
    total=all(total);
    if(!threadIdx.x)sums_out[blockIdx.x]=total;
}
inline Alphabet bind_table(Program& p,Test a,const device::Stack& late,bool single){
    Alphabet d{p.a.get<E>(CELLS)};
    Scope tmp(p.a);
    auto h=p.h;auto s=p.s;
    auto bin=empty(p,CELLS,single);
    ff_hist<<<blocks(F*h.m),256,0,s>>>(h,p.x,a,bin,p.mail);
    att_hist<<<blocks(A*h.n*h.n),256,0,s>>>(h,p.x,a,bin);
    int n=blocks(CELLS);
    auto sums_out=p.a.get<E>(n);
    pack_hist<<<n,256,0,s>>>(h,p.x,a,p.model.c,bin,d,late.source,sums_out);
    if(!h.narrow)GPU(cudaMemsetAsync(static_cast<U*>(late.source)+8*CELLS,0,((1<<26)-8*CELLS)*sizeof(U),s));
    late.commit(s);
    copy(p,p.emit(16),reinterpret_cast<const E*>(late.image.public_payload),16);
    p.total<1>(p.emit(),sums_out,n);
    return d;
}

enum Kind{Gate,Triangle,Diagonal};
struct Piece {
    Kind kind;
    int start,used,step,n;
    const E* point{};
    const E* g{};
    const E* w{};
    D bool slot(Shape h,int i,int& b,int& t,int& k)const{
        b=i/step;
        if(b>=used)return false;
        b+=start;
        i%=step;
        if(kind==Gate){t=i/K;k=i%K;}
        else if(kind==Diagonal){t=k=i;}
        else{
            t=i/h.n+h.n/2;k=i%h.n;
            if(k>t){t=h.n-1-t;k=h.n-1-k;}
        }
        return t<h.t;
    }
};
inline std::vector<Piece> pieces(Shape h){
    std::vector<Piece> v;
    for(Kind k:{Gate,Triangle,Diagonal}){
        int size=k==Gate?h.m:k==Triangle?h.n*h.n/2:h.n/2;
        int step=(1<<26)/size,limit=k==Gate?F:A;
        for(int start=0;start<limit;start+=step){
            int used=std::min(step,limit-start);
            v.push_back(Piece{k,start,used,size,ceil2(used)*size});
        }
    }
    return v;
}
G void occurrences(Shape h,Trace x,Test a,Piece piece,E* sites){
    for(int i=gid();i<piece.n;i+=stride()){
        E key{},v{};int b,t,k;
        if(piece.slot(h,i,b,t,k)){
            if(piece.kind==Gate){
                key=num(x.gate[b*h.m+t*K+k]);
                v=a.gate(h,x,b,t,k);
            }else{
                key=MARK+num(x.gap[(b*h.n+t)*h.n+k]);
                v=a.gap(h,b,t,k);
            }
        }
        sites[2*i]=key;sites[2*i+1]=v;
    }
}
G void fractions(E* out,int n,const E* sites,Poles z){
    E c=z.c();
    for(int i=gid();i<n;i+=stride()){
        E k=sites[2*i],w=sites[2*i+1];
        out[2*i]=(c-k)*w;
        out[2*i+1]=(*z.a-k)*(*z.b-k);
    }
}
inline void fraction(Program& p,Test a,Piece& x,Poles z){
    Scope tmp(p.a);
    int n=x.n,depth=bits(n);
    auto sites=p.a.get<E>(2*n),heap=p.a.get<E>(4*n);
    occurrences<<<blocks(n),256,0,p.s>>>(p.h,p.x,a,x,sites);
    fractions<<<blocks(n),256,0,p.s>>>(heap+2*n,n,sites,z);
    auto r=descend<2>(p,heap,depth);
    auto tag=p.draw();
    x.point=descend_layer<1>(p,heap,r,depth,tag,false,sites,z);
}
G void table_pairs(E* v,Shape h,Trace x,const Constants* c,Test a,Alphabet d,Poles z,
                      const E* eta,Mail* m){
    for(int i=gid();i<CELLS;i+=stride()){
        E b{};
        if(i<Alphabet::count(h,x)){
            E key;
            b=Alphabet::label(h,x,c,*a.z,i,key);
            auto den=(*z.a-key)*(*z.b-key);
            addto(b,*eta*(z.c()-key)*reciprocal(den,&m->err));
        }
        v[2*i]=d.hist[i];v[2*i+1]=b;
    }
}
G void signed_values(E* y,const void* data,bool narrow,const E* eq,int n,int groups){
    int b=blockIdx.x/groups,i=blockIdx.x%groups;
    E s{};
    for(int j=i*blockDim.x+threadIdx.x;j<n;j+=blockDim.x*groups){
        int k=b*n+j;
        if(narrow)addto(s,times(eq[j],static_cast<const S*>(data)[k]));
        else{
            U v=static_cast<const U*>(data)[k];
            addto(s,times(eq[j],v>modulus/2?I(v-modulus):I(v)));
        }
    }
    s=all(s);
    if(!threadIdx.x)y[blockIdx.x]=s;
}
G void reduce_values(E* y,const E* src,int n){
    E v{};
    for(int i=threadIdx.x;i<n;i+=blockDim.x)addto(v,src[blockIdx.x*n+i]);
    v=all(v);
    if(!threadIdx.x)y[blockIdx.x]=v;
}
inline void signed_eval(Program& p,const void* data,int cols,int depth,const E* point,E* out){
    Scope tmp(p.a);
    int groups=128;
    auto weights=p.eq(point,depth);
    auto partial=p.a.get<E>(cols*groups);
    signed_values<<<cols*groups,256,0,p.s>>>(partial,data,p.h.narrow,weights,1<<depth,groups);
    reduce_values<<<cols,256,0,p.s>>>(out,partial,groups);
}
inline Query dictionary_end(Program& p,Test a,Alphabet d,Poles z,const device::Stack& late){
    Scope tmp(p.a);
    auto pairs=p.a.get<E>(2*CELLS);
    auto eta=p.draw();
    table_pairs<<<blocks(CELLS),256,0,p.s>>>(pairs,p.h,p.x,p.model.c,a,d,z,eta,p.mail);
    auto last=batch<2>(p,pairs,DB,BITS);
    auto y=p.emit(8*DB);
    signed_eval(p,late.source,8*DB,BITS,last.point,y);
    return {last.point,y};
}
} // namespace q3
