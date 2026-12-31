#pragma once
#include "core.cuh"

namespace q3 {
// Keccak-f[1600] is shared with Akita. These application hashes use SHA3
// and SHAKE's XOR absorption, including the last short block.
constexpr U tag8(const char* s){
    U v=0;
    for(int i=0;i<8;i++)v|=U(B(s[i]))<<(8*i);
    return v;
}

template<int H> D U sponge(U header,const void* data,int count,unsigned suffix){
    const int l=lane();
    auto src=static_cast<const U*>(data);
    int stop=H+(count>>3),tail=count&7;
    U x=0;
    for(int i=0;i<=stop;i+=17){
        int j=i+l;
        U v=0;
        if(l<17){
            if(j<H)v=header;
            else if(j<stop)v=src[j-H];
            else if(j==stop){
                if(tail)v=src[j-H]&((U(1)<<(tail*8))-1);
                v|=U(suffix)<<(tail*8);
            }
            if(l==16 && stop<i+17)v^=U(1)<<63;
        }
        x=keccak(x^v,l);
    }
    return x;
}
// Each requested coordinate gets the next canonical word in its own block.
// Even a rejected word leaves the exact XOF reader in agreement.
D void samples(U v,int first,U* out,int count){
    int l=lane();
    for(int off=0;off<count;){
        const bool good=l>=first&&l<17&&v<modulus;
        unsigned mask=__ballot_sync(FULL,good);
        int i=off+__popc(mask&((1u<<l)-1));
        if(good&&i<count)out[i]=v;
        off+=__popc(mask);
        if(off<count)v=keccak(v,l);
        first=0;
    }
}
G void start_seed(Mail* m,const U* pin,const unsigned* ids,int bytes,bool vectors){
    int l=lane();
    U magic=!vectors?tag8("Q3cuda01"):m->first?tag8("Q3twin02"):tag8("Q3cuda02");
    if(!l)m->vectors=vectors;
    U head=l==0?magic:l<9?pin[l-1]:0;
    U h=sponge<9>(head,ids,bytes,6);
    if(l<4)m->seed[l]=h;
}
G void stripes(const Mail* m,const B* head,U* hashes){
    int i=gid()/32,l=lane(),len=int(m->public_len);
    int step=8*((len+8191)/8192);
    int j=min(i*step,len);
    U v=m->vectors?sponge<1>(tag8("Q3leaf02"),head+j,min(step,len-j),6)
                  :sponge<0>(0,head+j,min(step,len-j),6);
    if(l<4)hashes[i*4+l]=v;
}
G void seal_lead(const Mail* m,const U* leaves,U* digest){
    U domain=m->vectors?tag8("Q3lead02"):tag8("Q3lead01");
    U x=sponge<2>(lane()==0?domain:U(m->public_len),leaves,32768,6);
    if(lane()<4)digest[lane()]=x;
}
D void absorb_draw(Mail* m,const void* data,int bytes,E* coins,int n){
    int l=lane();
    int j=l-int(m->vectors);
    U header=j<0?tag8("Q3step02"):j<4?m->seed[j]:U(j==4?n:bytes);
    U v=m->vectors?sponge<7>(header,data,bytes,31):sponge<6>(header,data,bytes,31);
    if(l<4)m->seed[l]=v;
    if(n<=6)samples(v,4,reinterpret_cast<U*>(coins),2*n);
}
G void step_seed(Mail* m,const void* data,int bytes,E* coins,int n){
    absorb_draw(m,data,bytes,coins,n);
}
G void bulk(Mail* m,E* coins,int n){
    int i=gid()>>5;
    if(i*8>=n)return;
    U domain=m->vectors?tag8("Q3bulk02"):tag8("Q3bulk01");
    U head=lane()==0?domain:lane()<5?m->seed[lane()-1]:U(i+m->vectors);
    U v=sponge<6>(head,nullptr,0,31);
    samples(v,0,reinterpret_cast<U*>(coins+i*8),2*min(n-8*i,8));
}
inline E* Program::draw(int n){
    E* ptr=grab(n);
    if(!started){
        need(nf==0,"unexpected fields before seal");
        Scope scratch(a);
        U* tree=a.get<U>(4100);
        start_seed<<<1,32,0,s>>>(mail,model.pin,request,h.bytes(),h.vectors);
        stripes<<<128,256,0,s>>>(mail,head,tree);
        seal_lead<<<1,32,0,s>>>(mail,tree,tree+4096);
        step_seed<<<1,32,0,s>>>(mail,tree+4096,32,ptr,n);
        started=true;
    }else{
        step_seed<<<1,32,0,s>>>(mail,fields+absorbed,(nf-absorbed)*16,ptr,n);
    }
    if(n>6)bulk<<<(n+63)/64,256,0,s>>>(mail,ptr,n);
    absorbed=nf;
    return ptr;
}
G void stack_query(E* point,U* session,const E* low,const E* value,const E* high,const E* binding,
                   int cols,int bits,int extra) {
    int i=threadIdx.x;
    if(i<bits)point[i]=low[i];
    if(i<extra)point[bits+i]=high[i];
    if(i<4)session[i]=reinterpret_cast<const U*>(binding)[i];
    E sum{};
    for(int j=i;j<cols;j+=blockDim.x)addto(sum,value[j]*chi(high,extra,j));
    sum=all(sum);
    if(!i)point[bits+extra]=sum;
}
struct Query { const E *point,*values; };
inline void bind_all(Program& p,device::Stack* const (&groups)[3],Query (&q)[3]){
    auto high=p.draw(27);
    auto sessions=p.draw(6);
    const int cols[]={200,451,737};
    for(int i=0,j=0;i<3;j+=8+i,++i){
        auto& g=*groups[i];
        stack_query<<<1,256,0,p.s>>>(g.point,g.binding,q[i].point,q[i].values,
            high+j,sessions+2*i,cols[i],int(g.n)-8-i,8+i);
    }
}
struct Fragment {
    const OpeningWireRecords* result;
    const B* data;
    size_t cap;
};
struct Output {
    B* packet;
    Mail* m;
    const B* head;
    const E* fields;
    int n;
    Fragment native[3];
    bool paired;
};
G void pack_result(Output out){
    // Only the device consumes the variable lengths. Each grid section
    // writes disjoint offsets and no host callback joins the openings.
    auto m=out.m;
    unsigned pub=m->first?0:m->public_len;
    unsigned begin=m->first?m->first:(out.paired?16:0);
    size_t offset=begin+pub+out.n*sizeof(E);
    if(pub>MAX_PUBLIC||offset>MAX_BYTES){if(!gid())bad(&m->err,31);return;}
    for(int i=0;i<3;i++){
        auto f=out.native[i];
        if(!f.result->success||!f.result->size||f.result->size>f.cap||
            offset+4+f.result->size>MAX_BYTES){if(!gid())bad(&m->err,32+i);return;}
        offset+=4+f.result->size;
    }
    if(!gid())m->bytes=unsigned(offset);
    for(int i=gid();i<int(pub);i+=stride())out.packet[begin+i]=out.head[i];
    offset=begin+pub;
    auto body=reinterpret_cast<const B*>(out.fields);
    for(int i=gid();i<out.n*16;i+=stride())out.packet[offset+i]=body[i];
    offset+=out.n*16;
    for(int j=0;j<3;j++){
        auto f=out.native[j];
        int n=int(f.result->size);
        if(!gid())store32(out.packet+offset,n);
        for(int i=gid();i<n;i+=stride())out.packet[offset+4+i]=f.data[i];
        offset+=4+n;
    }
}
// After the first pack all of its byte offsets are immutable. Subsequent
// kernels reuse their workspaces but append only the next suffix.
G void next_lane(B* packet,Mail* m){
    if(m->err)return;
    store64(packet,tag8("Q3pair02"));
    store32(packet+8,m->public_len);
    store32(packet+12,m->bytes-16);
    m->first=m->bytes;
}
G void return_packet(const B* packet,const Mail* m,B* output,unsigned* status){
    unsigned n=m->err?0:m->bytes;
    for(unsigned i=gid();i<n;i+=stride())output[i]=packet[i];
    if(!gid()){status[0]=n;status[1]=m->err;}
}
} // namespace q3
