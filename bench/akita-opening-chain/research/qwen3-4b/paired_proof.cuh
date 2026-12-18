// I0762 and I0765. Conditional product checks. The .ref stream is an
// independent computation on the retained inputs, without an opening.
constexpr int CUT=4,SLOTS=1<<CUT,DICT_SIZE=2*GAP,CLASSES=4695;
struct PairPanel {
    Record r;
    int heads,groups,width,column,span,parts;
    double *q,*k,*dot;
    Mail* mail;
    const W* lut;
    U32* hit;
    W* cls;
    Counter* stats;
    E* table;
    E *records,*test;
    W* low;
    U32* high;
    D int index()const{return mail->first;}
    D int base()const{return index()*heads;}
    D int slot()const{return index()&(SLOTS-1);}
    // The audit enumerates original (t,k) rows with key contiguous.
    // The prover instead regenerates query-contiguous observations.
    template<bool Audit> D int gap(int h,int t,int k)const{
        int n=r.n,off=(h-base())*n*n;
        I g=I(r.shift[r.vi(h,t)])-I(dot[off+(Audit?t*n+k:k*n+t)]);
        if(g<0||g>=GAP){bad(&mail->err,82);return 0;}
        return int(g);
    }
    template<bool Last> D int code(int i)const{
        int n=r.n,c=Last?n:i/n%n,t=i%n,pair=Last?i/n:i/(n*n);
        int h=base()+2*pair;
        return c<=t?gap<false>(h,t,c):GAP+gap<false>(h+1,n-1-t,n-c);
    }
    template<bool Last> D size_t store(int i)const{
        return size_t(slot())*(width+column)+(Last?width:0)+i;
    }
    template<bool Last> D int cached(int i)const{
        size_t at=store<Last>(i);
        bool side=Last||i/r.n%r.n>i%r.n;
        return (int(side)<<17) | ((high[at>>5]>>(i&31)&1)<<16) | low[at];
    }
};
G void pair_move(Mail* m,int delta){m->first+=delta;}
G void pair_zero(Mail* m){m->first=0;}
G void unpack_heads(PairPanel a){
    int n=a.r.n,base=a.base();
    for(int i=gid();i<a.heads*n*128;i+=stride()){
        int h=base+i/(n*128),off=i%(n*128);
        a.q[i]=a.r.q[size_t(h)*n*128+off];
        a.k[i]=a.r.k[(h/4)*n*128+off];
    }
}
G void pair_histogram(PairPanel a){
    auto h=a.hit+DICT_SIZE*(a.index()/a.span);
    for(int i=gid();i<a.width+a.column;i+=stride()){
        int u=i<a.width?a.code<false>(i):a.code<true>(i-a.width);
        atomicAdd(h+u,1u);
    }
}
#include "odd_sites.cuh"
G void class_numbers(PairPanel a){
    int last=-1,v=0;
    for(int g=0;g<=17230;g++){
        int x=a.lut[g]*8192+(g?a.lut[g-1]:MASS+1);
        if(x!=last){last=x;v++;}
        if(v>CLASSES){bad(&a.mail->err,83);v=CLASSES;}
        int e=x/8192,d=x%8192-e;
        if(d<0||d>3||(!d&&(v<2||a.cls[OFF+v-2]/4!=e)))bad(&a.mail->err,87);
        a.cls[OFF+v-1]=4*e+d;
        a.cls[g]=v-1;
    }
    if(v!=CLASSES||a.lut[17230]!=0||a.lut[17229]!=1)bad(&a.mail->err,84);
}
// I0278 and I0502. Test each consecutive group on the exact score tape.
// Width-eight also recovers the first passing integer from the root.
constexpr int MEAS=13,WINDOW=256,STEPS=4;
D I slack_at(I s,I q,I c,int width){
    return c*(s+1)-q-(width-1)*(c*(c+1)/2);
}
D void count_tail(int* values,Mail* m,int g,int available){
    int s=g-17231;
    I q=I(s)*(s-1)/2;
    #pragma unroll
    for(int k=0;k<5;k++){
        int step=1<<k,w=step*2;
        s+=__shfl_xor_sync(FULL,s,step);
        q+=__shfl_xor_sync(FULL,q,step);
        if(k==0||(lane()&(w-1)))continue;
        int hi=(s+1)/(w-1);
        if(s<0||slack_at(s,q,hi,w)<0)continue;
        values[k-1]++;
        if(w==8){
            I b=2*(s+1)-(w-1),dis=b*b-8*(w-1)*q;
            if(dis<0){bad(&m->err,88);continue;}
            I c=(b-I(sqrt(double(dis)))+2*(w-1)-1)/(2*(w-1));
            I slack=slack_at(s,q,c,w);
            if(c<0||slack<0||slack>s||(c&&slack_at(s,q,c-1,w)>=0))bad(&m->err,89);
            values[4]+=c>=65536;values[5]+=slack>=65536;
            // I0774. Keep the block containing the anchor outside this test.
            if(available>=8){
                values[10]++;
                values[11]+=c<=56919&&slack<65536;
                values[12]+=c<32768&&slack<65536;
            }
        }
    }
}
G void full_rows(PairPanel a){
    __shared__ U32 count[CLASSES];
    int n=a.r.n,t=blockIdx.x%n,h=a.base()+blockIdx.x/n,j=threadIdx.x;
    for(int i=j;i<CLASSES;i+=256)count[i]=0;
    __syncthreads();
    I fp=0;
    int active=0;
    int area[MEAS]{};
    for(int off=0;off<=t;off+=256){
        int k=off+j;
        int g=k<=t?a.gap<true>(h,t,k):0;
        count_tail(area,a.mail,g,t-k);
        if(k>t)continue;
        if(k==0)area[6]+=g<17230;
        area[7]+=g<=17230;
        fp+=fingerprint(g,k);
        if(g<=17230){
            active++;
            atomicAdd(count+a.cls[g],1u);
        }
    }
    __syncthreads();
    int runs=0,chunks=0,total=0;
    for(int i=j;i<CLASSES;i+=256){
        int v=count[i];
        total+=v;runs+=v!=0;chunks+=__popc(v);
    }
    fp=all(fp);
    active=reduce_sum<256>(active);
    runs=reduce_sum<256>(runs);
    chunks=reduce_sum<256>(chunks);
    total=reduce_sum<256>(total);
    using Scan=cub::BlockScan<int,256>;
    __shared__ typename Scan::TempStorage work;
    auto code=a.cls+OFF;
    int lo=j*WALK,hi=min(lo+WALK,CLASSES);
    int mass=0,delta=0,prefix;
    for(int i=lo;i<hi;i++){
        mass+=int(code[i]/4)*count[i];
        delta+=int(code[i]%4)*count[i];
    }
    Scan(work).ExclusiveSum(delta,prefix);
    mass=reduce_sum<256>(mass);
    delta=reduce_sum<256>(delta);
    int fill=MASS-mass,left=2*(fill-prefix)+1;
    OddCounts z{};
    for(int i=lo;i<hi;i++)z.visit(code,count,i,left);
    int extra=reduce_sum<256>(z.extra);
    int chosen=reduce_sum<256>(z.selected);
    int oruns=reduce_sum<256>(z.runs);
    int bits=reduce_sum<256>(z.chunks);
    int plain=reduce_sum<256>(z.plain);
    int plain_bits=reduce_sum<256>(z.plain_bits);
    int weight=reduce_sum<256>(z.weighted);
    int partial=reduce_sum<256>(z.partial);
    #pragma unroll
    for(int i=0;i<MEAS;i++)area[i]=reduce_sum<256>(area[i]);
    if(!j){
        if(fp!=a.r.check[a.r.vi(h,t)]||active!=total)bad(&a.mail->err,85);
        auto p=a.stats+3*a.index();
        atomicAdd(p,Counter(active));atomicAdd(p+1,Counter(runs));atomicAdd(p+2,Counter(chunks));
        int border=count[CLASSES-1],positive=active-border,kept=positive+extra;
        if(weight!=2*MASS+1||partial!=1||fill<0||delta<=fill||
           extra!=max(0,fill+1-delta+border)||kept>MASS+1||oruns>128||bits>174)
            bad(&a.mail->err,86);
        int values[ODD]={positive,border,extra,extra!=0,fill,delta-fill-1,chosen,kept,
                         oruns,bits,plain,plain_bits,kept,oruns,bits,fill};
        auto sums=a.stats+3*a.groups;
        for(int i=0;i<ODD;i++){
            auto dest=sums+a.index()*ODD+i;
            Counter v=values[i];
            if(i<TOP)atomicAdd(dest,v);else atomicMax(dest,v);
            if(t==n-1&&h%8==0)sums[(a.groups+h/8)*ODD+i]=v;
        }
        area[8]=__popc(fill);area[9]=__popc(fill+1);
        auto tail=sums+ODD*(a.groups+A/8);
        if(area[7]!=active||area[10]>t/8||area[11]>area[10]||area[12]>area[11])bad(&a.mail->err,90);
        auto band=tail+MEAS*(a.groups+A/8)+STEPS*(a.index()*(n/WINDOW)+t/WINDOW);
        for(int i=0;i<3;i++)atomicAdd(band+i,Counter(area[10+i]));
        atomicAdd(band+3,Counter(active));
        for(int i=0;i<MEAS;i++){
            atomicAdd(tail+a.index()*MEAS+i,Counter(area[i]));
            if(t==n-1&&h%8==0)tail[(a.groups+h/8)*MEAS+i]=area[i];
        }
    }
}
G void hash_counts(const void* counts,int span,U* pieces){
    int i=gid()/32;
    U h=sponge<1>(tag8("Q4Chunk1"),static_cast<const B*>(counts)+i*span,span,6);
    if(lane()<4)pieces[4*i+lane()]=h;
}
G void hash_pair(PairPanel a,const U* pieces,U* dest,bool forest){
    int l=lane();
    U v=sponge<3>(l==0?(forest?tag8("Q4PairF1"):tag8("Q4PairD1")):
        l==1?U(a.r.n):U(a.parts),pieces,32768,6);
    if(l<4)a.mail->seed[l]=dest[l]=v;
}
// The post-draw table holds z minus the three coefficients of I0762.
G void pair_table(PairPanel a,const E* z){
    int g=gid(),e=a.lut[g],f=g?a.lut[g-1]:MASS+1;
    a.table[g]=*z-E{U(g),U(e)}-times(z[1],f);
    a.table[g+GAP]=*z-num(g)-z[1]*E{0,U(e)}-z[2]*E{U(f),1};
}
D E block_product(E y){
    __shared__ E stage[256];
    int l=threadIdx.x;
    stage[l]=y;
    __syncthreads();
    for(int step=128;step;step>>=1){
        if(l<step)stage[l]=stage[l]*stage[l+step];
        __syncthreads();
    }
    return stage[0];
}
G void histogram_powers(PairPanel a,E* part){
    int i=gid();
    U32 count=a.hit[i];
    E y=ONE,x=a.table[i%DICT_SIZE];
    for(;count;count>>=1){
        if(count&1)y=y*x;
        x=square(x);
    }
    y=block_product(y);
    if(!threadIdx.x)part[blockIdx.x]=y;
}
G void histogram_totals(E* dest,const E* part){
    int b=blockIdx.x;
    E y=ONE;
    for(int i=threadIdx.x;i<DICT_SIZE/256;i+=256)y=y*part[b*(DICT_SIZE/256)+i];
    y=block_product(y);
    if(!threadIdx.x)dest[b]=y;
}

// Traverse the original two triangles. These kernels do not use the
// packed table, cell products, cached gaps or the proof-side dot array.
G void row_reference(PairPanel a,const E* z,const E* row,const E* cols,
                     const E* last,const E* pairs,E* parts){
    int n=a.r.n,t=blockIdx.x%n,id=blockIdx.x/n,h=a.base()+id;
    bool rev=h&1;
    int p=id/2,r=rev?n-1-t:t;
    E label=rev?marked_product(z[1]):MARK,prior=rev?z[2]:z[1];
    E sq{},edge{};
    for(int k=threadIdx.x;k<=t;k+=256){
        int g=a.gap<true>(h,t,k);
        int w=a.lut[g],v=g?a.lut[g-1]:MASS+1;
        E x=num(g);
        if(rev)addto(x,marked_product(z[2]));
        if(v)addto(x,times(label,w)+times(prior,v));
        if(rev&&!k)edge=x;
        else addto(sq,x*cols[p*n+(rev?n-k:k)]);
    }
    sq=all(sq);
    if(!threadIdx.x){
        parts[2*blockIdx.x]=sq*row[r];
        parts[2*blockIdx.x+1]=edge*last[r]*pairs[p];
    }
}
G void remember(PairPanel a,const E* part){
    if(threadIdx.x<2)a.test[a.parts+2*a.index()+threadIdx.x]=part[threadIdx.x];
}

template<bool Last,bool Cache>
G void pair_sites(PairPanel a,E* out){
    for(int i=gid();i<(Last?a.column:a.width);i+=stride()){
        int g=Cache?a.cached<Last>(i):a.code<Last>(i);
        out[i]=a.table[g];
    }
}
template<bool Last,bool Cache>
G void pair_cells(PairPanel a,E* out){
    constexpr int lanes=Last?2:SLOTS;
    int size=Last?a.column:a.width;
    for(int i=gid();i<size;i+=stride()){
        int g=a.code<Last>(i);
        if constexpr(Cache){
            size_t at=a.store<Last>(i);
            a.low[at]=W(g);
            U32 hi=__ballot_sync(FULL,(g&65536)!=0);
            if(!lane())a.high[at>>5]=hi;
        }
        E v=a.table[g];
        #pragma unroll
        for(int k=lanes/2;k;k>>=1){
            E other{__shfl_down_sync(FULL,v.c0,k,lanes),__shfl_down_sync(FULL,v.c1,k,lanes)};
            if((lane()%lanes)<k)v=v*other;
        }
        if(!(lane()%lanes))out[(a.slot()*size_t(size)+i)/lanes]=v;
    }
}
G void pad_cells(E* out,int n){
    for(int i=gid();i<n;i+=stride())out[i]=ONE;
}
G void seam_siblings(E* part,const E* cells,const E* eq,int n){
    E v[2]{};
    for(int i=gid();i<n;i+=stride()){
        v[0]=v[0]+eq[i]*cells[2*i];v[1]=v[1]+eq[i]*cells[2*i+1];
    }
    sums(v,part+2*blockIdx.x);
}
G void keep_fields(PairPanel a,const E* src,int fields,int pitch,int top,bool shared){
    int i=a.index();
    int offset=i*pitch+(i/SLOTS+int(!shared))*top;
    if(!shared&&top)offset+=2*min(SLOTS-a.slot(),a.groups-i);
    for(int j=gid();j<fields;j+=stride())a.records[offset+j]=src[j];
}


// F5682-F5685. Emit both curvatures before the first common draw.
// After the column finishes, its siblings stay fixed on the wire.
struct PairedFinal {
    E *v,*point,*part,*eq;
    int n,lo,hi;
    PairedFinal(Program& p,E* heap,E* x,int bits)
        : v(heap+(1<<bits)),point(x),n(bits-1),lo(n/2),hi(n-lo) {
        part=p.a.get<E>(2*32768);
        int size=(2<<lo)+(2<<hi);
        eq=p.a.get<E>(size);
        suffixes<<<blocks(size),256,0,p.s>>>(eq,point,lo,hi);
    }
    void emit(Program& p,int j,E* coin){
        if(j==n){
            close_layer<1><<<1,1,0,p.s>>>(p.emit(2),v,coin,nullptr);
            return;
        }
        int m=1<<(n-j-1),grid=blocks(m);
        auto upper=eq+(2<<lo);
        Suffix w=j+1<lo?Suffix{eq+(1<<(lo-j-1)),upper+(1<<hi),lo-j-1}:
                         Suffix{upper+m,nullptr,0};
        w.tile(m,grid);
        if(!j){
            dual_first<1><<<grid,256,0,p.s>>>(part,v,m,nullptr,w);
            first(p,part,grid);
            return;
        }
        auto dst=v-4*m;
        if(m>=256)dual_next<1,Fields><<<grid,256,0,p.s>>>(dst,part,v,{},m,coin,point+j,w,nullptr,nullptr);
        else next_pairs<1,Fields><<<grid,256,0,p.s>>>(dst,part,v,{},m,coin,point+j,w,nullptr,nullptr);
        selected_round<<<1,grid<32?32:256,0,p.s>>>(p.emit(2),part,grid);
        v=dst;
    }
};
inline E* shared_end(Program& p,E* square,E* sx,int d,E* column,E* cx,int c){
    Scope tmp(p.a);
    PairedFinal a(p,square,sx,d),b(p,column,cx,c);
    auto begin=p.coins+p.nc;
    for(int j=0;j<d;j++){
        E* coin=j?p.draw():nullptr;
        if(j<c)b.emit(p,j,coin);
        a.emit(p,j,coin);
    }
    p.draw();
    auto x=p.grab(d);
    prepend<<<1,32,0,p.s>>>(x,begin,d-1);
    return x;
}
struct JoinedHeap {
    int depth,cut,low,high;
    E *heap,*shared,*weights;
    JoinedHeap(Arena& a,int d,int k):depth(d),cut(k),low(d-k),high(low+CUT){
        heap=a.get<E>(size_t(2)<<std::max(depth,high));
        weights=a.get<E>(1<<(low-1));
    }
    E* cells()const{return heap+(1<<high);}
    E* leaves()const{return heap+(1<<depth);}
    void up(Program& p,int top,int bottom){
        for(int j=bottom-1;j>=top;j--){
            int m=1<<j;
            ascend<1><<<blocks(m),256,0,p.s>>>(heap+m,heap+2*m,m);
        }
    }
    void upper(Program& p,int active){
        if(active<SLOTS){
            int missing=(SLOTS-active)<<low;
            pad_cells<<<blocks(missing),256,0,p.s>>>(cells()+(active<<low),missing);
        }
        up(p,CUT,high);
        copy(p,p.emit(active),heap+SLOTS,active);
        shared=p.draw(CUT);
        for(int j=CUT;j<high;j++)shared=descend_layer<1>(p,heap,shared,j,nullptr,true);
        expand_eq<<<blocks(1<<(low-1)),256,0,p.s>>>(weights,shared+1,low-1,1<<(low-1));
    }
    E* lower(Program& p,E* temp){
        up(p,low,depth);
        int n=1<<(low-1),grid=blocks(n);
        seam_siblings<<<grid,256,0,p.s>>>(temp,heap+2*n,weights,n);
        p.total<2>(p.emit(2),temp,grid);
        E* x=shared;
        for(int j=low;j<depth-1;j++)x=descend_layer<1>(p,heap,x,j,nullptr,true);
        return x;
    }
};


struct PairTimes{
    cudaStream_t s;
    std::vector<cudaEvent_t> events;
    std::vector<int> labels;
    double ms[16]{};
    PairTimes(cudaStream_t s,int groups):s(s),events(groups*10+64){
        for(auto& e:events)GPU(cudaEventCreate(&e));
    }
    void mark(int tag){
        GPU(cudaEventRecord(events.at(labels.size()),s));
        labels.push_back(tag);
    }
    void finish(){
        GPU(cudaStreamSynchronize(s));
        for(size_t i=1;i<labels.size();i++){
            float t;
            GPU(cudaEventElapsedTime(&t,events[i-1],events[i]));
            ms[labels[i]]+=t;
        }
        labels.clear();
    }
    ~PairTimes(){for(auto e:events)cudaEventDestroy(e);}
};

template<bool Forest,bool Cache>
void run_pairs(Program& p,PairPanel f,const device::Capture& project,
               const device::Capture& rows,const device::Capture& step,
               PairTimes& timer,const std::string& path){
    Scope pass(p.a);
    auto& a=p.a;auto s=p.s;
    a.peak=a.pos;
    int n=f.r.n,r=bits(n),d=bits(f.width),c=bits(f.column);
    int groups=f.groups,count=(groups+SLOTS-1)/SLOTS;
    int top=Forest?d*d+(c-1+CUT)*(c-1+CUT)-2*CUT*CUT:0;
    int pitch=Forest?5+CUT*(2*d-CUT)+2*c:d*d+c*c+2;
    int fields=groups*pitch+count*top;
    int references=f.parts+2*groups+2;
    auto raw=a.get<E>(fields+3);
    f.records=raw+3;f.test=a.get<E>(references);
    f.table=a.get<E>(DICT_SIZE);
    if constexpr(Cache){
        size_t items=size_t(SLOTS)*(f.width+f.column);
        f.low=a.get<W>(items);f.high=a.get<U32>(items/32);
    }
    auto pieces=a.get<U>(4*1024);
    auto ticket=p;ticket.started=true;ticket.fields=raw+2;ticket.coins=a.get<E>(16);
    E* z=nullptr;
    E* powers=a.get<E>(f.parts*(DICT_SIZE/256));
    device::Capture digest,table,cell,upper,partial,local,inspect;
    digest.build(s,[&]{
        hash_counts<<<128,256,0,s>>>(f.hit,4*f.parts*(DICT_SIZE/1024),pieces);
        hash_pair<<<1,32,0,s>>>(f,pieces,reinterpret_cast<U*>(raw),Forest);
        z=price<24>(ticket);
        need(ticket.draw()==z+2,"price tape");
        pair_table<<<GAP/256,256,0,s>>>(f,z);
    });
    table.build(s,[&]{
        histogram_powers<<<f.parts*(DICT_SIZE/256),256,0,s>>>(f,powers);
        histogram_totals<<<f.parts,256,0,s>>>(f.test,powers);
    });
    JoinedHeap sq(a,d,CUT),col(a,c,1);
    auto work=a.get<E>(2*65536);
    auto packet=a.get<E>(std::max(pitch,top+2*SLOTS));
    auto upperCoins=a.get<E>(4096);
    auto localCoins=a.get<E>(4096);
    auto store=[&](Program& b,bool head,int wanted){
        need(b.nf==wanted&&b.nf==b.absorbed&&b.nc<=4096,"paired field count");
        keep_fields<<<blocks(b.nf),256,0,s>>>(f,packet,b.nf,pitch,top,head);
    };
    if constexpr(Forest){
        cell.build(s,[&]{
            pair_cells<false,Cache><<<32768,256,0,s>>>(f,sq.cells());
            pair_cells<true,Cache><<<blocks(f.column),256,0,s>>>(f,col.cells());
        });
        auto capture=[&](device::Capture& graph,int active){
            auto head=p;head.started=true;head.coins=upperCoins;head.fields=packet;
            graph.build(s,[&]{
                pair_move<<<1,1,0,s>>>(f.mail,-active);
                sq.upper(head,active);
                col.upper(head,active);
                store(head,true,top+2*active);
            });
        };
        capture(upper,SLOTS);
        if(groups%SLOTS)capture(partial,groups%SLOTS);
    }
    auto b=p;b.started=true;b.coins=localCoins;b.fields=packet;
    E *sx=nullptr,*cx=nullptr;
    local.build(s,[&]{
        pair_sites<false,Cache><<<32768,256,0,s>>>(f,sq.leaves());
        pair_sites<true,Cache><<<blocks(f.column),256,0,s>>>(f,col.leaves());
        if constexpr(Forest){
            auto left=sq.lower(b,work);
            auto right=col.lower(b,work);
            cx=sx=shared_end(b,sq.heap,left,d,col.heap,right,c);
        }else{
            sx=descend<1>(b,sq.heap,d-1);
            cx=descend<1>(b,col.heap,c-1);
        }
        store(b,false,pitch-(Forest?2:0));
    });
    auto observed=a.get<E>(2);
    inspect.build(s,[&]{
        auto time=b.eq(sx,r),keys=b.eq(sx+r,d-r);
        auto last=b.eq(cx,r),pairs=b.eq(cx+r,c-r);
        row_reference<<<f.heads*n,256,0,s>>>(f,z,time,keys,last,pairs,work);
        b.total<2>(observed,work,f.heads*n);
        remember<<<1,2,0,s>>>(f,observed);
    });
    std::fill_n(timer.ms+4,12,0.);
    timer.mark(-1);
    pair_zero<<<1,1,0,s>>>(f.mail);
    digest.run(s);timer.mark(4);
    table.run(s);timer.mark(5);
    for(int j=0;j<groups;j+=SLOTS){
        int active=std::min(SLOTS,groups-j);
        if constexpr(Forest){
            for(int i=0;i<active;i++){
                project.run(s);timer.mark(6);
                cell.run(s);step.run(s);timer.mark(7);
            }
            (active==SLOTS?upper:partial).run(s);timer.mark(8);
        }
        for(int i=0;i<active;i++){
            if constexpr(!Cache){project.run(s);timer.mark(9);}
            local.run(s);timer.mark(10);
            rows.run(s);inspect.run(s);step.run(s);timer.mark(11);
        }
    }
    timer.finish();
    auto m=device::download(f.mail,1)[0];
    const char* label=Forest?(Cache?"cache":"forest"):"direct";
    printf("paired %d %s %d %d %d %d %d %d %d %u %zu %zu\n",
        n,label,f.heads,groups,f.parts,f.width,f.column,pitch,top,m.err,a.peak,device::device_used());
    const char* names[]={"reset","scores","histogram","full_rows","digest","table_test",
        "rescore","cells","upper","lower_scores","trees","endpoint_test"};
    for(int i=0;i<12;i++)printf("pairtime %d %s %s %.6f\n",n,label,names[i],timer.ms[i]);
    need(!m.err&&m.first==unsigned(groups),"paired replay status");
    auto base=path+"/"+label+"-"+std::to_string(n);
    auto test=device::download(f.test,references);
    memcpy(test.data()+references-2,m.seed,32);
    save(base+".ref",test);
    save(base+".bin",device::download(raw,fields+3));
    printf("pairbytes %d %s %zu %zu\n",n,label,size_t(fields+3)*16,test.size()*16);
    fflush(stdout);
}

inline void experiment(Program& p,const Blas& gemm,Record rec,const std::string& path,const W* lut){
    auto& a=p.a;auto s=p.s;
    int n=rec.n,h=std::min(65536/n,(1<<29)/(n*n)),groups=A/h;
    int width=(h/2)*n*n,column=h/2*n;
    int span=std::min(groups,INT32_MAX/(width+column)),parts=(groups+span-1)/span;
    need(h%2==0&&groups*h==A&&h*n<=65536&&column%32==0,"paired groups");
    int stat_size=3*groups+(ODD+MEAS)*(groups+A/8)+STEPS*groups*(n/WINDOW);
    PairPanel f{rec,h,groups,width,column,span,parts,
        a.get<double>(h*n*128),a.get<double>(h*n*128),a.get<double>(2*width),
        p.mail,lut,a.get<U32>(parts*DICT_SIZE),a.get<W>(GAP),a.get<Counter>(stat_size)};
    device::Capture project,rows,step,histogram,counts;
    auto scores=[&](bool audit){
        unpack_heads<<<blocks(h*n*128),256,0,s>>>(f);
        if(audit)gemm.product(h,n,n,128,true,f.k,f.q,f.dot);
        else gemm.product(h,n,n,128,true,f.q,f.k,f.dot);
    };
    project.build(s,[&]{scores(false);});
    rows.build(s,[&]{scores(true);});
    step.build(s,[&]{pair_move<<<1,1,0,s>>>(f.mail,1);});
    histogram.build(s,[&]{pair_histogram<<<32768,256,0,s>>>(f);});
    counts.build(s,[&]{full_rows<<<h*n,256,0,s>>>(f);});
    PairTimes timer(s,groups);
    timer.mark(-1);
    pair_zero<<<1,1,0,s>>>(p.mail);
    GPU(cudaMemsetAsync(f.hit,0,size_t(parts)*DICT_SIZE*4,s));
    timer.mark(0);
    for(int i=0;i<groups;i++){
        project.run(s);timer.mark(1);
        histogram.run(s);step.run(s);timer.mark(2);
    }
    pair_zero<<<1,1,0,s>>>(p.mail);
    GPU(cudaMemsetAsync(f.stats,0,stat_size*sizeof(Counter),s));
    class_numbers<<<1,1,0,s>>>(f);
    for(int i=0;i<groups;i++){
        rows.run(s);counts.run(s);step.run(s);
    }
    timer.mark(3);
    timer.finish();
    auto totals=device::download(f.stats,stat_size);
    for(int i=0;i<groups;i++)
        printf("rowcounts %d %d %llu %llu %llu\n",n,i,totals[3*i],totals[3*i+1],totals[3*i+2]);
    for(int i=0;i<groups+A/8;i++){
        printf("odd%s %d %d",i<groups?"counts":"sample",n,i<groups?i:8*(i-groups));
        for(int j=0;j<ODD;j++)printf(" %llu",totals[3*groups+ODD*i+j]);
        printf("\n");
    }
    auto begin=3*groups+ODD*(groups+A/8);
    for(int i=0;i<groups+A/8;i++){
        printf("tail%s %d %d",i<groups?"counts":"sample",n,i<groups?i:8*(i-groups));
        for(int j=0;j<MEAS;j++)printf(" %llu",totals[begin+MEAS*i+j]);
        printf("\n");
    }
    auto bands=totals.data()+begin+MEAS*(groups+A/8);
    for(int w=0;w<n/WINDOW;w++){
        Counter z[STEPS]{},gain=0,winners=0;
        Counter complete=Counter(h)*(WINDOW/2)*(2*w*(WINDOW/8)+WINDOW/8-1);
        for(int i=0;i<groups;i++){
            auto band=bands+STEPS*(i*(n/WINDOW)+w);
            for(int j=0;j<STEPS;j++)z[j]+=band[j];
            need(band[0]<=complete&&band[1]<=band[0]&&band[2]<=band[1],"coverage band");
            if(168*band[1]>64*complete){gain+=168*band[1]-64*complete;winners++;}
        }
        printf("cover8 %d %d %d %llu %llu %llu %llu %llu %llu %llu\n",n,w,h,
               groups*complete,z[0],z[1],z[2],z[3],gain,winners);
    }
    fflush(stdout);
    need(!device::download(p.mail,1)[0].err,"row fingerprints");
    run_pairs<false,false>(p,f,project,rows,step,timer,path);
    run_pairs<true,false>(p,f,project,rows,step,timer,path);
    run_pairs<true,true>(p,f,project,rows,step,timer,path);
}
