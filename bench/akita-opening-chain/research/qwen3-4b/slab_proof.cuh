// I0746 and I0209. Only the application fraction trees are proved here.
// An independent linear-time GPU check supplies the endpoints to the reader.
struct Slab {
    Record r;
    int heads,groups,width,diag;
    double *q,*k,*dot;
    U32 *count;
    Bins bins;
    E *table;
    E *records,*expected;
    Mail* mail;
    D int index()const{return mail->first;}
    D int base()const{return index()*heads;}
    D int gap(int h,int t,int k)const{
        int n=r.n;
        I d=I(r.shift[r.vi(h,t)])-I(dot[((h-base())*n+t)*n+k]);
        if(d<0||d>=GAP){bad(&mail->err,82);return 0;}
        return int(d);
    }
    D E weight(int h,int t,int k)const{
        int u=r.vi(h,t);
        return r.a[u]+r.b[u]*r.value[r.vi(h,k)];
    }
};
G void inflate(Slab a){
    int n=a.r.n,base=a.base();
    for(int i=gid();i<a.heads*n*128;i+=stride()){
        int h=base+i/(n*128),off=i%(n*128);
        a.q[i]=a.r.q[size_t(h)*n*128+off];
        a.k[i]=a.r.k[(h/4)*n*128+off];
    }
}
G void check_scores(Slab a){
    int n=a.r.n,t=blockIdx.x%n,h=a.base()+blockIdx.x/n;
    I v=0;
    for(int k=threadIdx.x;k<=t;k+=blockDim.x)v+=fingerprint(a.gap(h,t,k),k);
    v=all(v);
    if(!threadIdx.x&&v!=a.r.check[a.r.vi(h,t)])bad(&a.mail->err,83);
}
template<bool Diagonal,bool Histogram>
G void sites(Slab a,E* out,const E* pole,const E* marks){
    int n=a.r.n,half=n/2;
    int index=a.index(),limit=Diagonal?a.diag:a.width;
    for(int i=gid();i<limit;i+=stride()){
        int h,t,k,g;
        if constexpr(Diagonal){
            if(i>=A*half){
                if constexpr(!Histogram){out[2*i]=E{};out[2*i+1]=ONE;}
                continue;
            }
            h=i/half;k=t=i%half;
            I z=I(a.r.shift[a.r.vi(h,t)])-a.r.dot(h,t,t);
            if(z<0||z>=GAP){bad(&a.mail->err,84);z=0;}
            g=int(z);
        }else{
            h=a.base()+i/(n*half);t=i/n%half+half;k=i%n;
            if(k>t){k=n-1-k;t=n-1-t;}
            g=a.gap(h,t,k);
        }
        E w=a.weight(h,t,k);
        if constexpr(Histogram){
            atomicAdd(a.count+index*GAP+g,1u);
            a.bins.put(g,w);
        }else{
            out[2*i]=w+marks[index];
            out[2*i+1]=*pole-num(g);
        }
    }
}
G void advance_slab(Mail* m){++m->first;}
G void reset_slab(Mail* m){m->first=0;}
G void compact(Slab a){
    for(int i=gid();i<GAP;i+=stride())a.table[i]=a.bins.at(i);
}
// 1024 independent hashes of the aggregate 16-byte weights followed by
// all 4-byte count columns, in contiguous little-endian device storage.
G void digest_pieces(const void* table,int span,U* pieces){
    int i=gid()/32;
    U h=sponge<1>(tag8("Q4Chunk1"),static_cast<const B*>(table)+i*span,span,6);
    if(lane()<4)pieces[4*i+lane()]=h;
}
G void root_digest(Slab a,const U* pieces,U* dest){
    int l=lane();
    U v=sponge<3>(l==0?tag8("Q4Caus01"):l==1?U(a.r.n):U(a.groups+1),pieces,32768,6);
    if(l<4)a.mail->seed[l]=dest[l]=v;
}
G void reference_sum(Slab a,const E* pole,const E* marks,E* partial){
    int i=gid();
    E hist=a.table[i];
    for(int b=0;b<=a.groups;b++)addto(hist,times(marks[b],a.count[b*GAP+i]));
    auto x=reciprocal(*pole-num(i),&a.mail->err);
    E z=all(hist*x);
    if(!threadIdx.x)partial[blockIdx.x]=z;
}
// Check the low MLE using the retained inputs directly. No
// reference path reads the regenerated score panel or the GKR heap.
G void reference_rows(Slab a,const E* keys,const E* times_eq,const E* heads,
                      const E* marks,E* part){
    int j=threadIdx.x,h=a.base()+blockIdx.x,n=a.r.n;
    E k{},rev{},dots{},mass0{},mass1{},v0{},v1{},shift{},w{};
    auto r=a.r;
    for(int t=0;t<n;t++){
        int row=h*n+t;
        E normal=keys[t],back=keys[n-1-t];
        int q=r.q[size_t(row)*128+j],u=r.k[((h/4)*n+t)*128+j];
        addto(k,times(normal,u));
        bool upper=t>=n/2;
        E p=times_eq[upper?t-n/2:n/2-1-t];
        addto(dots,times(p*(upper?k:rev),q));
        if(!upper)addto(rev,times(back,u));
        if(!j){
            addto(mass0,normal);
            addto(v0,normal*r.value[row]);
            E b=upper?mass0:mass1;
            addto(shift,times(p*b,r.shift[row]));
            addto(w,p*((r.a[row]+marks[a.index()])*b+r.b[row]*(upper?v0:v1)));
            if(!upper){addto(mass1,back);addto(v1,back*r.value[row]);}
        }
    }
    dots=all(dots);
    if(!j){
        part[blockIdx.x]=(shift-dots)*heads[blockIdx.x];
        part[blockIdx.x+a.heads]=w*heads[blockIdx.x];
    }
}
G void reference_diagonal(Slab a,const E* time,const E* heads,const E* marks,E* part){
    int h=blockIdx.x,n=a.r.n;
    E u{},w{};
    for(int t=threadIdx.x;t<n/2;t+=blockDim.x){
        int row=h*n+t;
        I x=I(a.r.shift[row])-a.r.dot(h,t,t);
        addto(u,times(time[t],x));
        addto(w,time[t]*(a.weight(h,t,t)+marks[a.index()]));
    }
    u=all(u);w=all(w);
    if(!threadIdx.x){
        part[h]=heads[h]*u;
        part[h+A]=heads[h]*w;
    }
}
G void check_endpoint(Slab a,const E* part,const E* heads,int active,int capacity,const E* z){
    E key{},weight{};
    for(int i=threadIdx.x;i<active;i+=blockDim.x){
        addto(key,part[i]);addto(weight,part[i+active]);
    }
    // A neutral padded denominator is 1, so its implicit address is z-1.
    for(int i=active+threadIdx.x;i<capacity;i+=blockDim.x)addto(key,heads[i]*(*z-ONE));
    key=all(key);weight=all(weight);
    if(!threadIdx.x){
        int off=a.index()*2;
        a.expected[off]=key;a.expected[off+1]=weight;
    }
}
G void store_tree(Slab a,const E* data,int fields,int pitch){
    for(int i=gid();i<fields;i+=stride())a.records[pitch*a.index()+i]=data[i];
}

inline void experiment(Program& p,const Blas& gemm,Record rec,const std::string& path){
    auto& a=p.a;auto s=p.s;
    int n=rec.n,h=n==T?128:(1<<28)/(n*n/2),groups=A/h,d=bits(n);
    int width=h*n*(n/2),diag=ceil2(A*(n/2));
    int count=groups+1;
    auto table=a.get<E>(GAP);
    auto hits=a.get<U32>(size_t(count)*GAP);
    need(reinterpret_cast<U32*>(table+GAP)==hits,"adjacent tables");
    // One verifiable fraction transcript per slab, plus an independent reference file.
    auto field_count=[](int n){int b=bits(n);return b*b+2*b+3;};
    int pitch=field_count(width),tail=field_count(diag);
    int fields=groups*pitch+tail;
    auto raw=a.get<E>(fields+3);
    auto expected=a.get<E>(2*count+3);
    auto data=a.get<Word>(4*GAP);
    Slab f{rec,h,groups,width,diag,
        a.get<double>(h*n*128),a.get<double>(h*n*128),a.get<double>(2*width),
        hits,Bins{data,false},table,raw+3,expected+1,p.mail};
    auto pieces=a.get<U>(4*1024);
    auto proof=p;
    proof.fields=raw+2;proof.coins=a.get<E>(count+64);
    proof.started=true;
    const E *pole{},*marks{};
    auto scratch=a.get<E>(GAP/256);
    device::Capture project,add,small,commit,reference,step,check,root,small_root,low,small_low;
    project.build(s,[&]{
        inflate<<<blocks(h*n*128),256,0,s>>>(f);
        gemm.product(h,n,n,128,true,f.k,f.q,f.dot);
    });
    add.build(s,[&]{sites<false,true><<<32768,256,0,s>>>(f,nullptr,nullptr,nullptr);});
    small.build(s,[&]{sites<true,true><<<blocks(diag),256,0,s>>>(f,nullptr,nullptr,nullptr);});
    check.build(s,[&]{check_scores<<<h*n,256,0,s>>>(f);});
    step.build(s,[&]{advance_slab<<<1,1,0,s>>>(f.mail);});
    commit.build(s,[&]{
        compact<<<blocks(GAP),256,0,s>>>(f);
        digest_pieces<<<128,256,0,s>>>(table,(16+count*4)*(GAP/1024),pieces);
        root_digest<<<1,32,0,s>>>(f,pieces,reinterpret_cast<U*>(raw));
        pole=price<22>(proof);
        marks=proof.draw(count);
    });
    reference.build(s,[&]{
        reference_sum<<<GAP/256,256,0,s>>>(f,pole,marks,scratch);
        p.total<1>(expected,scratch,GAP/256);
    });
    // The same heap is reused by every graph. All dependency edges are stream ordered.
    auto witnesses=a.get<E>(2*A);
    auto packet=a.get<E>(pitch);
    auto coins=a.get<E>(4096);
    auto describe=[&](auto which,device::Capture& g,device::Capture& audit){
        constexpr bool diagonal=decltype(which)::value;
        int span=diagonal?diag:width;
        Scope stage(a);
        auto heap=a.get<E>(size_t(4)*span);
        auto b=p;b.started=true;b.fields=packet;b.coins=coins;
        E* end=nullptr;
        g.build(s,[&]{
            sites<diagonal,false><<<blocks(span),256,0,s>>>(f,heap+2*span,pole,marks);
            end=descend<2>(b,heap,bits(span));
            need(b.nf==field_count(span)&&b.nc<=4096&&b.nf==b.absorbed,"field accounting");
            store_tree<<<blocks(b.nf),256,0,s>>>(f,packet,b.nf,pitch);
        });
        audit.build(s,[&]{
            auto t=b.eq(end+(diagonal?0:d),d-1);
            int cap=diagonal?ceil2(A):h;
            auto head=b.eq(end+(diagonal?d-1:2*d-1),bits(cap));
            if constexpr(diagonal){
                reference_diagonal<<<A,256,0,s>>>(f,t,head,marks,witnesses);
            }else{
                auto keys=b.eq(end,d);
                reference_rows<<<h,128,0,s>>>(f,keys,t,head,marks,witnesses);
            }
            check_endpoint<<<1,256,0,s>>>(f,witnesses,head,diagonal?A:h,cap,pole);
        });
    };
    describe(std::false_type{},root,low);
    describe(std::true_type{},small_root,small_low);
    std::vector<cudaEvent_t> markers(groups*6+16);
    std::vector<int> labels;
    for(auto& ev:markers)GPU(cudaEventCreate(&ev));
    const char* parts[]={"reset","scores","bins","forward_test","digest","table_test","rescore","trees","endpoint_test"};
    auto mark=[&](int label){
        GPU(cudaEventRecord(markers.at(labels.size()),s));labels.push_back(label);
    };
    mark(-1);
    reset_slab<<<1,1,0,s>>>(f.mail);
    GPU(cudaMemsetAsync(data,0,GAP*4*sizeof(Word),s));
    GPU(cudaMemsetAsync(hits,0,size_t(count)*GAP*sizeof(U32),s));
    mark(0);
    for(int j=0;j<groups;j++){
        project.run(s);mark(1);
        add.run(s);mark(2);
        check.run(s);step.run(s);mark(3);
    }
    small.run(s);mark(2);
    commit.run(s);mark(4);
    reference.run(s);mark(5);
    reset_slab<<<1,1,0,s>>>(f.mail);
    for(int j=0;j<groups;j++){
        project.run(s);mark(6);
        root.run(s);mark(7);
        low.run(s);step.run(s);mark(8);
    }
    small_root.run(s);mark(7);
    small_low.run(s);mark(8);
    GPU(cudaStreamSynchronize(s));
    double totals[9]{};
    for(size_t j=1;j<labels.size();j++){
        float dt;GPU(cudaEventElapsedTime(&dt,markers[j-1],markers[j]));
        totals[labels[j]]+=dt;
    }
    for(auto& ev:markers)GPU(cudaEventDestroy(ev));
    auto m=device::download(f.mail,1)[0];
    printf("slabs %d %d %d %d %d %d %d %u %zu %zu\n",n,h,groups,width,diag,pitch,tail,m.err,a.peak,device::device_used());
    for(int i=0;i<9;i++)printf("slabtime %d %s %.6f\n",n,parts[i],totals[i]);
    need(m.err==0&&m.first==unsigned(groups),"replay status");
    std::string base=path+"/causal-"+std::to_string(n);
    auto test=device::download(expected,2*count+3);
    memcpy(test.data()+1+2*count,m.seed,32);
    save(base+".ref",test);
    save(base+".bin",device::download(raw,fields+3));
    printf("tape %d %zu %zu\n",n,size_t(fields+3)*16,test.size()*16);
    fflush(stdout);
}
