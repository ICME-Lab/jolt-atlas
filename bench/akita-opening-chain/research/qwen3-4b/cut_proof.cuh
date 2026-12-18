// I0746 and I0209. Only the application fraction trees are proved here.
// An independent linear-time GPU check supplies the endpoints to the reader.
struct Slab {
    Record r;
    int heads,groups,width,diag;
    double *q,*k,*dot;
    U32 *count;
    Bins bins;
    S *signed_table;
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
// Hash the centered 16-bit limb table at fixed high addresses.
G void digest_pieces(const void* table,int span,U* pieces){
    int i=gid()/32;
    U h=sponge<1>(tag8("Q4Chunk1"),static_cast<const B*>(table)+i*span,span,6);
    if(lane()<4)pieces[4*i+lane()]=h;
}
G void root_digest(Slab a,const U* pieces,U* dest){
    int l=lane();
    U v=sponge<3>(l==0?tag8("Q4Caus02"):l==1?U(a.r.n):U(a.groups+1),pieces,32768,6);
    if(l<4)a.mail->seed[l]=dest[l]=v;
}
// Check the low MLE using the retained inputs directly. No
// reference path reads the regenerated score panel or the GKR heap.
G void reference_rows(Slab a,const E* keys,const E* times_eq,const E* heads,
                      const E* marks,E* part){
    int j=threadIdx.x,h=blockIdx.x,n=a.r.n,group=h/a.heads;
    keys+=group*n;times_eq+=group*(n/2);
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
            addto(w,p*((r.a[row]+marks[group])*b+r.b[row]*(upper?v0:v1)));
            if(!upper){addto(mass1,back);addto(v1,back*r.value[row]);}
        }
    }
    dots=all(dots);
    if(!j){
        part[blockIdx.x]=(shift-dots)*heads[blockIdx.x];
        part[blockIdx.x+A]=w*heads[blockIdx.x];
    }
}
G void reference_diagonal(Slab a,const E* time,const E* heads,const E* marks,E* part){
    int h=blockIdx.x,n=a.r.n;
    E u{},w{};
    for(int t=threadIdx.x;t<n/2;t+=blockDim.x){
        int row=h*n+t;
        I x=I(a.r.shift[row])-a.r.dot(h,t,t);
        addto(u,times(time[t],x));
        addto(w,time[t]*(a.weight(h,t,t)+marks[a.groups]));
    }
    u=all(u);w=all(w);
    if(!threadIdx.x){
        part[h]=heads[h]*u;
        part[h+A]=heads[h]*w;
    }
}
G void check_endpoint(Slab a,const E* part,const E* heads,int active,int capacity,const E* z,bool diag){
    E key{},weight{};
    int index=diag?a.groups:int(blockIdx.x);
    int off=diag?0:index*active;
    for(int i=threadIdx.x;i<active;i+=blockDim.x){
        addto(key,part[off+i]);addto(weight,part[off+i+A]);
    }
    for(int i=active+threadIdx.x;i<capacity;i+=blockDim.x)addto(key,heads[i]*(*z-ONE));
    key=all(key);weight=all(weight);
    if(!threadIdx.x){
        a.expected[index*2]=key;a.expected[index*2+1]=weight;
    }
}
G void store_tree(Slab a,const E* data,int fields){
    for(int i=gid();i<fields;i+=stride())a.records[fields*a.index()+i]=data[i];
}

// I0748. The upper heap has exactly the same width as a local heap.
D E lane_down(E x,int step,int width){
    return {__shfl_down_sync(FULL,x.c0,step,width),__shfl_down_sync(FULL,x.c1,step,width)};
}
template<int Cut>
G void cut_cells(Slab a,E* out,const E* pole,const E* marks){
    constexpr int P=1<<Cut,W=P<32?P:32;
    int n=a.r.n,half=n/2,m=a.width/P;
    for(int cell=gid()/W;cell<m;cell+=stride()/W){
        E x{},y=ONE;
        #pragma unroll 1
        for(int j=lane()%W;j<P;j+=W){
            int i=cell*P+j;
            int h=a.base()+i/(n*half),t=i/n%half+half,k=i%n;
            if(k>t){k=n-1-k;t=n-1-t;}
            E d=*pole-num(a.gap(h,t,k)),w=a.weight(h,t,k)+marks[a.index()];
            x=x*d+y*w;y=y*d;
        }
        #pragma unroll
        for(int b=W/2;b;b>>=1){
            E r=lane_down(x,b,W),s=lane_down(y,b,W);
            if(lane()%W<b){x=x*s+y*r;y=y*s;}
        }
        if(!(lane()%W)){
            int i=2*(m*a.index()+cell);
            out[i]=x;out[i+1]=y;
        }
    }
}
G void neutral(E* out,int n){
    for(int i=gid();i<n;i+=stride()){out[2*i]=E{};out[2*i+1]=ONE;}
}
G void boundary(E* y,const E* cut,const E* eq,int count){
    E v[4]{};
    for(int j=gid();j<count;j+=stride()){
        E e=eq[j];
        #pragma unroll
        for(int k=0;k<4;k++)addto(v[k],e*cut[4*j+k]);
    }
    sums(v,y+4*blockIdx.x);
}
G void keep_point(Slab a,E* out,const E* end,int d){
    if(threadIdx.x<d)out[d*a.index()+threadIdx.x]=end[threadIdx.x];
}
G void row_factors(E* plane,const E* points,int d,int offset,int bits,int size){
    for(int i=gid();i<size*(1<<bits);i+=stride()){
        plane[i]=chi(points+(i>>bits)*d+offset,bits,i&((1<<bits)-1));
    }
}
G void pack_slots(Slab a,int count){
    for(int i=gid();i<count*GAP;i+=stride()){
        int j=i/GAP,k=i%GAP;
        U32 v=0;
        if(j>=count-4){
            E u=a.bins.at(k);
            int b=j-(count-4);
            v=U32((b<2?u.c0:u.c1)>>(32*(b&1)));
        }else if(j<=a.groups)v=a.count[i];
        a.signed_table[2*j*GAP+k]=S(int(W(v))-32768);
        a.signed_table[(2*j+1)*GAP+k]=S(int(v>>16)-32768);
    }
}
D U32 load_count(Slab a,int j,int k){
    U32 x=32768+int(a.signed_table[2*j*GAP+k]);
    U32 y=32768+int(a.signed_table[(2*j+1)*GAP+k]);
    return x|(y<<16);
}
G void masks(E* marks,int k,const E* coin){
    int i=gid();if(i<1<<k)marks[i]=coin[1]*chi(coin+2,k,i);
}
G void slot_sum(Slab a,int count,const E* pole,const E* marks,E* partial){
    int i=gid();
    auto limb=[&](int j){return U(load_count(a,count-4+j,i));};
    E v{limb(0)|(limb(1)<<32),limb(2)|(limb(3)<<32)};
    if(v.c0>=modulus||v.c1>=modulus)bad(&a.mail->err,85);
    for(int j=0;j<count-4;j++)addto(v,times(marks[j],load_count(a,j,i)));
    auto x=reciprocal(*pole-num(i),&a.mail->err);
    E z=all(v*x);
    if(!threadIdx.x)partial[blockIdx.x]=z;
}

inline void experiment(Program& p,const Blas& gemm,Record rec,const std::string& path){
    auto& a=p.a;auto s=p.s;
    int n=rec.n,h=n==T?128:(1<<28)/(n*n/2),groups=A/h,d=bits(n);
    int width=h*n*(n/2),diag=ceil2(A*(n/2)),depth=bits(width);
    int count=groups+1,slots=ceil2(count+4),k=bits(slots),low=depth-k,cells=width/slots;
    need(slots==ceil2(groups)&&groups+1<=slots-4&&k<=10,"slot capacity");
    auto field_count=[](int n){int b=bits(n);return b*b+2*b+3;};
    int top=field_count(width),tail=field_count(diag),pitch=4+k*(2*depth-k+2);
    int fields=top+groups*pitch+tail;
    auto raw=a.get<E>(fields+3);
    auto expected=a.get<E>(2*count+3);
    auto table=a.get<S>(size_t(slots)*2*GAP);
    auto hits=a.get<U32>(size_t(count)*GAP);
    auto data=a.get<Word>(4*GAP);
    Slab f{rec,h,groups,width,diag,
        a.get<double>(h*n*128),a.get<double>(h*n*128),a.get<double>(2*width),
        hits,Bins{data,false},table,raw+3+top,expected+1,p.mail};
    auto pieces=a.get<U>(4*1024);
    auto proof=p;
    proof.fields=raw+2;proof.coins=a.get<E>(64);
    proof.started=true;
    const E* pole=nullptr;
    auto marks=a.get<E>(slots);
    auto scratch=a.get<E>(GAP/256);
    device::Capture project,add,small,commit,reference,step,check,root,small_root,make_cells,upper,low_test;
    project.build(s,[&]{
        inflate<<<blocks(h*n*128),256,0,s>>>(f);
        gemm.product(h,n,n,128,true,f.k,f.q,f.dot);
    });
    add.build(s,[&]{sites<false,true><<<32768,256,0,s>>>(f,nullptr,nullptr,nullptr);});
    small.build(s,[&]{sites<true,true><<<blocks(diag),256,0,s>>>(f,nullptr,nullptr,nullptr);});
    check.build(s,[&]{check_scores<<<h*n,256,0,s>>>(f);});
    step.build(s,[&]{advance_slab<<<1,1,0,s>>>(f.mail);});
    commit.build(s,[&]{
        pack_slots<<<32768,256,0,s>>>(f,slots);
        digest_pieces<<<128,256,0,s>>>(table,4*slots*(GAP/1024),pieces);
        root_digest<<<1,32,0,s>>>(f,pieces,reinterpret_cast<U*>(raw));
        pole=price<22>(proof,k+2);
        masks<<<blocks(slots),256,0,s>>>(marks,k,pole);
    });
    reference.build(s,[&]{
        slot_sum<<<GAP/256,256,0,s>>>(f,slots,pole,marks,scratch);
        p.total<1>(expected,scratch,GAP/256);
    });
    auto points=a.get<E>(depth*groups);
    auto witnesses=a.get<E>(2*A);
    auto packet=a.get<E>(pitch);
    E* diagonal_point=a.get<E>(32);
    {
        Scope phase(a);
        auto heap=a.get<E>(size_t(4)*width);
        auto leaves=heap+2*width;
        auto part=a.get<E>(4*32768);
        auto ok=[](Program& b,int want){
            need(b.nf==want&&b.nc<=4096&&b.nf==b.absorbed,"field accounting");
        };
        auto head=p;head.started=true;head.fields=raw+3;head.coins=a.get<E>(4096);
        auto b=p;b.started=true;b.fields=packet;b.coins=a.get<E>(4096);
        auto foot=p;foot.started=true;foot.fields=f.records+groups*pitch;
        auto diagCoins=a.get<E>(4096);
        foot.coins=diagCoins;
        E *shared=nullptr,*eq=nullptr;
        make_cells.build(s,[&]{
            if(k==4)cut_cells<4><<<32768,256,0,s>>>(f,leaves,pole,marks);
            if(k==6)cut_cells<6><<<32768,256,0,s>>>(f,leaves,pole,marks);
            if(k==8)cut_cells<8><<<32768,256,0,s>>>(f,leaves,pole,marks);
            if(k==10)cut_cells<10><<<32768,256,0,s>>>(f,leaves,pole,marks);
        });
        upper.build(s,[&]{
            int used=groups*cells;
            neutral<<<blocks(width-used),256,0,s>>>(leaves+2*used,width-used);
            shared=descend<2>(head,heap,depth);
            eq=head.eq(shared+1,low-1);
            ok(head,top);
        });
        root.build(s,[&]{
            sites<false,false><<<32768,256,0,s>>>(f,leaves,pole,marks);
            for(int j=depth-1;j>=low;j--){
                int m=1<<j;
                ascend<2><<<blocks(m),256,0,s>>>(heap+2*m,heap+4*m,m);
            }
            int grid=blocks(cells/2);
            boundary<<<grid,256,0,s>>>(part,heap+2*cells,eq,cells/2);
            b.total<4>(b.emit(4),part,grid);
            auto end=shared;
            for(int j=low;j<depth;j++){
                auto tag=b.draw();
                end=descend_layer<2>(b,heap,end,j,tag,true);
            }
            ok(b,pitch);
            keep_point<<<1,32,0,s>>>(f,points,end,depth);
            store_tree<<<blocks(pitch),256,0,s>>>(f,packet,pitch);
        });
        small_root.build(s,[&]{
            sites<true,false><<<blocks(diag),256,0,s>>>(f,heap+2*diag,pole,marks);
            auto end=descend<2>(foot,heap,bits(diag));
            ok(foot,tail);
            copy(foot,diagonal_point,end,bits(diag));
        });
    }
    {
        Scope phase(a);
        low_test.build(s,[&]{
            auto factors=[&](int off,int bits){
                auto dst=a.get<E>(groups<<bits);
                row_factors<<<blocks(groups<<bits),256,0,s>>>(dst,points,depth,off,bits,groups);
                return dst;
            };
            auto keys=factors(0,d),times=factors(d,d-1),heads=factors(2*d-1,bits(h));
            reference_rows<<<A,128,0,s>>>(f,keys,times,heads,marks,witnesses);
            check_endpoint<<<groups,256,0,s>>>(f,witnesses,heads,h,h,pole,false);
            auto t=p.eq(diagonal_point,d-1),u=p.eq(diagonal_point+d-1,bits(ceil2(A)));
            reference_diagonal<<<A,256,0,s>>>(f,t,u,marks,witnesses);
            check_endpoint<<<1,256,0,s>>>(f,witnesses,u,A,ceil2(A),pole,true);
        });
    }
    std::vector<cudaEvent_t> markers(groups*7+20);
    std::vector<int> labels;
    for(auto& ev:markers)GPU(cudaEventCreate(&ev));
    const char* parts[]={"reset","scores","bins","forward_test","digest","table_test",
                        "rescore","cells","upper","third","trees","endpoint_test"};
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
        make_cells.run(s);step.run(s);mark(7);
    }
    upper.run(s);mark(8);
    reset_slab<<<1,1,0,s>>>(f.mail);
    for(int j=0;j<groups;j++){
        project.run(s);mark(9);
        root.run(s);step.run(s);mark(10);
    }
    small_root.run(s);mark(10);
    low_test.run(s);mark(11);
    GPU(cudaStreamSynchronize(s));
    double totals[12]{};
    for(size_t j=1;j<labels.size();j++){
        float dt;GPU(cudaEventElapsedTime(&dt,markers[j-1],markers[j]));
        totals[labels[j]]+=dt;
    }
    for(auto& ev:markers)GPU(cudaEventDestroy(ev));
    auto m=device::download(f.mail,1)[0];
    printf("slabs %d %d %d %d %d %d %d %u %zu %zu\n",n,h,groups,width,diag,pitch,tail,m.err,a.peak,device::device_used());
    for(int i=0;i<12;i++)printf("slabtime %d %s %.6f\n",n,parts[i],totals[i]);
    need(m.err==0&&m.first==unsigned(groups),"replay status");
    std::string base=path+"/causal-"+std::to_string(n);
    auto test=device::download(expected,2*count+3);
    memcpy(test.data()+1+2*count,m.seed,32);
    save(base+".ref",test);
    save(base+".bin",device::download(raw,fields+3));
    printf("tape %d %zu %zu\n",n,size_t(fields+3)*16,test.size()*16);
    fflush(stdout);
}
