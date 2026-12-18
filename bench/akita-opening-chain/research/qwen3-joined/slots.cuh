// Continue the folded column with the physical tile axis. The directed
// transpose uses the original addressing, including the two mixed reads.
D int read_tile(int rid,bool& mixed){
    int t=rid-GATES;
    int term=t<0?rid:t<3*F?GATES+2*(t/3)+int(t%3>0):rid-F;
    mixed=t>=0&&t<3*F&&t%3;
    return tile_of(term)+(mixed&&t%3==2?6:0);
}
D E selector(const E* data,int rid){return data[3*rid+1]*data[3*rid+2];}
G void slot_products(E* dst,Model m,Projection q,Test a,const E* data,const E* physical){
    int i=gid();
    if(i>=1024)return;
    E v{},k{};
    if(i<M){
        v=physical[i];
        #pragma unroll
        for(int j=0;j<3;j++){
            auto edit=m.c->edits[j];
            if(edit.index/TILE==unsigned(i))
                addto(v,times(q.row[edit.index/K%K]*q.col[edit.index%K],edit.delta));
        }
        if(i<EMB){
            k=selector(data,COARSE+i)+selector(data,RAW+i)+selector(data,read_id(INPUT+i));
        }else{
            int b=(i-EMB)/21,t=(i-EMB)%21;
            if(t<4)k=selector(data,4*b+t);
            else if(t<6)k=selector(data,read_id(VALUE+2*b+t-4));
            else{
                int rid=GATES+9*b+3*(t%3)+(t<9?0:t<15?1:2);
                k=selector(data,rid);
                if((t>=12&&t<15)||t>=18)k=k*(*a.z);
            }
        }
    }
    dst[2*i]=v;dst[2*i+1]=k;
}
G void slot_tags(Projection q,Test a,const E* data,const E* gamma,const E* s,const E* logical){
    int i=gid();
    if(i<READS){
        bool mixed;
        int t=read_tile(i,mixed);
        E w=s[t];
        if(mixed)addto(w,*a.z*s[t+3]);
        q.mix[i]=*gamma*logical[0]*w*data[3*i+2];
    }
    if(i<2*L){
        int t=2*(VALUE+i);
        q.tags[t]=*gamma*q.col[K-1]*s[1023]*q.tags[t];
    }
}
G void slot_dot(E* out,const E* v,const E* r,int n){
    E acc{};
    for(int i=threadIdx.x;i<n;i+=blockDim.x)addto(acc,v[i]*r[i]);
    acc=all(acc);
    if(!threadIdx.x)*out=acc;
}
