// Reuse the sorted unique vector but keep the exterior under the early root.
// The last entry is an INT_MAX sentinel. Empty sides repeat valid keys.
G void split_exterior(Trace x,const int* a,const int* count,Mail* m){
    int n=*count-1,l=0,r=n;
    x.ntail[0]=x.ntail[1]=x.ntail[2]=0;
    if(n<0||n>DICT||(n&&(a[0]<-(1<<30)||a[n-1]>(1<<30)))){bad(&m->err,52);return;}
    while(l<r){int j=(l+r)/2;if(a[j]<0)l=j+1;else r=j;}
    if(l>NEG||n-l>SL){bad(&m->err,52);return;}
    x.ntail[1]=l;x.ntail[2]=n-l;
}
G void fill_exterior(Shape h,Trace x,const int* a){
    auto word=x.word+WORDS*h.m;
    for(int i=gid();i<DICT;i+=stride()){
        bool pos=i>=NEG;
        int j=pos?i-NEG:i;
        int g=pos?(j<x.ntail[2]?a[x.ntail[1]+j]:ABOVE):(j<x.ntail[1]?a[j]:-BELOW-1);
        x.tails[i]=g;
        int v=pos?(g+4096)/8192:0;
        int b=pos?v-513:-BELOW-1-g;
        word[i]=W(b);
        word[i+DICT]=W(b>>16);
        if(pos){
            int w=(g+512)/1024,y=w-8*v+4,e=g+512-1024*w,d=1024*y+e-512;
            word[32*SL+j]=W(y);word[33*SL+j]=W(e);
            word[34*SL+j]=W(1023-e);
            word[35*SL+j]=W(d);word[36*SL+j]=W(8191-d);
        }
    }
}
G void seal_exterior(Shape h,Trace x,void* data){
    for(int i=gid();i<(h.width()-h.count_end())*h.m;i+=stride())
        write_root_word(data,h.narrow,h.count_end()*h.m+i,x.exterior(i,h.m));
}
