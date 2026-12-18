// Joined probe column. A nonzero flag suppresses no key, even on a vacant slot.
struct Column {
    int high{},start{};
    const E *r{},*alpha{},*unit{},*point{},*g{},*rho{};
};
G void column_tags(E* a,const E* values,const E* t,const E* r,Mail* mail){
    int i=threadIdx.x;
    if(i<DB){
        E v{};
        if(PROJECTED){
            #pragma unroll
            for(int j=1;j>=0;j--){
                E y{};
                #pragma unroll
                for(int k=3;k>=0;k--)y=times(y,65536)+values[8*i+4*j+k]+num(32768);
                v=MARK*v+y;
            }
            a[i]=neg(v);
        }else a[i]=t[i];
    }
    if(!i){
        E theta=chi(r,BITS,DICT-1);
        a[DB]=zero(theta)?E{}:ONE;
        a[DB+1]=zero(theta)?ONE:reciprocal(theta,&mail->err);
    }
}
G void dictionary_sites(E* sites,Shape h,Trace x,Column col,const E* eq){
    int n=Alphabet::count(h,x);
    for(int i=gid();i<DB*DICT;i+=stride()){
        if(i>=n)continue;
        sites[2*i]=i<GAP?MARK+num(i):num(Alphabet::key(h,x,i-GAP));
        sites[2*i+1]=col.alpha[i/DICT]*col.unit[1]*eq[i%DICT];
    }
}
G void weight_tag(E* v,const E* w,const E* unit){*v=zero(*unit)?E{}:*w;}
