// Mac control for the actual support passed to the custom source.
extern "C" void packed(const short* w,const unsigned* offset,unsigned m,int *out){
    constexpr unsigned D=1024, B=298, P=512;
    int table[2048],s[D];
    const unsigned batch=511/m;
    for(unsigned i=0;i<P;i++){
        for(unsigned a=0;a<B;a+=batch){
            for(unsigned k=0;k<D;k++)s[k]=0;
            for(unsigned b=a;b<B && b<a+batch;b++){
                for(unsigned k=0;k<D;k++){
                    int x=w[(b*P+i)*D+k],hi=(x+64)>>7;
                    table[k]=x+(65536-128)*hi;
                    table[k+D]=-table[k];
                }
                for(unsigned j=0;j<m;j++){
                    unsigned base=offset[b*m+j];
                    for(unsigned k=0;k<D;k++)s[k]+=table[(base+k)&2047];
                }
            }
            for(unsigned k=0;k<D;k++){
                int lo=short(s[k]);
                out[2*i*D+k]+=lo;out[(2*i+1)*D+k]+=(s[k]-lo)/65536;
            }
        }
    }
}
