extern "C" void packed(const short* w,const unsigned* ofs,unsigned m,int* out,unsigned bits) {
    constexpr unsigned D=256,P=2048;
    for(unsigned i=0;i<P;i++){
        int *p=out+i*D,win[512];
        for(unsigned b=0;b<298;b++){
            for(unsigned k=0;k<D;k++){
                int x=w[(b*P+i)*D+k], y=bits==8 ? static_cast<signed char>(x) : x;
                win[k]=y;win[k+D]=-y;
            }
            for(unsigned j=0;j<m;j++){
                unsigned start=ofs[b*m+j];
                for(unsigned k=0;k<D;k++)p[k]+=win[(start+k)&511];
            }
        }
    }
}
