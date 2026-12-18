// Coefficients on the 34 source slices. All constants are on the reader side.
G void exterior_columns(Shape h,Forms f,E* out){
    auto q=f.o.column;
    auto weight=[&](int i){return f.r.coeff(WORDS+i/h.m,i%h.m,h);};
    E l=*q.rho*q.alpha[25];
    for(int i=gid();i<(h.width()-h.count_end())*h.m;i+=stride()){
        E v{};
        if(i<34*SL){
            int s=i/SL,j=i%SL,k=s<32?i%DICT:NEG+j;
            E a=*q.g*chi(q.point+BITS,q.high,q.start+25)*chi(q.point,BITS,k);
            E y=l*chi(q.r,BITS,NEG+j);
            v=weight(i);
            if(s<32){
                E b=k<NEG?neg(a):times(a,8192)+y*(ONE+times(*f.a.z,8));
                addto(v,s<16?b:times(b,65536));
            }else{
                E d=weight(35*SL+j)-weight(36*SL+j);
                if(s==32)addto(v,times(a+d,1024)+y*(*f.a.z));
                else addto(v,a+d-weight(34*SL+j));
            }
        }
        out[trace_slot(h,h.count_end()*h.m+i)]=v;
    }
}
