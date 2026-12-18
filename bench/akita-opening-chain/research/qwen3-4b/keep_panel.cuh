// I0746. Stage audit. Coefficients are fixed independently of the proof draws.
struct Record {
    int n;
    S *q,*k;
    E *value,*a,*b;
    int* shift;
    I* check;
    D int vi(int h,int t)const{return h*n+t;}
    D I dot(int h,int t,int u)const{
        I z=0;
        #pragma unroll 8
        for(int j=0;j<128;j++)z+=I(q[size_t(vi(h,t))*128+j])*k[vi(h/4,u)*128+j];
        return z;
    }
};
D U scramble(U x){
    x=(x^(x>>30))*0xbf58476d1ce4e5b9ULL;
    x=(x^(x>>27))*0x94d049bb133111ebULL;
    return x^(x>>31);
}
D E fixed_coeff(U i){
    U a=scramble(4*i+1),b=scramble(4*i+3);
    return {a>=modulus?a-modulus:a,b>=modulus?b-modulus:b};
}
D I fingerprint(int g,int k){return U32(scramble((U(g)<<32)|U32(k)));}
G void keep_panel(Record r,int l,int panel,const double* q,const double* k,const double* v,Mail* mail){
    int i=blockIdx.x,j=threadIdx.x,h=l*32+i/T,t=panel*T+i%T,p=r.vi(h,t);
    int a=i*128+j;
    if(q[a]!=double(S(q[a]))||k[a]!=double(S(k[a])))bad(&mail->err,81);
    r.q[size_t(p)*128+j]=S(q[a]);
    if(!(h%4))r.k[r.vi(h/4,t)*128+j]=S(k[a]);
    E value=all(times(fixed_coeff(100000000+h*128+j),I(v[a])));
    if(!j){
        E slope=fixed_coeff(2*p);
        r.value[p]=value;
        r.b[p]=slope;r.a[p]=ONE+fixed_coeff(2*p+1)-slope*value;
    }
}
