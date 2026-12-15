// The same width flag is read by the two distinct table rows.
struct SliceK {int a,j,c,r;};
DEV SliceK encodeK(int g,bool v){
    int q=v?g:g>>11;
    int j=(q< -2048||q>=2048);
    int a=j?(q&~3):q;
    return {a,j,q>2047?2047:q< -2047?-2047:q,g-(v?1:2048)*a};
}
DEV int startK(int a){
    return a< -2048?98900+(a+32768)/4:a<2048?106580+a+2048:110676+(a-2048)/4;
}
DEV int partK(int j,int r,bool v){
    return v?128564+j+r:118324+2048*j+r;
}
DEV bool validK(int g,SliceK a,bool v,const int *table){
    int m=v?1:2048;
    if(a.a< -32768||a.a>=32640||a.r<0||a.r>=m*(1+3*a.j)||a.a*m+a.r!=g)return false;
    const int *p=table+4*startK(a.a),*r=table+4*partK(a.j,a.r,v);
    return p[0]==2&&p[1]==a.a&&p[2]==a.j&&p[3]==a.c&&r[0]==3+v&&r[1]==a.r&&r[2]==a.j&&r[3]==0;
}
#ifdef __CUDA__
GPU void checkK(short *w,const short *ref,const int *table,int *flag){
    int s=by_index(),k=bx()>>12,i=(bx()&4095)*256+lane();
    bool v=k==6;
    w+=U(s)*tn*N+i;
    I word=decodeT(w+2*k*N,k,N);
    int m=v?1:2048;
    if(word< -32768*m||word>=32640*m){badT(flag);return;}
    SliceK a=encodeK(int(word),v);
    ref+=s*14*N+(i>>10)*7168+k*1024+(i&1023);
    if(!validK(int(word),a,v,table)||(v?word:word>>11)!=ref[0]||a.c!=ref[7*N]){badT(flag);return;}
    w[2*k*N]=short(a.a);
    w[(v?178:2*k+1)*N]=short(a.j);
    w[(179+k)*N]=short(a.c);
    w[(186+k)*N]=short(a.r);
}
#else
extern "C" int testK(const int *raw,int m){
    for(int g=-32768*m;g<32640*m;g++){
        SliceK a=encodeK(g,m==1);
        int q=(g+32768*m)/m-32768;
        if(!validK(g,a,m==1,raw)||a.c!=(q>2047?2047:q< -2047?-2047:q)||
            a.j!=(q< -2048||q>=2048))return g+32768*m;
    }
    return -1;
}
#endif
