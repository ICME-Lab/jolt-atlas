// I0264. The first 20 rows carry start IDs. The next ten store the two low slacks.
// Only r, e, the two upper bytes and selector bits remain in the signed trace.
constexpr int halfA=1<<19,nh=64*1024;
DEV int startA(int x){
    if(x<295296)return x>>4;
    int q=(x-295296)>>15;
    return 18456+(q<32726?q:32726);
}
DEV int lowerA(int id){return id<18456?16*id:id==51182?1072660737:295296+(id-18456)*32768;}
DEV int atA(int h,int i,int c){return (h>>3)*N+i*1024+(h&7)*128+c;}
DEV int atV(int h,int i,int c){return i*1024+(h/5)*128+c;}
DEV int rectA(int h,int j){return h*halfA+j;}
DEV int posA(int i,int j,int p){return i>=512&&j==p?i:j;}
DEV int adrA(const short *w,int i,int h){
    int p=0;
    for(int b=0;b<10;b++)p+=w[193*N+i*1024+64*b+h]<<b;
    return p;
}
DEV int gapA(int x,int y,const int *table,short *index,short *rem){
    if(x<0||x>1072693504)return 1;
    int a=startA(x),r=x-lowerA(a);
    if(r<0||r>32767||(y&&r>=16)||table[4*(a+48224)+2]!=y)return 1;
    *index=short(a-32768);
    *rem=short(r);
    return 0;
}
DEV int slackA(I z,I n,I o,short *lo,short *hi){
    I H=2*n+z-2*z*o,J=2*z-1-H;
    if(z<4096||z>4194304||H<0||J<0||H>=8388608||J>=8388608)return 1;
    lo[0]=short(H&32767);lo[5*N]=short(J&32767);
    hi[0]=short(H>>15);hi[5*N]=short(J>>15);
    return 0;
}
#ifdef __CUDA__
GPU void encodeA(int g,const I *s,const I *m,const I *e,const I *p,
                 const int *table,short *index,short *rem,short *select,int *flag){
    int j=bx()*256+lane(),h=5*g+by_index();
    int r=j>>10,b=j&1023,i=b<=r?r:1023-r;
    int x=i*5+by_index(),k=p[x];
    if(k>i||k<0||s[1024*x+k]!=m[x]){badT(flag);return;}
    if(j<1024)select[64*j+h]=short(p[j*5+by_index()]);
    int a=x*1024+posA(i,b<=r?b:1023-b,k);
    int off=rectA(h,j);
    if(gapA(m[x]-s[a],e[a],table,index+off,rem+off))badT(flag);
}
GPU void slackWordsA(int g,const I *z,const I *val,const I *o,short *index,short *rem,int *flag){
    int j=bx()*256+lane(),c=j&127,i=j>>7,h=g*5+by_index();
    int off=atA(h,i,c),x=i*5+by_index();
    if(slackA(z[x],val[x*128+c],o[i*5120+128*h+c],index+20*N+off,rem+20*N+off))badT(flag);
}
GPU void sealA(short *w,const short *index,const short *rem,const short *select,const int *table){
    int s=by_index(),j=bx()*256+lane(),c=j&1023;
    int u=s*30*N+j;
    w+=U(s)*tn*N+j;
    for(int k=0;k<20;k++){
        w[(228+k)*N]=rem[u+k*N];
        w[(248+k)*N]=short(table[4*(48224+32768+index[u+k*N])+2]);
    }
    for(int k=0;k<10;k++)w[(268+k)*N]=rem[u+(20+k)*N];
    if(c<640)w[193*N]=short((select[s*nh+64*(j>>10)+(c&63)]>>(c>>6))&1);
}
GPU void keysA(const short *w,const short *index,const int *lut,int *keys){
    int s=by_index(),j=(bx()&4095)*256+lane(),k=bx()>>12;
    w+=U(s)*tn*N+j;
    index+=s*30*N+j;
    keys+=U(s)*leaves+j;
    keys[k*N]=48224+32768+index[k*N];
    keys[(20+k)*N]=lut[w[(248+k)*N]]+w[(228+k)*N];
    if(k<10){
        keys[(40+k)*N]=index[(20+k)*N];
        keys[(50+k)*N]=99407+w[(268+k)*N];
    }
    if(k<4)keys[(60+k)*N]=-1;
}
#endif
// The two mirrored reads have a common head coordinate. Reconstruct the
// dense Q by centered-K dot product with an inclusive and an exclusive scan.
constexpr int spanG=nh*128,spanV=nh*512;
DEV E readKA(const short *w,int h,int i,int c){return wordT(w[184*N+atV(h,i,c)]);}
DEV void columnA(const short *w,const short *sel,const E *f,int h,int c,E *out){
    E lo={},hi={};
    const E *a=f+1024,*mass=a+512;
    E delta=mass[1024+h];
    for(int i=0;i<1024;i++){
        int p=sel[64*i+h];
        E K=readKA(w,h,i,c),P=readKA(w,h,p,c);
        lo=lo+f[i]*K;
        E z=i<512?a[i]*lo:a[1023-i]*(hi+f[1023-p]*(K-P));
        hi=hi+f[1023-i]*K;
        int ix=(1024*h+i)*128+c;
        out[ix]=wordT(w[179*N+atA(h,i,c)]);
        out[spanG+ix]=delta*(mass[i]*P-z);
    }
}
DEV E projectA1(const short *v,const E *f){
    E z={};
    for(int c=0;c<128;c++)z=z+scale(f[c],v[c]);
    return z;
}
DEV E bracketA(const E *z,const E *f,int h,int i,int j){
    E v=z[h*1024+j],o=z[nh+h*1024+i];
    return f[128+i]*(f[1152+h]*(v-o)+f[1192+h]);
}
#ifdef __CUDA__
GPU void scoreA(const short *w,const short *sel,const E *f,E *out){
    int s=by_index(),j=bx()*256+lane();
    columnA(w+U(s)*tn*N,sel+s*nh,f+s*2600,j>>7,j&127,out+s*2*spanG);
}
GPU void projectVA(const short *w,const E *f,E *z){
    int s=by_index(),j=bx()*256+lane(),h=j>>10,i=j&1023;
    f+=s*1232;w+=U(s)*tn*N;z+=s*2*nh+j;
    z[0]=projectA1(w+185*N+atV(h,i,0),f);
    z[nh]=projectA1(w+96*N+atA(h,i,0),f);
}
GPU void valueA(const short *w,const short *sel,const E *f,const E *z,E *out){
    int s=by_index(),j=bx()*256+lane(),h=j>>19;
    int r=(j>>10)&511,b=j&1023,i=b<=r?r:1023-r;
    int p=sel[s*nh+64*i+h];
    out+=s*2*spanV+j;
    out[0]=wordT(w[U(s*tn+248)*N+j]);
    out[spanV]=bracketA(z+s*2*nh,f+s*1232,h,i,posA(i,b<=r?b:1023-b,p));
}
GPU void missingA(const short *sel,const E *f,const E *z,E *out){
    SHARED E work[256];
    int s=by_index(),j=lane();
    E sum={};
    for(int k=j;k<40*512;k+=256){
        int h=k>>9,i=512+(k&511);
        sum=sum+bracketA(z+s*2*nh,f+s*1232,h,i,sel[s*nh+64*i+h]);
    }
    work[j]=sum;
    for(int n=128;n;n>>=1){sync();if(j<n)work[j]=work[j]+work[j+n];}
    if(!j)out[s]=scale(work[0],4096);
}
#endif
// Six scatters indexed by a single hidden p. Columns 2 and 3 repeat even for padded heads.
constexpr int stepA=10*1024+4*40, keyStride=16*nh, rowStride=28*nh;
DEV void directA(const short *w,const E *z,const E *b,const E *f,E *x,int h,int i){
    x[2*nh]=f[8*1024+i];x[3*nh]=f[9*1024+i];
    if(h>=40)return;
    const E *a=f+10*1024+h;
    x[0]=projectA1(w+184*N+atV(h,i,0),b);
    x[nh]=z[1024*h+i];
    x[10*nh]=projectA1(w+179*N+atA(h,i,0),b);
    x[11*nh]=z[nh+1024*h+i];
    x[12*nh]=E{}-a[40]*f[6144+i];
    x[13*nh]=a[80]*f[7168+i];
    x[14*nh]=a[0]*f[i];
    x[15*nh]=E{}-(a[80]*f[4096+i]+a[120]*f[1024+i]);
}
DEV void termsA(const E *f,int h,int i,E &r,E &s,E &v,E &t){
    const E *a=f+10*1024+h;
    r=a[40]*f[2048+i];
    s=a[40]*f[3072+i];
    v=a[120]*f[1024+i];
    t=E{}-a[80]*f[5120+i];
}
DEV void scatterA(const short *sel,const E *f,E *x,int h){
    for(int i=0;i<1024;i++){
        int p=sel[64*i+h];
        E r,s,v,t;
        termsA(f,h,i,r,s,v,t);
        x[4*nh+p]=x[4*nh+p]+r;
        x[5*nh+p]=x[5*nh+p]+s;
        x[6*nh+p]=x[6*nh+p]+s*x[i];
        x[7*nh+p]=x[7*nh+p]+v;
        x[8*nh+p]=x[8*nh+p]+t;
        x[9*nh+p]=x[9*nh+p]+t*x[nh+i];
    }
}
DEV void buildRowA(const short *w,const E *f,const E *z,const E *x,E *out,int h,int i){
    E r={},s={},v={},t={};
    if(h<40)termsA(f,h,i,r,s,v,t);
    E u=z[1024+64+h];
    out[0]=x[0];out[nh]=x[nh];
    out[2*nh]=r*u;out[3*nh]=s*u;out[4*nh]=v*u;out[5*nh]=t*u;
    out[6*nh]=z[i]*z[1024+h];
    out[7*nh]=wordT(h>=40);
    for(int b=0;b<10;b++){
        out[(8+b)*nh]=wordT(w[193*N+1024*i+64*b+h]);
        out[(18+b)*nh]=wordT((i>>b)&1);
    }
}
DEV E cubicA(const E *x){
    return x[0]*(x[12]+x[4])+x[2]*(x[0]*x[5]-x[6])+
           x[1]*(x[13]+x[7])+x[3]*(x[1]*x[8]-x[9])+x[10]*x[14]+x[11]*x[15];
}
DEV E selectedA(const E *x,const E *p){
    E K=p[0],V=p[1],B=p[2],C=p[3],eq=tOne,gt={},mask={},cnt={};
    for(int i=0;i<10;i++){
        E b=x[8+i],y=x[18+i],z=p[4+i];
        eq=eq*selectT(b,z);
        gt=b*(tOne-y)+gt*selectT(b,y);
        mask=mask+p[14+i]*b*(b-tOne);
        cnt=cnt+b;
    }
    E a=K*x[2]+x[3]*B*(K-x[0])+V*x[4]+x[5]*C*(V-x[1]);
    return eq*a+x[6]*(mask+p[24]*gt+p[25]*x[7]*cnt);
}
#ifdef __CUDA__
GPU void keyA(const short *w,const E *z,const E *b,const E *f,E *x){
    int s=by_index(),j=bx()*256+lane();
    directA(w+U(s)*tn*N,z+s*2*nh,b+s*128,f+s*stepA,x+s*keyStride+j,j>>10,j&1023);
}
GPU void scatterKeyA(const short *sel,const E *f,E *x){
    int k=bx()*256+lane(),s=k/40,h=k%40;
    if(s<24)scatterA(sel+s*nh,f+s*stepA,x+s*keyStride+h*1024,h);
}
GPU void rowA(const short *w,const E *f,const E *z,const E *x,E *out){
    int s=by_index(),j=bx()*256+lane();
    buildRowA(w+U(s)*tn*N,f+s*stepA,z+s*1152,x+s*keyStride+j,out+s*rowStride+j,j>>10,j&1023);
}
GPU void messageA(const E *a,const E *p,int n,int degree,const E *old,int blocks,E *out){
    SHARED E work[256];
    int s=by_index()/(degree+1),k=by_index()%(degree+1),i=lane();
    E sum={};
    if(old){
        for(int j=i;j<blocks;j+=256)sum=sum+old[by_index()*blocks+j];
    }else if(degree==3){
        a+=s*16*n;
        for(int j=bx()*256+i;j<n/2;j+=width()*256){
            E x[16];
            #pragma unroll
            for(int h=0;h<16;h++)x[h]=pairT(a+2*j,h,n,k);
            sum=sum+cubicA(x);
        }
    }else{
        a+=s*28*n;
        for(int j=bx()*256+i;j<n/2;j+=width()*256){
            E x[28];
            #pragma unroll
            for(int h=0;h<28;h++)x[h]=pairT(a+2*j,h,n,k);
            sum=sum+selectedA(x,p+s*26);
        }
    }
    work[i]=sum;
    for(int d=128;d;d>>=1){sync();if(i<d)work[i]=work[i]+work[i+d];}
    if(!i)out[by_index()*width()+bx()]=work[0];
}
#else
extern "C" int testA(int x,int y,const int *a,short *w){return gapA(x,y,a,w,w+1);}
extern "C" void keyCheckA(const short *w,const short *sel,const E *z,const E *b,const E *f,const E *guard,E *col,E *a,E *r,int h,int c){
    if(h<40)columnA(w,sel,guard+1152,h,c,col);
    for(int i=0;i<1024;i++)directA(w,z,b,f,a+1024*h+i,h,i);
    if(h<40)scatterA(sel,f,a+1024*h,h);
    for(int i=0;i<1024;i++)buildRowA(w,f,guard,a+1024*h+i,r+1024*h+i,h,i);
}
extern "C" void evalCheckA(const E *a,const E *r,const E *p,E *out){
    out[0]=cubicA(a);out[1]=selectedA(r,p);
}
#endif
