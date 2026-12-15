#ifdef __CUDA__
// I0257. Two observed head reads and validity of their additional digits.
GPU void decisionD(const I *x,const I *z,const int *winner,const I *top,short *w,int *flag){
    int s=by_index(),i=bx()*256+lane();
    w+=U(s*tn+133)*N;
    if(i<202048){
        I v=top[s],a=z[s*202048+i],cap=42928701440LL;
        if(v>cap||v< -cap||a>cap||a< -cap){badT(flag);return;}
        I loss=v-a-(i<winner[s]?1:0);
        if(loss<0||loss>=(1LL<<37)||(i==winner[s]&&loss)){badT(flag);return;}
        for(int k=0;k<37;k++)w[k*(1<<18)+i]=(loss>>k)&1;
    }
    if(i<5120){
        I y=x[s*5120+i];
        if(y>2047||y< -2047){badT(flag);return;}
        for(int j=0;j<11;j++)w[37*(1<<18)+(8192*(j+(y<0?11:0)))+i]=((y<0?-y:y)>>j)&1;
    }
}
DEV E blockD(const E *v,int f,int t,int k){
    return v[f]*v[1024*k+t]+v[1024+f]*v[1024*(k+1)+t]-v[2048+f]*v[1024*(k+2)+t];
}
GPU void setupD(const short *w,const E *pub,const E *mix,E *a){
    int s=by_index(),i=bx()*256+lane(),f=i&1023,t=i>>10;
    w+=U(s*tn+133)*N+i;
    pub+=s*13*1024;mix+=10*s;
    a+=U(s)*30*N+i;
    E x=blockD(pub,f,t,5),y=blockD(pub,f,t,8)+pub[3072+f]*pub[11264+t];
    E bit=pub[4096+f]*pub[12288+t];
    for(int j=0;j<10;j++){
        a[(3*j)*N]=wordT(w[j*N]);
        a[(3*j+1)*N]=j<9?scale(x,1LL<<(4*j)):y;
        a[(3*j+2)*N]=bit*mix[j];
    }
}
GPU void evalD(const E *data,int n,int degree,const E *partial,int count,E *out){
    SHARED E scratch[256];
    int s=by_index()/degree,k=by_index()%degree,id=lane();
    E sum={};
    if(partial){
        for(int j=id;j<count;j+=256)sum=sum+partial[by_index()*count+j];
    }else{
        data+=s*30*n;
        for(int j=bx()*256+id;j<n/2;j+=width()*256){
            const E *row=data+2*j;
            for(int h=0;h<30;h+=3){
                E v=pairT(row,h,n,k),a=pairT(row,h+1,n,k),b=pairT(row,h+2,n,k);
                sum=sum+v*(a+b*(v-tOne));
            }
        }
    }
    scratch[id]=sum;
    for(int h=128;h;h>>=1){sync();if(id<h)scratch[id]=scratch[id]+scratch[id+h];}
    if(!id)out[by_index()*width()+bx()]=scratch[0];
}
#endif
