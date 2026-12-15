// I0258. Router certificate alongside the low word products.
constexpr int extraLen=1<<17, routerDim=23;
DEV int keyU(int j,int i,int t,const short *w,const int *label){
    w+=t*1024;
    if(!j){
        int e=i&127;
        w+=122*N+e;
        int y=w[256],k=w[384],d=w[512];
        int l=int(w[0])+32768+65536*int(w[N])-8*y;
        switch(i>>7){
            case 0:return y+32768;
            case 1:return 32767-y;
            case 2:return k+2047;
            case 3:return 2047-k;
            case 4:return l;
            case 5:return 7-l;
            case 6:return d;
            default:return label[3*t]-8*k-l-int(e<label[3*t+1]);
        }
    }
    int b=(j-1)%5,xr=w[(124+b)*N+i],m=w[(101+b)*N+i];
    return j<=5?xr+2047:2*(label[3*t+2]*m+32768-65536*xr);
}
DEV E formulaU(const E *x,const E *a){
    E W=x[0],y=x[1],k=x[2],d=x[3];
    E l=W-scale(y,8),score=scale(k,8)+l;
    E before={},same=tOne,check={};
    for(int b=0;b<7;b++){
        E u=x[4+b],z=x[11+b];
        E m=selectT(z,u);
        before=(tOne-u)*z+m*before;same=same*m;
        check=check+a[21+b]*(z*(z-tOne));
    }
    E t=y-k;
    check=check+a[18]*(d*d-t*t)+a[19]*(scale(d,2047)-k*t)+a[20]*same*(x[22]-score);
    E all=a[0]*(y+wordT(32768))+a[1]*(wordT(32767)-y)+a[2]*(k+wordT(2047))
        +a[3]*(wordT(2047)-k)+a[4]*l+a[5]*(wordT(7)-l)+a[6]*d+a[7]*(x[22]-score-before);
    return x[18]*x[19]*all+x[20]*x[21]*check;
}
#ifdef __CUDA__
GPU void recordU(short *w,const int *labels,const I *scores,int *flag){
    int s=by_index(),j=bx()*256+lane(),t=j>>7,i=j&127;
    w+=U(s*tn+122)*N+t*1024+i;
    I W=decodeT(w,49,N),y=W>>3,k=y>2047?2047:y< -2047?-2047:y,d=y>k?y-k:k-y;
    I score=8*k+(W&7);
    labels+=3*(s*1024+t);
    if(y< -32768||y>32639||score!=scores[s*extraLen+j]||
       score>labels[0]-(i<labels[1])||(i==labels[1]&&score!=labels[0]))badT(flag);
    w[256]=short(y);w[384]=short(k);w[512]=short(d);
}
GPU void setupU(const short *w,const E *tab,E *out){
    int s=by_index(),j=bx()*256+lane(),t=j>>7,i=j&127;
    w+=U(s*tn+122)*N+t*1024;
    tab+=s*3328;
    out+=U(s*routerDim)*extraLen+j;
    out[0]=wordT(decodeT(w+i,49,N));
    for(int b=0;b<3;b++)out[(1+b)*extraLen]=wordT(w[(2+b)*128+i]);
    for(int b=0;b<7;b++){
        out[(4+b)*extraLen]=wordT((i>>b)&1);
        out[(11+b)*extraLen]=wordT(w[128+b]);
    }
    out[18*extraLen]=tab[i];out[19*extraLen]=tab[256+t];
    out[20*extraLen]=tab[128+i];out[21*extraLen]=tab[1280+t];out[22*extraLen]=tab[2304+t];
}
GPU void evalU(const E *data,const E *ctrl,int n,int degree,const E *prev,int count,E *out){
    SHARED E scratch[256];
    int s=by_index()/degree,k=by_index()%degree,id=lane();
    E sum={};
    if(prev){
        for(int j=id;j<count;j+=256)sum=sum+prev[by_index()*count+j];
    }else{
        data+=s*routerDim*n;
        for(int j=bx()*256+id;j<n/2;j+=width()*256){
            E x[routerDim];
            #pragma unroll
            for(int b=0;b<routerDim;b++)x[b]=pairT(data+2*j,b,n,k);
            sum=sum+formulaU(x,ctrl+s*controls+111);
        }
    }
    scratch[id]=sum;
    for(int h=128;h;h>>=1){sync();if(id<h)scratch[id]=scratch[id]+scratch[id+h];}
    if(!id)out[by_index()*width()+bx()]=scratch[0];
}
#else
extern "C" int keyRowU(int j,int i,int t,const short *w,const int *label){return keyU(j,i,t,w,label);}
extern "C" void fieldU(const E *x,const E *a,E *v){*v=formulaU(x,a);}
#endif
