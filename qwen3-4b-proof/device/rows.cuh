#pragma once
#include "matrix.cuh"

namespace q4 {
constexpr int AXES=17,SPACE=1<<AXES,NC=47,NREAD=32;
struct RowCheck {
    const E *tests,*z,*rho,*eta;
    const E *axis,*tags,*limbs;
};
D W get_word(Trace x,int u,int j){return W(x.ordinary(0,limb_site(j,u)));}
D I side(Trace x,int u,int j){
    return get_word(x,u,j)+I(BASE)*get_word(x,u,j+1)+(I(1)<<20)*get_word(x,u,j+2);
}
D I short_word(Trace x,int u,int j){return get_word(x,u,j)+511*get_word(x,u,j+1);}
D I quad_word(Trace x,int u,int j){
    return get_word(x,u,j)+I(BASE)*get_word(x,u,j+1)
           +(I(1)<<32)*get_word(x,u,j+2)+(I(1)<<44)*get_word(x,u,j+3);
}
G void scalar_rows(E* data,Trace x,Ranges r,Prefix p,const E* probe){
    for(int u=gid();u<SPACE;u+=stride()){
        E w[NC]{};
        if(u<ROWS){
            int s=u/T,t=u%T;
            const auto& d=x.dirs[u];
            bool ok=regular(d);
            for(int j=0;j<16;j++)w[j]=num(get_word(x,u,j));
            w[16]=num(ok?d.d:0);
            U inv=0;
            for(int k=0;k<4;k++)inv|=U(get_word(x,u,19+k))<<(16*k);
            w[17]={inv,0};
            w[18]=num(get_word(x,u,23)+1024*get_word(x,u,24));
            w[19]=num(quad_word(x,u,25));w[20]=num(quad_word(x,u,29));
            for(int i=0;i<2;i++){
                w[21+4*i]=num(short_word(x,u,33+10*i));w[22+4*i]=num(short_word(x,u,35+10*i));
                w[23+4*i]=num(side(x,u,37+10*i));w[24+4*i]=num(side(x,u,40+10*i));
            }
            E sc{},guard{};
            for(int j=0;j<5;j++){
                int i=WIDE+5*s+j;
                addto(sc,r.plane[i]+r.plane[i+365]);addto(guard,r.plane[i+365]);
            }
            E tr=r.time[1][t];
            w[32]=num(ok);w[33]=num(ok?0:d.beta());
            w[34]=num(ok?0:d.d);w[35]=num(ok?0:d.d/2);
            w[36]=times(tr,d.alpha());w[37]=tr;w[38]=tr*sc;
            w[40]=tr*guard;w[41]=p.row[u];w[42]=p.level[s]*p.time[t];
            w[44]=num(ok?I(H)<<((s&1)?16:20):0);w[45]=num(ok?((s&1)?168428799LL:2686977279LL):0);
            w[46]=ONE;
        }
        w[43]=probe[u];
        for(int i=0;i<NC;i++)data[i*SPACE+u]=w[i];
    }
}
// The same three projected rows suffice for both prefix terminals and
// the virtual-digit contribution to range. The extra bank stays sparse.
G void channel_rows(E* data,Trace x,Ranges r,Prefix p){
    int u=blockIdx.x,s=u/T,t=u%T,j=threadIdx.x;
    E ch{},lh{},lc{},dc{};
    const auto& d=x.dirs[u];
    for(int i=0;i<5;i++){
        int a=5*s+i,k=K*i+j,idx=a*M+t*K+j;
        E lambda=(r.plane[WIDE+a]+r.plane[WIDE+365+a])*r.lane[1][j];
        I h=x.read(0,idx)+d.delta(k);
        addto(ch,times(p.channel[k],h));addto(lh,times(lambda,h));
        addto(lc,times(lambda,x.ordinary(365,idx)));addto(dc,lambda*p.channel[k]);
    }
    ch=all(ch);lh=all(lh);lc=all(lc);dc=all(dc);
    if(!j){
        data[29*SPACE+u]=ch;data[30*SPACE+u]=lh;data[31*SPACE+u]=lc;
        data[39*SPACE+u]=r.time[1][t]*(*p.rho)*p.level[s]*p.time[t]*dc;
    }
}

D E row_polynomial(RowCheck c,const E* x){
    E select{},m{},first{},test{};
    auto k=c.tests+AXES;
    #pragma unroll
    for(int i=0;i<13;i++){
        constexpr I b=BASE/2;
        I w=I(1)<<(8+i);
        E u=x[i];addto(select,u);addto(m,times(u,w));addto(first,times(u,1+(w*b-BASE+w-2)/(w-1)));
        addto(test,k[i]*u*(u-ONE));
    }
    E reg=x[32],step=m-reg,stride=x[13]+reg,bit=stride-times(x[15],2);
    E d=x[16],a=d-step,n=x[45]-x[18],target=x[44];
    E upper=times(x[21],M24)+x[22],lower=times(x[25],M24)+x[26];
    E spare=x[13]+x[15]+x[18]+x[19]+x[20]+x[21]+x[22]+x[25]+x[26];
    addto(test,k[13]*(select-reg));addto(test,k[14]*(x[13]-first-x[14]));
    addto(test,k[15]*(d-times(reg,BASE)-stride*step));addto(test,k[16]*bit*(bit-ONE));
    addto(test,k[17]*(x[17]*(x[33]+stride)-x[46]));
    addto(test,k[18]*(d*x[21]+x[23]-times(reg,SMALL_EPS)));
    addto(test,k[19]*(d*x[22]-times(x[23],M24)-x[24]));
    addto(test,k[20]*(a*x[25]+x[27]-times(reg,SMALL_EPS)));
    addto(test,k[21]*(times(x[27],M24)-a*x[26]-x[28]-reg));
    addto(test,k[22]*(x[19]+x[20]-step*(n+target)-lower+upper));
    addto(test,k[23]*(ONE-reg)*spare);
    E z=*c.z,cross=times(d*(target-n)-upper-x[19],HALF_WORD);
    E half=times(d-stride,HALF_WORD)+x[15]+x[35];
    return x[43]*test+x[41]*(cross+z*n)+x[40]*m+
        x[17]*(x[37]*z*x[30]+x[36]*x[31]-x[38]*half-x[39])
        -x[42]*(*c.rho*x[41]+*c.eta*(d+x[34]-z))*x[29];
}
G void row_sum(E* out,const E* data,RowCheck c){
    E a{};
    for(int i=gid();i<SPACE;i+=stride()){
        E x[NC];
        #pragma unroll
        for(int j=0;j<NC;j++)x[j]=data[j*SPACE+i];
        addto(a,row_polynomial(c,x));
    }
    E v=all(a);if(!threadIdx.x)out[blockIdx.x]=v;
}
G void row_round(E* out,const E* data,RowCheck c,int n){
    E sum[3]{};
    for(int i=gid();i<n;i+=stride()){
        // Evaluate at 0, 1, -1, 2 and send coefficients 0, 2, 3.
        E v[4];
        #pragma unroll 1
        for(int k=0;k<4;k++){
            E x[NC];
            #pragma unroll
            for(int j=0;j<NC;j++){
                auto a=data+2*(n*j+i);
                x[j]=k==0?a[0]:k==1?a[1]:k==2?a[0]+(a[0]-a[1]):a[1]+(a[1]-a[0]);
            }
            v[k]=row_polynomial(c,x);
        }
        addto(sum[0],v[0]);
        addto(sum[1],times(v[1]+v[2],HALF_WORD)-v[0]);
        addto(sum[2],times(v[3]-v[2]+times(v[0]-v[1],3),3074457345618258593LL));
    }
    sums(sum,out+3*blockIdx.x);
}
G void fold_rows(E* y,const E* x,const E* point,int n){
    for(int i=gid();i<NC*n;i+=stride())y[i]=fold(x[2*i],x[2*i+1],*point);
}
G void row_limbs(RowCheck c,E* w){
    auto tags=c.tags;
    for(int i=0;i<16;i++)w[i]=tags[i];
    for(int i=0;i<3;i++)w[16+i]=times(tags[16],I(1)<<(16*i));
    for(int i=0;i<4;i++)w[19+i]=times(tags[17],I(1)<<(16*i));
    w[23]=tags[18];w[24]=times(tags[18],1024);
    for(int i=0;i<2;i++){
        for(int k=0;k<4;k++)w[25+4*i+k]=times(tags[19+i],I(1)<<min(44,16*k));
        for(int j=0;j<2;j++){
            int l=33+10*i+2*j;
            w[l]=tags[21+4*i+j];w[l+1]=times(w[l],511);
            l=37+10*i+3*j;
            w[l]=tags[23+4*i+j];w[l+1]=times(w[l],BASE);w[l+2]=times(w[l],1<<20);
        }
    }
    for(int i=53;i<56;i++)w[i]={};
}
inline RowCheck private_rows(Program& p,Ranges r,Prefix a,Coeff o){
    RowCheck c{p.draw(41),a.z,a.rho,o.eta,nullptr,nullptr,nullptr};
    auto s=p.s;
    auto axis=p.a.get<E>(SPACE),w=p.a.get<E>(56);
    Scope tmp(p.a);
    auto data=p.a.get<E>(NC*SPACE),buf=p.a.get<E>(NC*SPACE/2),part=p.a.get<E>(3*512);
    expand_eq<<<blocks(SPACE),256,0,s>>>(axis,c.tests,AXES,SPACE);
    scalar_rows<<<blocks(SPACE),256,0,s>>>(data,p.x,r,a,axis);
    channel_rows<<<ROWS,K,0,s>>>(data,p.x,r,a);
    row_sum<<<512,256,0,s>>>(part,data,c);
    p.total<1>(p.emit(),part,512);
    auto point=p.coins+p.nc;
    for(int n=SPACE/2;n;n/=2){
        auto v=p.emit(3);
        int b=blocks(n);
        row_round<<<b,256,0,s>>>(b==1?v:part,data,c,n);
        if(b>1)p.total<3>(v,part,b);
        auto coin=p.draw();
        fold_rows<<<blocks(NC*n),256,0,s>>>(buf,data,coin,n);
        std::swap(buf,data);
    }
    copy(p,p.emit(NREAD),data,NREAD);
    c.tags=p.draw(NREAD);
    expand_eq<<<blocks(SPACE),256,0,s>>>(axis,point,AXES,ROWS);
    c.axis=axis;c.limbs=w;
    row_limbs<<<1,1,0,s>>>(c,w);
    return c;
}
} // namespace q4
