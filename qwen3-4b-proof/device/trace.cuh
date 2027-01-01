#pragma once
#include "rows.cuh"

namespace q4 {
constexpr int NSIGNED=1<<30,TCHUNKS=64,TCHUNK=NSIGNED/TCHUNKS;
struct Forms {
    Ranges r; Prefix a; Exact e; Test test; Coeff o; Moments m; Projection q;
};
template<int CSIZE> D int slot_c(int off){return 2*(off/4)+(off&1)+((off&2)?CSIZE/2:0);}
template<int CSIZE> D void write_c(E* ctab,int base,int idx,E val){
    int off=idx-base;
    if(unsigned(off)<unsigned(CSIZE))ctab[slot_c<CSIZE>(off)]=val;
}
// F5494. A row covers one 512-channel plane. Direction changes and
// the last read stay at their exact channel indices.
struct StateRow {
    E x,y,lambda,carry,dir,jump;
};
G void state_rows(StateRow* out,Trace x,Forms f,RowCheck c){
    auto a=f.a;auto r=f.r;
    for(int i=gid();i<365*T;i+=stride()){
        int p=i/T,s=p/5,t=i%T,u=s*T+t;
        const auto& d=x.dirs[u];
        E u0=c.axis[u],l=(r.plane[WIDE+p]+r.plane[WIDE+365+p])*u0;
        E rt=r.time[0][t];
        out[i]={r.plane[p]*rt,r.plane[365+p]*rt,c.tags[30]*l,c.tags[31]*l,
            u0*c.tags[29],a.row[ST*T+u]*(num(d.d-d.a)-*a.z)};
    }
}
template<int CSIZE> G void state_columns_w0(E* table,int base,int p0,int p1,Trace x,Shape h,const Constants* c,Forms f,const StateRow* rows){
    auto a=f.a;auto r=f.r;auto q=f.q;
    size_t n=size_t(p1-p0)*M;
    for(size_t off=gid();off<n;off+=stride()){
        int i=p0*M+int(off);
        int p=i/M,s=p/5,j=i%K,t=i%M/K,k=p%5*K+j,u=s*T+t;
        const auto& row=rows[i/K];
        E v=row.x*r.lane[0][j]+row.lambda*r.lane[1][j]+row.dir*a.channel[k]+q.stage[p*T+t]*q.col[j];
        int nj=x.dirs[u].nj;
        if(nj){
            const auto& d=x.dirs[u];
            for(int z=0;z<nj;z++)if(k==d.j[z]){
                addto(v,times(row.jump,2*d.v[z]));break;
            }
        }
        if(s==ST-1&&t>=h.first()&&t<h.t)addto(v,times(f.e.y(t)*f.e.col[k],c->gain[k]));
        write_c<CSIZE>(table,base,i,v);
    }
}
template<int CSIZE> G void state_columns_w1(E* table,int base,int p0,int p1,Forms f,const StateRow* rows){
    auto r=f.r;
    size_t n=size_t(p1-p0)*M;
    for(size_t off=gid();off<n;off+=stride()){
        int i=p0*M+int(off),j=i%K;
        const auto& row=rows[i/K];
        write_c<CSIZE>(table,base,365*M+i,row.y*r.lane[0][j]+row.carry*r.lane[1][j]);
    }
}
template<int CSIZE> G void scatter_bank(E* table,int base,Trace x,Ranges r,Prefix a){
    for(int u=blockIdx.x;u<ST*T;u+=gridDim.x){
        int b=x.dirs[u].bank;
        if(b<0||b>=2*T)continue;
        int j=threadIdx.x;
        for(int k=0;k<5;k++){
            int p=b/T*5+k,t=b%T;
            int idx=(BANK+p)*M+t*K+j;
            if(unsigned(idx-base)>=unsigned(CSIZE))continue;
            E v=r.at(RBANK+p,t,j)-times(a.lambda(r,u/T*5+k,u%T,j),I(BASE)*x.dirs[u].alpha());
            write_c<CSIZE>(table,base,idx,r.at(BANK+p,t,j)+v);
        }
    }
}
G void key_suffix(Coeff o,Moments m){
    int head=gid();
    if(head>=A)return;
    E hi{},lo{};
    for(int t=T-1;t>=0;t--){
        int i=head*T+t;
        E x=m.time[t]*o.query[i];
        if(t>=T/2){addto(hi,x);o.wq[i]=hi*o.key[i];}
        else{
            o.wq[i]=hi*o.key[i]+lo*o.key[head*T+T-1-t]+m.time[t]*o.diag[i];
            addto(lo,x);
        }
    }
}
// F5493, F5495, F5496. The two range slabs use independent
// channel maps. Their time factors and each head multiplier are
// constant across both halves of a rotary pair.
struct RotationRow {
    E a,b,aux1,aux0,rot0,rot1,y,rem,energy,read[4];
};
G void rotation_rows(RotationRow* rows,const Constants* c,Forms f){
    auto r=f.r;auto m=f.m;
    for(int i=gid();i<NMOM*4*T;i+=stride()){
        int p=i/(4*T),l=p/10,b=p%10,t=i/4%T,j=p*4+i%4,h=j%40;
        int y=12*l+b,unit=b<8?8*l+b:NQUERY+2*l+b-8;
        E test=m.time[t],w=test*m.plane[unit];
        E s=test*m.right(j,2),d=test*m.right(j,3),step=test*m.right(j,4),z=test*m.right(j,5);
        E t0=r.time[0][t],t1=r.time[1][t],u=r.plane[LOW+p]*t1,v=r.plane[AUX+p]*t0;
        int power=c->exp[l][h];
        auto& row=rows[i];
        row.a=u;
        row.b=s*v;
        row.aux1=u*(ONE-s+times(z-d-step,INV_RADIX));
        row.aux0=v*(ONE-s);
        row.rot0=r.plane[ROT+p]*t0-z*v;
        row.rot1=d*u;
        row.y=r.plane[Y+y]*t0;
        row.rem=times(r.plane[REM+y]*t1,BASE);
        row.energy=w*(m.mix[0]-times(m.mix[1]*(*m.z)*m.scale(j,t,0),I(128)<<(2*power)));
        if(b<8)row.read[0]=m.mix[0]*(*m.z)*w;
        else{
            int q=l*8+(b-8)*4+i%4;
            E k=m.mix[1]*m.plane[q];
            #pragma unroll
            for(int a=0;a<4;a++)row.read[a]=k*f.o.wq[(4*q+a)*T+t];
        }
    }
}
template<int CSIZE> G void rotation_columns_y(E* table,int base,int py0,int py1,const Constants* c,Forms f,const RotationRow* rows){
    auto r=f.r;auto m=f.m;
    size_t n=size_t(py1-py0)*(M/2);
    for(size_t i=gid();i<n;i+=stride()){
        int plane=py0+int(i/(M/2)),rel=plane-Y,l=rel/12,b=rel%12;
        if(b>=10)continue;
        int p=l*10+b,rem=int(i%(M/2)),bp=rem/64,block=p*(4*T)+bp,t=bp/4,x=rem%64;
        int k=(bp%4)*128+x,h=b*4+(bp%4),pos_p=bp*128+x;
        const auto& row=rows[block];
        E u[2]={r.lane[1][k],r.lane[1][k+64]},v[2]={r.lane[0][k],r.lane[0][k+64]};
        E input[2]={row.a*u[0]+row.b*v[0],row.a*u[1]+row.b*v[1]};
        int power=c->exp[l][h];
        I cos=c->phase[0][t][x],sin=c->phase[1][t][x];
        #pragma unroll
        for(int a=0;a<2;a++){
            int ch=k+64*a;
            I gain=I(c->head[l][b>=8][x+64*a])*(1<<power);
            E coef=row.y*v[a]-row.rem*u[a]+row.energy*m.lane[ch];
            addto(coef,times(input[a],gain*cos));
            addto(coef,times(input[1-a],gain*(a?-sin:sin)));
            write_c<CSIZE>(table,base,plane*M+pos_p+64*a,coef);
        }
    }
}
template<int CSIZE> G void rotation_columns_rot(E* table,int base,int pr0,int pr1,Forms f,const RotationRow* rows){
    auto r=f.r;auto m=f.m;
    size_t n=size_t(pr1-pr0)*(M/2);
    for(size_t i=gid();i<n;i+=stride()){
        int p=pr0+int(i/(M/2)),b=p%10,rem=int(i%(M/2)),bp=rem/64,block=p*(4*T)+bp,x=rem%64;
        int k=(bp%4)*128+x,pos=p*M+bp*128+x;
        const auto& row=rows[block];
        #pragma unroll
        for(int a=0;a<2;a++){
            int ch=k+64*a;
            E rot=row.rot0*r.lane[0][ch]-row.rot1*r.lane[1][ch];
            if(b<8)addto(rot,row.read[0]*m.lane[ch]);
            else{
                #pragma unroll
                for(int j=0;j<4;j++)addto(rot,row.read[j]*m.lane[128*j+x+64*a]);
            }
            write_c<CSIZE>(table,base,ROT*M+pos+64*a,rot);
        }
    }
}
template<int CSIZE> G void rotation_columns_aux(E* table,int base,int pa0,int pa1,Forms f,const RotationRow* rows){
    auto r=f.r;
    size_t n=size_t(pa1-pa0)*(M/2);
    for(size_t i=gid();i<n;i+=stride()){
        int p=pa0+int(i/(M/2)),rem=int(i%(M/2)),bp=rem/64,block=p*(4*T)+bp,x=rem%64;
        int k=(bp%4)*128+x,pos=p*M+bp*128+x;
        const auto& row=rows[block];
        #pragma unroll
        for(int a=0;a<2;a++){
            int ch=k+64*a;
            write_c<CSIZE>(table,base,AUX*M+pos+64*a,row.aux1*r.lane[1][ch]+row.aux0*r.lane[0][ch]);
        }
    }
}
template<int CSIZE> G void value_columns(E* table,int base,int l0,int l1,Forms f){
    auto q=f.q;auto r=f.r;
    size_t n=size_t(l1-l0)*2*M;
    for(size_t off=gid();off<n;off+=stride()){
        int i=l0*2*M+int(off);
        int k=i%K,y=i/(2*M)*12+10+i/M%2,t=i%M/K,b=i/M*4+k/128;
        int idx=(Y+y)*M+i%M;
        if(unsigned(idx-base)>=unsigned(CSIZE))continue;
        E v=r.at(Y+y,t,k)-times(r.at(REM+y,t,k),BASE);
        #pragma unroll
        for(int a=0;a<4;a++)addto(v,q.row[128*a+k%128]*q.value[(b*4+a)*T+t]);
        write_c<CSIZE>(table,base,idx,v);
    }
}
template<int CSIZE> G void head_columns(E* table,int base,Forms f){
    auto r=f.r;auto m=f.m;
    for(int i=gid();i<3*M;i+=stride()){
        int p=i/M,t=i%M/K,k=i%K,j=p*K+k;
        E w[12]{};
        if(j<YH){
            E a=r.at(RHEAD+p,t,k),b=r.at(RHEAD+3+p,t,k),c=r.at(RHEAD+6+p,t,k);
            E x[7],e[7],v[7];
            #pragma unroll
            for(int z=0;z<7;z++){
                x[z]=m.time[t]*m.left(j,z);e[z]=m.time[t]*m.right(j,z);v[z]=m.scale(j,t,z);
            }
            E h=times(a,128)-times(b,64)+x[0]+e[0]*v[0]-times(e[2]*v[5],64)+times(x[3],64);
            E y=x[4]-e[1]*v[6];
            w[0]=h+x[6];w[1]=times(w[0],BASE);w[2]=h;w[3]=times(h,BASE);
            w[4]=times(a,-BASE);w[5]=times(b,-BASE);
            w[6]=y+y+e[2]*v[4];w[7]=x[3]-c;
            w[8]=times(b-a,65535)+c+c+x[1];w[9]=e[1]*v[1];
            w[10]=times(a,65537)-b+c+x[2]+e[1]*v[3]+e[2]*v[2]-y;
            w[11]=x[5];
        }
        #pragma unroll
        for(int b=0;b<12;b++)write_c<CSIZE>(table,base,(HEAD+3*b)*M+i,w[b]+r.at(HEAD+3*b+p,t,k));
    }
}
template<int CSIZE> G void tail_columns(E* table,int base,int i0,int i1,Shape h,Trace x,Forms f){
    auto r=f.r;auto q=f.q;
    for(int off=gid();off<i1-i0;off+=stride()){
        int i=i0+off,idx=ATT*M+i;
        int p=ATT+i/M,t=i%M/K,k=i%K;
        E v=r.at(p,t,k);
        if(p<COARSE){
            int a=(p-ATT)/3,j=(p-ATT)%3*K+k;
            if(j<A){
                if(a<2)addto(v,times(f.o.shift[j*T+t],a==0?1:BASE));
                else addto(v,times(*f.o.eta*f.test.tags(j,t)[a-2],a==2?-1:1));
            }
        }else if(p<BANK){
            int b=p-COARSE;
            addto(v,q.coarse[b*T+t]*q.col[k]);
            if(t>=h.first()&&t<h.t)addto(v,f.e.q(t,I(x.screen[t].step)*8192)*f.e.col[b*K+k]);
        }else if(p==EXT){
            int plane=t/32,j=t%32*K+k;
            if(plane==29)v={};
            if(plane==28)v=v-r.at(EXT,t+32,k);
            auto col=f.o.column;
            auto u=col.point;
            E g=*col.g*chi(u+18,7,122)*chi(u,14,j);
            if(plane<26){
                E w=g*chi(u+14,4,plane%13+2);
                addto(v,times(w,plane<13?-1:-BASE));
            }else if(plane<29){
                E w=g*chi(u+14,4,15);
                if(plane==28)addto(v,w);
                else{
                    E lab=*col.rho*col.alpha[31]*(*f.test.z)*chi(col.r+14,4,15)*chi(col.r,14,j);
                    addto(v,times(times(w,1024)+lab,plane==26?1:BASE));
                }
            }
        }
        write_c<CSIZE>(table,base,idx,v);
    }
}
template<int WIDTH,int CSIZE> G void digit_columns(E* table,int base,int i0,int i1,Ranges r,const E* col,const E* upper){
    constexpr int j=WIDTH==16?0:1;
    for(int off=gid();off<i1-i0;off+=stride()){
        int i=i0+off,idx=CNT*M+j*NDIG+i;
        E u=r.count[j][WIDTH+5];
        E key=num(i&((1<<WIDTH)-1))+(j?MARK:E{});
        write_c<CSIZE>(table,base,idx,r.tag[j]*col[i%K]*upper[i/K]*((ONE-u)*(r.poles[0]-key-ONE)-u));
    }
}
template<int CSIZE> G void band_columns(E* table,int base,int i0,int i1,Ranges r,RowCheck c){
    for(int off=gid();off<i1-i0;off+=stride()){
        int i=i0+off,idx=BAND*M+i;
        int p=i/M,t=i%M/K,k=i%K,j=4*p+k/128,s=k%128;
        E tag=r.at(BAND+p,t,k);
        if(s<ST)addto(tag,c.limbs[j]*c.axis[s*T+t]);
        write_c<CSIZE>(table,base,idx,tag);
    }
}
struct Halves {
    I l,h;
    D void put(U y,int x){l+=I(uint32_t(y))*x;h+=I(y>>32)*x;}
    D U get()const{return add(mod(l),reduce(wide(mod(h),1ULL<<32)));}
};
struct InLimbs {
    Halves a,b;
    D void put(E y,int x){a.put(y.c0,x);b.put(y.c1,x);}
    D E get()const{return {a.get(),b.get()};}
};
D E lin2(E y0,int x0,E y1,int x1){
    InLimbs s{};s.put(y0,x0);s.put(y1,x1);return s.get();
}
D E lin4(E y0,int x0,E y1,int x1,E y2,int x2,E y3,int x3){
    InLimbs s{};s.put(y0,x0);s.put(y1,x1);s.put(y2,x2);s.put(y3,x3);return s.get();
}
D void biv_prod(E* C,int X0,int X1,int X2,int X3,E Y0,E Y1,E Y2,E Y3){
    C[0]=times(Y0,X0);
    C[1]=lin2(Y0,X2,Y2,X0);
    C[2]=times(Y2,X2);
    C[3]=lin2(Y0,X1,Y1,X0);
    C[4]=lin4(Y0,X3,Y1,X2,Y2,X1,Y3,X0);
    C[5]=lin2(Y2,X3,Y3,X2);
    C[6]=times(Y1,X1);
    C[7]=lin2(Y1,X3,Y3,X1);
    C[8]=times(Y3,X3);
}
G void trace_grid_full(const S* source,const E* table,E* part){
    InLimbs z[8]{};
    for(int i=gid();i<NSIGNED/4;i+=stride()){
        int a=source[4*i],b=source[4*i+1],c=source[4*i+2],d=source[4*i+3];
        int j=2*i,k=j+NSIGNED/2;
        E u=table[j],v=table[j+1],w=table[k],x=table[k+1];
        z[0].put(u,a);z[1].put(v,b);z[2].put(w,c);
        z[3].put(v-u,b-a);z[4].put(x-w,d-c);
        z[5].put(w-u,c-a);z[6].put(x-v,d-b);
        z[7].put((x-w)-(v-u),d-c-b+a);
    }
    E v[8];
    #pragma unroll
    for(int i=0;i<8;i++)v[i]=z[i].get();
    sums(v,part+8*blockIdx.x);
}
G void grid_first(E* out,const E* z){out[0]=z[0]+z[2];out[1]=z[3]+z[4];}
G void grid_second(E* out,const E* z,const E* point){
    E r=*point,q=r*(r-ONE);
    out[0]=fold(z[0],z[1],r)+q*z[3];
    out[1]=fold(z[5],z[6],r)+q*z[7];
}
D void biv_prod_no4(E* C,int X0,int X1,int X2,int X3,E Y0,E Y1,E Y2,E Y3){
    C[0]=times(Y0,X0);
    C[1]=lin2(Y0,X2,Y2,X0);
    C[2]=times(Y2,X2);
    C[3]=lin2(Y0,X1,Y1,X0);
    C[4]={};
    C[5]=lin2(Y2,X3,Y3,X2);
    C[6]=times(Y1,X1);
    C[7]=lin2(Y1,X3,Y3,X1);
    C[8]=times(Y3,X3);
}
template<int CSIZE>
G void trace_grid_r012_chunk(const S* source,const E* ctab,E* part){
    E v[27]{};
    const auto* src4=reinterpret_cast<const uint4*>(source);
    for(int p=gid();p<CSIZE/8;p+=stride()){
        int i0=2*p,i1=2*p+1;
        uint4 sv=src4[p];
        int a0=int(S(sv.x)),b0=int(S(sv.x>>16)),c0=int(S(sv.y)),d0=int(S(sv.y>>16));
        int a1=int(S(sv.z)),b1=int(S(sv.z>>16)),c1=int(S(sv.w)),d1=int(S(sv.w>>16));
        int j0=2*i0,k0=j0+CSIZE/2,j1=2*i1,k1=j1+CSIZE/2;
        E u0=ctab[j0],v0=ctab[j0+1],w0=ctab[k0],x0=ctab[k0+1];
        E u1=ctab[j1],v1=ctab[j1+1],w1=ctab[k1],x1=ctab[k1+1];
        int eX0=a0,eX1=b0-a0,eX2=c0-a0,eX3=d0-c0-b0+a0;
        int oX0=a1,oX1=b1-a1,oX2=c1-a1,oX3=d1-c1-b1+a1;
        E eY0=u0,eY1=v0-u0,eY2=w0-u0,eY3=(x0-w0)-(v0-u0);
        E oY0=u1,oY1=v1-u1,oY2=w1-u1,oY3=(x1-w1)-(v1-u1);
        E ce[9],co[9],cd[9];
        biv_prod(ce,eX0,eX1,eX2,eX3,eY0,eY1,eY2,eY3);
        biv_prod_no4(co,oX0,oX1,oX2,oX3,oY0,oY1,oY2,oY3);
        biv_prod(cd,oX0-eX0,oX1-eX1,oX2-eX2,oX3-eX3,oY0-eY0,oY1-eY1,oY2-eY2,oY3-eY3);
        #pragma unroll
        for(int q=0;q<9;q++){
            if(q!=4)addto(v[q],ce[q]+co[q]);
            addto(v[9+q],ce[q]);
            addto(v[18+q],cd[q]);
        }
    }
    __shared__ E reduced[27];
    sums(v,reduced);
    if(!threadIdx.x){
        #pragma unroll
        for(int q=0;q<27;q++)addto(part[27*blockIdx.x+q],reduced[q]);
    }
}
D E eval_biv(const E* C,E r,E s){
    E c0=C[0]+s*(C[1]+s*C[2]);
    E c1=C[3]+s*(C[4]+s*C[5]);
    E c2=C[6]+s*(C[7]+s*C[8]);
    return c0+r*(c1+r*c2);
}
G void grid_r0(E* out,const E* A){
    out[0]=A[0]+A[0]+A[1]+A[2];
    out[1]=A[6]+A[6]+A[7]+A[8];
}
G void grid_r1(E* out,const E* A,const E* point){
    E r=*point;
    out[0]=A[0]+r*(A[3]+r*A[6]);
    out[1]=A[2]+r*(A[5]+r*A[8]);
}
G void grid_r2(E* out,const E* S,const E* point){
    E r=point[0],s=point[1];
    out[0]=eval_biv(S+9,r,s);
    out[1]=eval_biv(S+18,r,s);
}
G void grid_cross(E* out,const E* point){*out=point[0]*point[1];}
D E neighbor_field(E a){
    return {__shfl_xor_sync(FULL,a.c0,1),__shfl_xor_sync(FULL,a.c1,1)};
}
G void grid_write_full(const S* source,E* table,const E* point,const E* rs,E* part){
    E sum[2]{};
    E r=point[0],s=point[1];
    for(int i=gid();i<NSIGNED/4;i+=stride()){
        int a=source[4*i],b=source[4*i+1],c=source[4*i+2],d=source[4*i+3];
        int j=2*i,k=j+NSIGNED/2;
        E x=num(a)+times(r,b-a)+times(s,c-a)+times(*rs,d-c-b+a);
        E y=fold(fold(table[j],table[j+1],r),fold(table[k],table[k+1],r),s);
        E u=neighbor_field(x),v=neighbor_field(y);
        int bit=i&1;
        __syncwarp();
        table[j-bit]=bit?v:x;table[j-bit+2]=bit?y:u;
        E t=(bit?x-u:x)*(bit?y-v:y);
        addto(sum[0],bit?E{}:t);addto(sum[1],bit?t:E{});
    }
    sums(sum,part+2*blockIdx.x);
}
G void grid_fold_r2_chunk(const S* source,const E* ctab,E* out,const E* point,const E* rs,const E* r2p,E* part){
    E sum[2]{};
    E r=point[0],s=point[1],r2=*r2p;
    const auto* src2=reinterpret_cast<const uint2*>(source);
    for(int i=gid();i<TCHUNK/4;i+=stride()){
        uint2 sv=src2[i];
        int a=int(S(sv.x)), b=int(S(sv.x>>16)), c=int(S(sv.y)), d=int(S(sv.y>>16));
        int j=2*i,k=j+TCHUNK/2;
        E x=num(a)+times(r,b-a)+times(s,c-a)+times(*rs,d-c-b+a);
        E y=fold(fold(ctab[j],ctab[j+1],r),fold(ctab[k],ctab[k+1],r),s);
        E u=neighbor_field(x),v=neighbor_field(y);
        E fx=fold(x,u,r2),fy=fold(y,v,r2);
        E fx2={__shfl_xor_sync(FULL,fx.c0,2),__shfl_xor_sync(FULL,fx.c1,2)};
        E fy2={__shfl_xor_sync(FULL,fy.c0,2),__shfl_xor_sync(FULL,fy.c1,2)};
        if(!(i&1)){
            int p=i>>1;
            out[2*p]=fx;out[2*p+1]=fy;
            if(!(p&1)){
                addto(sum[0],fx*fy);
                addto(sum[1],(fx2-fx)*(fy2-fy));
            }
        }
    }
    __shared__ E reduced[2];
    sums(sum,reduced);
    if(!threadIdx.x){
        addto(part[2*blockIdx.x],reduced[0]);
        addto(part[2*blockIdx.x+1],reduced[1]);
    }
}
// Each lane owns four components. Its neighbor owns the other four.
// The odd lane scores the upper two pairs with operands exchanged.
template<bool Write,bool Accum>
G void field_fold_ex(E* out,const E* in,int n,const E* r,E* part){
    E sum[2]{};
    for(int i=gid();i<n/4;i+=stride()){
        int b=i&1;
        int j=8*(i/2)+b;
        E v[4];
        #pragma unroll
        for(int k=0;k<4;k++){
            int t=j+2*k,h=2*t-b;
            v[k]=fold(in[h],in[h+2],*r);
            if constexpr(Write)out[t]=v[k];
        }
        if constexpr(Accum){
            E x=b?v[2]:v[0],dx=b?v[3]-v[2]:v[1]-v[0];
            E y=neighbor_field(b?v[0]:v[2]);
            E dy=neighbor_field(b?v[1]-v[0]:v[3]-v[2]);
            addto(sum[0],x*y);addto(sum[1],dx*dy);
        }
    }
    if constexpr(Accum){
        __shared__ E reduced[2];
        sums(sum,reduced);
        if(!threadIdx.x){
            addto(part[2*blockIdx.x],reduced[0]);
            addto(part[2*blockIdx.x+1],reduced[1]);
        }
    }
}
G void field_fold(E* out,const E* in,int n,const E* r,E* part){
    E sum[2]{};
    for(int i=gid();i<n/4;i+=stride()){
        int b=i&1;
        int j=8*(i/2)+b;
        E v[4];
        #pragma unroll
        for(int k=0;k<4;k++){
            int t=j+2*k,h=2*t-b;
            v[k]=fold(in[h],in[h+2],*r);
            out[t]=v[k];
        }
        E x=b?v[2]:v[0],dx=b?v[3]-v[2]:v[1]-v[0];
        E y=neighbor_field(b?v[0]:v[2]);
        E dy=neighbor_field(b?v[1]-v[0]:v[3]-v[2]);
        addto(sum[0],x*y);addto(sum[1],dx*dy);
    }
    sums(sum,part+2*blockIdx.x);
}
template<int CSIZE>
inline void fill_trace_slice(Program& p,Forms f,RowCheck check,const StateRow* state,const RotationRow* rotation,
                             const E* col16,const E* row16,const E* col20,const E* row20,E* ctab,int base){
    auto s=p.s;
    int p0=base/M,p1=p0+CSIZE/M;
    if constexpr(CSIZE==NSIGNED){
        for(int k=0;k<2;k++)
            GPU(cudaMemsetAsync(ctab+(NSIGNED/2)*k+(BAND+STRIPS)*M/2,0,sizeof(E)*((2048-BAND-STRIPS)*M/2),s));
    }else if(p1>BAND+STRIPS){
        GPU(cudaMemsetAsync(ctab,0,size_t(CSIZE)*sizeof(E),s));
    }
    if(p0<365){
        int s0=max(p0,0),s1=min(p1,365);
        state_columns_w0<CSIZE><<<blocks(size_t(s1-s0)*M),256,0,s>>>(ctab,base,s0,s1,p.x,p.h,p.model.c,f,state);
    }
    if(p1>365&&p0<730){
        int s0=max(p0,365)-365,s1=min(p1,730)-365;
        state_columns_w1<CSIZE><<<blocks(size_t(s1-s0)*M),256,0,s>>>(ctab,base,s0,s1,f,state);
    }
    if(p1>Y&&p0<ROT){
        int py0=max(p0,Y),py1=min(p1,ROT);
        rotation_columns_y<CSIZE><<<blocks(size_t(py1-py0)*(M/2)),256,0,s>>>(ctab,base,py0,py1,p.model.c,f,rotation);
        int l0=max(0,(p0-Y)/12),l1=min(L,(p1-Y+11)/12);
        if(l0<l1)value_columns<CSIZE><<<blocks(size_t(l1-l0)*2*M),256,0,s>>>(ctab,base,l0,l1,f);
    }
    if(p1>ROT&&p0<AUX){
        int pr0=max(p0,ROT)-ROT,pr1=min(p1,AUX)-ROT;
        rotation_columns_rot<CSIZE><<<blocks(size_t(pr1-pr0)*(M/2)),256,0,s>>>(ctab,base,pr0,pr1,f,rotation);
    }
    if(p1>AUX&&p0<HEAD){
        int pa0=max(p0,AUX)-AUX,pa1=min(p1,HEAD)-AUX;
        rotation_columns_aux<CSIZE><<<blocks(size_t(pa1-pa0)*(M/2)),256,0,s>>>(ctab,base,pa0,pa1,f,rotation);
    }
    if(p1>HEAD&&p0<ATT)head_columns<CSIZE><<<blocks(3*M),256,0,s>>>(ctab,base,f);
    if(p1>ATT&&p0<CNT){
        int i0=max(0,base-ATT*M),i1=min((CNT-ATT)*M,base+CSIZE-ATT*M);
        if(i0<i1)tail_columns<CSIZE><<<blocks(i1-i0),256,0,s>>>(ctab,base,i0,i1,p.h,p.x,f);
    }
    if(p1>BANK&&p0<EXT)scatter_bank<CSIZE><<<8192,K,0,s>>>(ctab,base,p.x,f.r,f.a);
    if(p1>CNT&&p0<BAND){
        int d16_0=max(0,base-CNT*M),d16_1=min(32<<16,base+CSIZE-CNT*M);
        if(d16_0<d16_1)digit_columns<16,CSIZE><<<blocks(d16_1-d16_0),256,0,s>>>(ctab,base,d16_0,d16_1,f.r,col16,row16);
        int d20_0=max(0,base-(CNT*M+NDIG)),d20_1=min(32<<20,base+CSIZE-(CNT*M+NDIG));
        if(d20_0<d20_1)digit_columns<20,CSIZE><<<blocks(d20_1-d20_0),256,0,s>>>(ctab,base,d20_0,d20_1,f.r,col20,row20);
    }
    if(p1>BAND&&p0<BAND+STRIPS){
        int b0=max(0,base-BAND*M),b1=min(STRIPS*M,base+CSIZE-BAND*M);
        if(b0<b1)band_columns<CSIZE><<<blocks(b1-b0),256,0,s>>>(ctab,base,b0,b1,f.r,check);
    }
}
inline Query trace_end(Program& p,Forms f,const S* src){
    Scope tmp(p.a);
    auto check=private_rows(p,f.r,f.a,f.o);
    auto s=p.s;
    auto state=p.a.get<StateRow>(365*T);
    auto rotation=p.a.get<RotationRow>(NMOM*4*T);
    state_rows<<<blocks(365*T),256,0,s>>>(state,p.x,f,check);
    key_suffix<<<blocks(A),256,0,s>>>(f.o,f.m);
    rotation_rows<<<blocks(NMOM*4*T),256,0,s>>>(rotation,p.model.c,f);
    auto col16=p.eq(f.r.count[0],9),row16=p.eq(f.r.count[0]+9,16+5-9);
    auto col20=p.eq(f.r.count[1],9),row20=p.eq(f.r.count[1]+9,20+5-9);
    if(!p.low_vram){
        auto table=p.a.get<E>(NSIGNED);
        fill_trace_slice<NSIGNED>(p,f,check,state,rotation,col16,row16,col20,row20,table,0);
        auto parts=p.a.get<E>(8*32768);
        auto z=p.a.get<E>(9);
        trace_grid_full<<<32768,256,0,s>>>(src,table,parts);
        p.total<8>(z,parts,32768);
        grid_first<<<1,1,0,s>>>(p.emit(2),z);
        auto point=p.draw();
        grid_second<<<1,1,0,s>>>(p.emit(2),z,point);
        p.draw();
        grid_cross<<<1,1,0,s>>>(z+8,point);
        grid_write_full<<<32768,256,0,s>>>(src,table,point,z+8,parts);
        E *buf=table+NSIGNED/2,*cur=table;
        p.total<2>(p.emit(2),parts,32768);
        for(int n=NSIGNED/4;n>2;n/=2){
            auto r=p.draw();
            int grid=blocks(n/4);
            auto out=p.emit(2);
            E* dst=grid==1?out:parts;
            if(n>=128)field_fold<<<grid,256,0,s>>>(buf,cur,n,r,dst);
            else{
                pairs<2><<<1,256,0,s>>>(buf,cur,n/2,r);
                product_message<2><<<1,256,0,s>>>(dst,buf,n/4);
            }
            if(grid>1)p.total<2>(out,parts,grid);
            std::swap(buf,cur);
        }
        need(buf==table,"trace parity");
        pairs<2><<<1,256,0,s>>>(buf,cur,1,p.draw());
        auto value=p.emit();copy(p,value,table,1);
        GPU(cudaGetLastError());
        return {point,value};
    }
    auto ctab=p.a.get<E>(TCHUNK);
    auto data=p.a.get<E>(NSIGNED/4);
    auto parts=p.a.get<E>(8*32768);
    auto z=p.a.get<E>(28);
    constexpr int CGRID=2048,TCHUNKS_P1=16,TCHUNK_P1=NSIGNED/TCHUNKS_P1,PGRID=2048;
    static_assert((TCHUNK/4)%(CGRID*256)==0 && TCHUNK_P1<=NSIGNED/4);
    // Pass 1: fused rounds 0, 1, and 2 using 1 GiB slice inside unused `data` (16 chunks instead of 64)
    GPU(cudaMemsetAsync(parts,0,27*PGRID*sizeof(E),s));
    for(int c=0;c<TCHUNKS_P1;c++){
        int base=c*TCHUNK_P1;
        fill_trace_slice<TCHUNK_P1>(p,f,check,state,rotation,col16,row16,col20,row20,data,base);
        trace_grid_r012_chunk<TCHUNK_P1><<<PGRID,256,0,s>>>(src+base,data,parts);
    }
    p.total<27>(z,parts,PGRID);
    grid_r0<<<1,1,0,s>>>(p.emit(2),z);
    auto point=p.draw();
    grid_r1<<<1,1,0,s>>>(p.emit(2),z,point);
    p.draw();
    grid_cross<<<1,1,0,s>>>(z+27,point);
    grid_r2<<<1,1,0,s>>>(p.emit(2),z,point);
    auto r2=p.draw();
    // Pass 2: fused grid_write + field_fold(r2) -> materialize data (NSIGNED/4 = 4 GiB) + round 3 message
    GPU(cudaMemsetAsync(parts,0,2*CGRID*sizeof(E),s));
    for(int c=0;c<TCHUNKS;c++){
        int base=c*TCHUNK;
        fill_trace_slice<TCHUNK>(p,f,check,state,rotation,col16,row16,col20,row20,ctab,base);
        grid_fold_r2_chunk<<<CGRID,256,0,s>>>(src+base,ctab,data+size_t(c)*(TCHUNK/4),point,z+27,r2,parts);
    }
    p.total<2>(p.emit(2),parts,CGRID);
    auto r3=p.draw();
    // Round 4: 8-slice in-place field_fold(r3) on data (4 GiB -> 2 GiB using ctab = 0.25 GiB for slice 0)
    constexpr int SLICE_OUT=NSIGNED/64,SLICE_IN=NSIGNED/32;
    static_assert(SLICE_OUT==TCHUNK);
    GPU(cudaMemsetAsync(parts,0,2*CGRID*sizeof(E),s));
    for(int k=0;k<8;k++){
        E* dst=k==0?ctab:data+size_t(k)*SLICE_OUT;
        field_fold_ex<true,true><<<CGRID,256,0,s>>>(dst,data+size_t(k)*SLICE_IN,SLICE_OUT,r3,parts);
    }
    GPU(cudaMemcpyAsync(data,ctab,size_t(SLICE_OUT)*sizeof(E),cudaMemcpyDeviceToDevice,s));
    p.total<2>(p.emit(2),parts,CGRID);
    // Remaining rounds n = NSIGNED/16 .. 4 using data (lower 2 GiB) and buf = data + NSIGNED/8 (upper 2 GiB)
    E *cur=data,*buf=data+NSIGNED/8;
    for(int n=NSIGNED/16;n>2;n/=2){
        auto r=p.draw();
        int grid=blocks(n/4);
        auto out=p.emit(2);
        E* dst=grid==1?out:parts;
        if(n>=128)field_fold<<<grid,256,0,s>>>(buf,cur,n,r,dst);
        else{
            pairs<2><<<1,256,0,s>>>(buf,cur,n/2,r);
            product_message<2><<<1,256,0,s>>>(dst,buf,n/4);
        }
        if(grid>1)p.total<2>(out,parts,grid);
        std::swap(buf,cur);
    }
    need(buf==data,"trace parity");
    pairs<2><<<1,256,0,s>>>(buf,cur,1,p.draw());
    auto value=p.emit();copy(p,value,data,1);
    GPU(cudaGetLastError());
    return {point,value};
}
} // namespace q4
