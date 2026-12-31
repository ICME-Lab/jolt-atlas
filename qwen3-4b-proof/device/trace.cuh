#pragma once
#include "rows.cuh"

namespace q4 {
constexpr int NSIGNED=1<<30,TCHUNKS=16,TCHUNK=NSIGNED/TCHUNKS;
struct Forms {
    Ranges r; Prefix a; Exact e; Test test; Coeff o; Moments m; Projection q;
};
D int slot_c(int off){return 2*(off/4)+(off&1)+((off&2)?TCHUNK/2:0);}
D void write_c(E* ctab,int base,int idx,E val){
    int off=idx-base;
    if(unsigned(off)<unsigned(TCHUNK))ctab[slot_c(off)]=val;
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
G void state_columns(E* table,int base,Trace x,Shape h,const Constants* c,Forms f,const StateRow* rows){
    auto a=f.a;auto r=f.r;auto q=f.q;
    for(int i=gid();i<365*M;i+=stride()){
        bool w0=unsigned(i-base)<unsigned(TCHUNK),w1=unsigned(365*M+i-base)<unsigned(TCHUNK);
        if(!w0&&!w1)continue;
        int p=i/M,s=p/5,j=i%K,t=i%M/K,k=p%5*K+j,u=s*T+t;
        const auto& row=rows[i/K];
        E b=r.lane[0][j],l=r.lane[1][j];
        if(w0){
            const auto& d=x.dirs[u];
            E v=row.x*b+row.lambda*l+row.dir*a.channel[k]+q.stage[p*T+t]*q.col[j];
            for(int z=0;z<d.nj;z++)if(k==d.j[z]){
                addto(v,times(row.jump,2*d.v[z]));break;
            }
            if(s==ST-1&&t>=h.first()&&t<h.t)addto(v,times(f.e.y(t)*f.e.col[k],c->gain[k]));
            write_c(table,base,i,v);
        }
        if(w1)write_c(table,base,365*M+i,row.y*b+row.carry*l);
    }
}
G void scatter_bank(E* table,int base,Trace x,Ranges r,Prefix a){
    for(int u=blockIdx.x;u<ST*T;u+=gridDim.x){
        int b=x.dirs[u].bank;
        if(b<0||b>=2*T)continue;
        int j=threadIdx.x;
        for(int k=0;k<5;k++){
            int p=b/T*5+k,t=b%T;
            int idx=(BANK+p)*M+t*K+j;
            if(unsigned(idx-base)>=unsigned(TCHUNK))continue;
            E v=r.at(RBANK+p,t,j)-times(a.lambda(r,u/T*5+k,u%T,j),I(BASE)*x.dirs[u].alpha());
            write_c(table,base,idx,r.at(BANK+p,t,j)+v);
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
G void rotation_columns(E* table,int base,const Constants* c,Forms f,const RotationRow* rows){
    auto r=f.r;auto m=f.m;
    for(int i=gid();i<NMOM*M/2;i+=stride()){
        int block=i/64,p=block/(4*T),l=p/10,b=p%10,t=block/4%T,x=i%64;
        int y=12*l+b,k=block%4*128+x,h=b*4+block%4;
        int pos0=block*128+x;
        bool need_aux=unsigned(AUX*M+pos0-base)<unsigned(TCHUNK);
        bool need_y=unsigned((Y+y)*M+pos0%M-base)<unsigned(TCHUNK);
        bool need_rot=unsigned(ROT*M+pos0-base)<unsigned(TCHUNK);
        if(!need_aux&&!need_y&&!need_rot)continue;
        const auto& row=rows[block];
        E u[2]={r.lane[1][k],r.lane[1][k+64]};
        E v[2]={r.lane[0][k],r.lane[0][k+64]};
        E input[2]={row.a*u[0]+row.b*v[0],row.a*u[1]+row.b*v[1]};
        int power=c->exp[l][h];
        I cos=c->phase[0][t][x],sin=c->phase[1][t][x];
        #pragma unroll
        for(int a=0;a<2;a++){
            int pos=pos0+64*a,ch=k+64*a;
            I gain=I(c->head[l][b>=8][x+64*a])*(1<<power);
            if(need_aux)write_c(table,base,AUX*M+pos,row.aux1*u[a]+row.aux0*v[a]);
            E lane=m.lane[ch];
            if(need_y){
                E coef=row.y*v[a]-row.rem*u[a]+row.energy*lane;
                addto(coef,times(input[a],gain*cos));
                addto(coef,times(input[1-a],gain*(a?-sin:sin)));
                write_c(table,base,(Y+y)*M+pos%M,coef);
            }
            if(need_rot){
                E rot=row.rot0*v[a]-row.rot1*u[a];
                if(b<8)addto(rot,row.read[0]*lane);
                else{
                    #pragma unroll
                    for(int j=0;j<4;j++)addto(rot,row.read[j]*m.lane[128*j+x+64*a]);
                }
                write_c(table,base,ROT*M+pos,rot);
            }
        }
    }
}
G void value_columns(E* table,int base,Forms f){
    auto q=f.q;auto r=f.r;
    for(int i=gid();i<L*2*M;i+=stride()){
        int k=i%K,y=i/(2*M)*12+10+i/M%2,t=i%M/K,b=i/M*4+k/128;
        int idx=(Y+y)*M+i%M;
        if(unsigned(idx-base)>=unsigned(TCHUNK))continue;
        E v=r.at(Y+y,t,k)-times(r.at(REM+y,t,k),BASE);
        #pragma unroll
        for(int a=0;a<4;a++)addto(v,q.row[128*a+k%128]*q.value[(b*4+a)*T+t]);
        write_c(table,base,idx,v);
    }
}
G void head_columns(E* table,int base,Forms f){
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
        for(int b=0;b<12;b++)write_c(table,base,(HEAD+3*b)*M+i,w[b]+r.at(HEAD+3*b+p,t,k));
    }
}
G void tail_columns(E* table,int base,Shape h,Trace x,Forms f){
    auto r=f.r;auto q=f.q;
    for(int i=gid();i<(CNT-ATT)*M;i+=stride()){
        int idx=ATT*M+i;
        if(unsigned(idx-base)>=unsigned(TCHUNK))continue;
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
        write_c(table,base,idx,v);
    }
}
template<int WIDTH> G void digit_columns(E* table,int base,Ranges r,const E* col,const E* upper){
    constexpr int n=32<<WIDTH,j=WIDTH==16?0:1;
    for(int i=gid();i<n;i+=stride()){
        int idx=CNT*M+j*NDIG+i;
        if(unsigned(idx-base)>=unsigned(TCHUNK))continue;
        E u=r.count[j][WIDTH+5];
        E key=num(i&((1<<WIDTH)-1))+(j?MARK:E{});
        write_c(table,base,idx,r.tag[j]*col[i%K]*upper[i/K]*((ONE-u)*(r.poles[0]-key-ONE)-u));
    }
}
// F3979-F3984. Each thread owns the two disjoint halves of one quartet.
// F5574–F5580. Eight mixed products for the first two messages.
// The 32768 blocks below give at most 32 quartets to any lane.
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
G void trace_grid_chunk(const S* source,const E* ctab,E* part){
    InLimbs z[8]{};
    for(int i=gid();i<TCHUNK/4;i+=stride()){
        int a=source[4*i], b=source[4*i+1], c=source[4*i+2], d=source[4*i+3];
        int j=2*i,k=j+TCHUNK/2;
        E u=ctab[j], v=ctab[j+1], w=ctab[k], x=ctab[k+1];
        z[0].put(u,a);z[1].put(v,b);z[2].put(w,c);
        z[3].put(v-u,b-a);z[4].put(x-w,d-c);
        z[5].put(w-u,c-a);z[6].put(x-v,d-b);
        z[7].put((x-w)-(v-u),d-c-b+a);
    }
    E v[8];
    #pragma unroll
    for(int i=0;i<8;i++)v[i]=z[i].get();
    __shared__ E reduced[8];
    sums(v,reduced);
    if(!threadIdx.x){
        #pragma unroll
        for(int i=0;i<8;i++)addto(part[8*blockIdx.x+i],reduced[i]);
    }
}
G void grid_first(E* out,const E* z){
    out[0]=z[0]+z[2];out[1]=z[3]+z[4];
}
G void grid_second(E* out,const E* z,const E* point){
    E r=*point,q=r*(r-ONE);
    out[0]=fold(z[0],z[1],r)+q*z[3];
    out[1]=fold(z[5],z[6],r)+q*z[7];
}
G void grid_cross(E* out,const E* point){*out=point[0]*point[1];}
D E neighbor_field(E a){
    return {__shfl_xor_sync(FULL,a.c0,1),__shfl_xor_sync(FULL,a.c1,1)};
}
template<bool Write,bool Accum>
G void grid_write_chunk(const S* source,const E* ctab,E* out,const E* point,const E* rs,E* part){
    E sum[2]{};
    E r=point[0],s=point[1];
    for(int i=gid();i<TCHUNK/4;i+=stride()){
        int a=source[4*i], b=source[4*i+1], c=source[4*i+2], d=source[4*i+3];
        int j=2*i,k=j+TCHUNK/2;
        E x=num(a)+times(r,b-a)+times(s,c-a)+times(*rs,d-c-b+a);
        E y=fold(fold(ctab[j],ctab[j+1],r),fold(ctab[k],ctab[k+1],r),s);
        E u=neighbor_field(x),v=neighbor_field(y);
        int bit=i&1;
        __syncwarp();
        if constexpr(Write){
            out[j-bit]=bit?v:x;out[j-bit+2]=bit?y:u;
        }
        if constexpr(Accum){
            E t=(bit?x-u:x)*(bit?y-v:y);
            addto(sum[0],bit?E{}:t);addto(sum[1],bit?t:E{});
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
G void band_columns(E* table,int base,Ranges r,RowCheck c){
    for(int i=gid();i<STRIPS*M;i+=stride()){
        int idx=BAND*M+i;
        if(unsigned(idx-base)>=unsigned(TCHUNK))continue;
        int p=i/M,t=i%M/K,k=i%K,j=4*p+k/128,s=k%128;
        E tag=r.at(BAND+p,t,k);
        if(s<ST)addto(tag,c.limbs[j]*c.axis[s*T+t]);
        write_c(table,base,idx,tag);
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
    auto ctab=p.a.get<E>(TCHUNK);
    auto tmp_gw=p.a.get<E>(TCHUNK/2);
    auto data=p.a.get<E>(NSIGNED/8);
    auto parts=p.a.get<E>(8*32768);
    auto z=p.a.get<E>(9);
    auto fill_chunk=[&](int base){
        int p0=base/M,p1=p0+TCHUNK/M;
        GPU(cudaMemsetAsync(ctab,0,size_t(TCHUNK)*sizeof(E),s));
        if(p0<730)state_columns<<<32768,256,0,s>>>(ctab,base,p.x,p.h,p.model.c,f,state);
        if(p1>Y&&p0<HEAD)rotation_columns<<<32768,256,0,s>>>(ctab,base,p.model.c,f,rotation);
        if(p1>Y&&p0<ROT)value_columns<<<32768,256,0,s>>>(ctab,base,f);
        if(p1>HEAD&&p0<ATT)head_columns<<<32768,256,0,s>>>(ctab,base,f);
        if(p1>ATT&&p0<CNT)tail_columns<<<32768,256,0,s>>>(ctab,base,p.h,p.x,f);
        if(p1>BANK&&p0<EXT)scatter_bank<<<8192,K,0,s>>>(ctab,base,p.x,f.r,f.a);
        if(p1>CNT&&p0<BAND){
            digit_columns<16><<<blocks(32<<16),256,0,s>>>(ctab,base,f.r,col16,row16);
            digit_columns<20><<<blocks(32<<20),256,0,s>>>(ctab,base,f.r,col20,row20);
        }
        if(p1>BAND&&p0<BAND+STRIPS)band_columns<<<blocks(STRIPS*M),256,0,s>>>(ctab,base,f.r,check);
    };
    // Pass 1: trace_grid (rounds 0 and 1)
    GPU(cudaMemsetAsync(parts,0,8*32768*sizeof(E),s));
    for(int c=0;c<TCHUNKS;c++){
        int base=c*TCHUNK;
        fill_chunk(base);
        trace_grid_chunk<<<32768,256,0,s>>>(src+base,ctab,parts);
    }
    p.total<8>(z,parts,32768);
    grid_first<<<1,1,0,s>>>(p.emit(2),z);
    auto point=p.draw();
    grid_second<<<1,1,0,s>>>(p.emit(2),z,point);
    p.draw();
    grid_cross<<<1,1,0,s>>>(z+8,point);
    // Pass 2: round 2 message (grid_write)
    GPU(cudaMemsetAsync(parts,0,2*32768*sizeof(E),s));
    for(int c=0;c<TCHUNKS;c++){
        int base=c*TCHUNK;
        fill_chunk(base);
        grid_write_chunk<false,true><<<32768,256,0,s>>>(src+base,ctab,nullptr,point,z+8,parts);
    }
    p.total<2>(p.emit(2),parts,32768);
    auto r2=p.draw();
    // Pass 3: round 3 message (field_fold with r2)
    GPU(cudaMemsetAsync(parts,0,2*32768*sizeof(E),s));
    for(int c=0;c<TCHUNKS;c++){
        int base=c*TCHUNK;
        fill_chunk(base);
        grid_write_chunk<true,false><<<32768,256,0,s>>>(src+base,ctab,tmp_gw,point,z+8,nullptr);
        field_fold_ex<false,true><<<32768,256,0,s>>>(nullptr,tmp_gw,TCHUNK/4,r2,parts);
    }
    p.total<2>(p.emit(2),parts,32768);
    auto r3=p.draw();
    // Pass 4: materialize folded data (NSIGNED/8 = 2 GiB) + round 4 message
    GPU(cudaMemsetAsync(parts,0,2*32768*sizeof(E),s));
    for(int c=0;c<TCHUNKS;c++){
        int base=c*TCHUNK;
        fill_chunk(base);
        grid_write_chunk<true,false><<<32768,256,0,s>>>(src+base,ctab,tmp_gw,point,z+8,nullptr);
        field_fold_ex<true,false><<<32768,256,0,s>>>(ctab,tmp_gw,TCHUNK/4,r2,nullptr);
        field_fold_ex<true,true><<<32768,256,0,s>>>(data+size_t(c)*(TCHUNK/8),ctab,TCHUNK/8,r3,parts);
    }
    p.total<2>(p.emit(2),parts,32768);
    // Remaining rounds n = NSIGNED/16 .. 4 using data (2 GiB) and buf = ctab (1 GiB)
    E *cur=data,*buf=ctab;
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
