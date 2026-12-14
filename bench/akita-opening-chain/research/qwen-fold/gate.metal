// Concatenate after projection.metal and range.metal. One subgroup
// handles a single polynomial sample in a single 256-line block.
inline E scI(E x, int t) { return E(times(x.x, t), times(x.y, t)); }
inline E linI(device const E *v, int t) { return mac(v[0], subE(v[1], v[0]), t); }
inline E blend(E x, E y, E a) { return addE(x, mulE(a, subE(y,x))); }
inline E plusI(E x, int a) { return addE(x, E(a < 0 ? P - ulong(-a) : ulong(a), 0)); }
inline uint gatePair(device const uchar *src, uint block, uint i, uint lane) {
    uint idx = ((block * 21 + lane) << 18) + i;
    return (key(src, idx >> 2) >> (3 * (idx & 3))) & 63;
}
inline int deltaI(uint v) { return int(v >> 3) - int(v & 7); }
inline int interpI(uint v, int t) { return int(v & 7) + t*deltaI(v); }
inline int octI(thread const int *v, int size) {
    int x = 0;
    while (size) x = x*8 + v[--size];
    return x;
}
inline E octE(thread const E *v, int size) {
    E x = E(0);
    while (size) x = mac(v[--size], x, 8);
    return x;
}
inline int chI(int x, int y, int j) { return x + j*(y-x); }
inline E rangeH(uint lane, E v) {
    if (lane == 0 || lane == 2 || lane == 15)
        return mulE(v, plusI(v,-1));
    if (lane == 1 || lane == 13 || lane >= 19) {
        E q = mulE(mulE(v,plusI(v,-1)),mulE(plusI(v,-2),plusI(v,-3)));
        return lane == 1 ? mulE(q,plusI(v,-4)) : q;
    }
    return root(plusI(v,-4), 2);
}

// Values have passed the small alphabet checks in Gate::prepare.
// Nine integer samples on -3..5 and 24 times the leading coefficient.
// No range penalty here, the first two rounds use the existing bins.
inline E firstH(device const uchar *src, device const E *c, device const E *tags,
                device const E *w, device const E *a, device const E *eq,
                uint block, uint i, uint sample) {
    if (sample == 9) {
        if (!w) return E(0);
        int ds = deltaI(gatePair(src, block, i, 0));
        int dk = deltaI(gatePair(src, block, i, 1));
        int dj = deltaI(gatePair(src, block, i, 2));
        if (!ds || !dk || !dj) return E(0);
        int du = 0;
        for (int k=13;k>=7;--k)
            du = du*8 + deltaI(gatePair(src,block,i,uint(k)));
        if (!du) return E(0);
        return scI(mulE(c[2],subE(w[1],w[0])), -ds*ds*dk*dk*dk*dk*dj*du);
    }
    int r = int(sample)-3;
    int v[21];
    for (uint k=0;k<21;++k)
        v[k] = interpI(gatePair(src,block,i,k),r);
    int s=v[0], k=v[1], j=v[2], a0=octI(v+3,2), b=octI(v+5,2);
    int k2=k*(k-1), k3=k2*(k-2);
    int x=k2/2, y=k3/6, t=k3*(k-3)/24;
    int base=chI(4*k+3*x+25*y-52*t,2+5*k+24*x-30*y+4050*t,j);
    int low=chI(4*k+3*x-7*y-4*t,2+5*k-8*x+18*y-46*t,j);
    int delta=chI(2*k-4*y+8*t,1+2*k-2*x+3*t,j);
    int width=chI(1+k+21*x-55*y+89*t,1+2*k+4*x+3*y-45*t,j);
    int m=base+a0+t*(64*b+j*s), gate=(1-2*s)*m;
    int act=(1-s)*m-delta, small=(1-s)*(low+a0)-delta;
    int up=octI(v+7,7)-(1<<19), rem=octI(v+14,2)-8, carry=octI(v+16,3)-64;
    int span=(1-t)*(a0+b)-width, congruence=small*octI(v+7,2)-rem-16*carry;
    E checks=mac(scI(tags[21],span),tags[22],congruence);
    E z=mac(scI(c[0],gate),c[1],up);
    for (uint b=0;b<2;++b) {
        int q=v[19+b], h=q*(q-1)*(7-2*q)/6-1;
        z=mac(mac(z,c[4+2*b],q-3),c[5+2*b],h);
    }
    z=addE(mulE(z,linI(a,r)),mulE(mulE(c[3],linI(eq,r)),checks));
    if (w) {
        long product=long(act)*long(up)-long(rem);
        ulong signedValue=product<0 ? P-ulong(-product) : ulong(product);
        E d=mulE(c[2],linI(w,r));
        z=addE(z,E(mulp(d.x,signedValue),mulp(d.y,signedValue)));
    }
    return z;
}

inline E fieldH(thread const E *v, device const E *c, device const E *tags, device const E *w,
                device const E *a, device const E *eq, device const E *inv, int r, bool ranges) {
    E s=v[0], k=v[1], j=v[2], a0=octE(v+3,2), b=octE(v+5,2);
    E k2=mulE(k,plusI(k,-1)), k3=mulE(k2,plusI(k,-2));
    E x=mulE(k2,inv[0]), y=mulE(k3,inv[1]), t=mulE(mulE(k3,plusI(k,-3)),inv[2]);
    E k4=scI(k,4), k5=plusI(scI(k,5),2), k2a=scI(k,2), k2b=plusI(k2a,1);
    E base=blend(mac(mac(mac(k4,x,3),y,25),t,-52),mac(mac(mac(k5,x,24),y,-30),t,4050),j);
    E low=blend(mac(mac(mac(k4,x,3),y,-7),t,-4),mac(mac(mac(k5,x,-8),y,18),t,-46),j);
    E delta=blend(mac(mac(k2a,y,-4),t,8),mac(mac(k2b,x,-2),t,3),j);
    E width=blend(mac(mac(mac(plusI(k,1),x,21),y,-55),t,89),mac(mac(mac(k2b,x,4),y,3),t,-45),j);
    E m=addE(addE(base,a0),mulE(t,mac(mulE(j,s),b,64)));
    E os=subE(E(1,0),s);
    E gate=mulE(subE(os,s),m), act=subE(mulE(os,m),delta);
    E small=subE(mulE(os,addE(low,a0)),delta);
    E up=plusI(octE(v+7,7),-(1<<19)), rem=plusI(octE(v+14,2),-8), carry=plusI(octE(v+16,3),-64);
    E span=subE(mulE(subE(E(1,0),t),addE(a0,b)),width);
    E congruence=mac(subE(mulE(small,octE(v+7,2)),rem),carry,-16);
    E checks=addE(mulE(tags[21],span),mulE(tags[22],congruence));
    if (ranges)
        for (uint l=0;l<21;++l)
            checks=addE(checks,mulE(tags[l],rangeH(l,v[l])));
    E z=addE(mulE(c[0],gate),mulE(c[1],up));
    for (uint b=0;b<2;++b) {
        E q=v[19+b];
        E h=plusI(mulE(mulE(mulE(q,plusI(q,-1)),mac(E(7,0),q,-2)),inv[1]),-1);
        z=addE(z,addE(mulE(c[4+2*b],plusI(q,-3)),mulE(c[5+2*b],h)));
    }
    z=addE(mulE(z,linI(a,r)),mulE(mulE(c[3],linI(eq,r)),checks));
    if (w)
        z=addE(z,mulE(mulE(c[2],linI(w,r)),subE(mulE(act,up),rem)));
    return z;
}

inline E pairH(device const uchar *src, device const E *values, uint piece, uint i,
               uint l, int r, uint j, uint depth) {
    uint index=((piece%3*21+l) << (18-j)) + i;
    if (!j) {
        int x=interpI(gatePair(src,piece%3,i,l),r);
        return plusI(E(0),x);
    }
    E x,y;
    if (j==1) {
        uint q=key(src,index>>1);
        x=values[q&63];
        y=values[q>>6];
    } else if (j<depth) {
        x=readCell(src,values,values,index,j,depth);
        y=readCell(src,values,values,index+1,j,depth);
    } else {
        uint k=((piece << (18-j))+i)*21+l;
        x=values[k];
        y=values[k+21];
    }
    E q=mac(x,subE(y,x),r);
    return j<depth ? plusI(q,4) : q;
}

kernel void gate_message(device const uchar *s0, device const uchar *s1, device const uchar *s2,
                         device const E *values, device const E *coeff, device const E *tags,
                         device const E *down, device const E *columns, device E *out,
                         constant Params &p [[buffer(10)]], uint tid [[thread_position_in_grid]]) {
    uint i=(tid%p.n)*2, piece=(tid/p.n)%9, sample=tid/(9*p.n), tile=piece/3;
    uint width=1024>>p.j, line=i/width, col=i%width;
    uint layer=(piece%3*256+line)/(p.mode & 255);
    device const uchar *src=tile==0?s0:(tile==1?s1:s2);
    device const E *c=coeff+(piece*256+line)*8;
    device const E *tag=tags+piece*23;
    device const E *w=layer<28 ? down+(layer*3+tile)*width+col : nullptr;
    device const E *a=columns+col;
    E term;
    if (p.mode&256) {
        term=firstH(src,c,tag,w,a,a+width,piece%3,i,sample);
    } else {
        int r=sample ? int(sample+1) : 0;
        E v[21];
        for (uint l=0;l<21;++l)
            v[l]=pairH(src,values,piece,i,l,r,p.j,p.k);
        term=fieldH(v,c,tag,w,a,a+width,columns+width*2,r,p.j>=2);
    }
    E z=groupSum(term);
    if (!(tid&31)) out[tid>>5]=z;
}

