// Four raw digits per endpoint, interpolated at b/(a+b). Both
// endpoints share each of the first two extension-field challenges.
constant int chordA[10]={1,0,1,2,1,2,-1,3,1,3};
constant int chordB[10]={0,1,1,1,2,-1,2,1,3,-1};
constant uint chordType[10]={0,0,1,2,2,3,3,4,4,5};
constant uint chordStart[24]={
    0,4096,54721,288977,523233,1230514,
    1937795,1938420,1944981,1973542,2002103,2085624,
    2169145,2169401,2171802,2181802,2191802,2220363,
    2248924,2248940,2249021,2249277,2249533,2250158
};
constant uint chordMax[4]={7,4,3,1};
constant uint chordNorm[6]={1,2,3,3,4,4};
constant ulong chordScale[6]={1ul,9223372036854775779ul,6148914691236517186ul,1ul,13835058055282163668ul,9223372036854775779ul};
constant ulong chordPoint[10]={0ul,1ul,9223372036854775779ul,6148914691236517186ul,12297829382473034372ul,18446744073709551556ul,2ul,13835058055282163668ul,4611686018427387890ul,9223372036854775778ul};
inline E baseScale(E x,ulong t){return E(mulp(x.x,t),mulp(x.y,t));}
inline E chordLine(device const E *v,uint i){
    return addE(v[0],baseScale(subE(v[1],v[0]),chordPoint[i]));
}
inline E chordValue(device const E *lut,uint group,uint q){
    uint c=chordMax[group/6], f=group%6, base=1+chordNorm[f]*c;
    E x=(f==3 || f==5) ? E(P-c,0) : E(0);
    for (uint i=0;i<4;++i) {
        x=mac(x,subE(lut[1u<<(3*i)],lut[0]),int(q%base));
        q/=base;
    }
    return baseScale(x,chordScale[f]);
}
inline uint chordAddr(device const uchar *src,uint i,uint s,uint kind){
    uint j=3*i, x=uint(src[j])|(uint(src[j+1])<<8)|(uint(src[j+2])<<16);
    uint f=chordType[s], c=chordMax[kind], base=1+c*chordNorm[f];
    int4 a=int4((uint4(x)>>uint4(0,3,6,9))&7u);
    int4 b=int4((uint4(x)>>uint4(12,15,18,21))&7u);
    uint4 d=uint4(chordA[s]*a+chordB[s]*b+((f==3||f==5) ? int(c) : 0));
    return chordStart[6*kind+f]+d.x+base*(d.y+base*(d.z+base*d.w));
}
kernel void init_d(device const E *lut,device E *out,uint i [[thread_position_in_grid]]){
    uint g=0;
    while(g<4 && chordStart[g+1]<=i) ++g;
    E x=chordValue(lut,g,i-chordStart[g]);
    out[i]=root(subE(x,E(4,0)),2);
}
kernel void chord_d(device const uchar *src,device const E *lut,device const E *eq,device E *out,
                    uint i [[thread_position_in_grid]]){
    E q=mulE(eq[i/128],eq[16384+128+(i%128)]);
    for(uint s=0;s<9;++s){
        E v=groupSum(mulE(q,lut[chordAddr(src,i,s,0)]));
        if(!(i&31)) out[s*65536+i/32]=v;
    }
}
