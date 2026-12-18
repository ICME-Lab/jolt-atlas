// F5535-F5537. Unreduced totals have limbs at 0, 64 and 128 bits.
// Each ext product adds two wide terms to each coordinate. In the
// fixed schedule a lane never visits more than 32 items per call.
struct Column59 {
    U lo{},hi{};
    U32 top{};
    D void push(Wide x){
#ifdef __CUDA_ARCH__
        asm("{\n\t.reg .u64 l,h;\n\t"
            "add.cc.u64 l,%0,%3;\n\t"
            "addc.cc.u64 h,%1,%4;\n\t"
            "addc.u32 %2,%2,0;\n\t"
            "mov.u64 %0,l;\n\t"
            "mov.u64 %1,h;\n\t}"
            :"+l"(lo),"+l"(hi),"+r"(top):"l"(x.lo),"l"(x.hi));
#else
        U p=lo+x.lo,q=hi+x.hi,r=q+(p<lo);
        top+=(q<hi)|(r<q);lo=p;hi=r;
#endif
    }
    D U done()const{return fold59(lo,hi,top);}
};
struct Dot59 {
    Column59 a,b;
    D void add_product(E x,E y){
        a.push(wide(x.c0,y.c0));a.push(wide(add(x.c1,x.c1),y.c1));
        b.push(wide(x.c0,y.c1));b.push(wide(x.c1,y.c0));
    }
    D E finish()const{return {a.done(),b.done()};}
};
D E cross59(E a,E b,E c,E d){
    Dot59 v{};
    v.add_product(a,b);v.add_product(c,d);
    return v.finish();
}
// (2^64-1)^2+2^64-1 < 2^128. No third word from the first term.
D Wide plus59(Wide v,U d){
    U lo=v.lo+d;
    return {lo,v.hi+(lo<v.lo)};
}
D E fma59(E left,E x,E y){
    return {reduce_pair(plus59(wide(x.c0,y.c0),left.c0),wide(add(x.c1,x.c1),y.c1)),
            reduce_pair(plus59(wide(x.c0,y.c1),left.c1),wide(x.c1,y.c0))};
}
template<bool Fast> D E aff59(E a,E b,E r){
    if constexpr(Fast)return fma59(a,r,b-a);
    else return fold(a,b,r);
}
