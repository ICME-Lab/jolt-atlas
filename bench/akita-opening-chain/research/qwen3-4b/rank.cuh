// I0766. This header is included inside namespace q4. The native
// library always keeps its original Ext and all serialized bytes.
#ifndef Q4_ARITH
#define Q4_ARITH 0
#endif
#if Q4_ARITH
struct alignas(16) E { U c0,c1; };
D E operator+(E a,E b){return {add(a.c0,b.c0),add(a.c1,b.c1)};}
D E operator-(E a,E b){return {sub(a.c0,b.c0),sub(a.c1,b.c1)};}
D E operator*(E x,E y){
#if Q4_ARITH==2
    // F5689. v^2=1-v.
    Wide p=wide(x.c0,y.c0);
    return {reduce_pair(p,wide(x.c1,y.c1)),
            reduce_pair(p,wide(sub(x.c0,x.c1),sub(y.c1,y.c0)))};
#else
    // F5688. Swap the operands in one control to test register reuse.
#if Q4_ARITH==1
    E a=x,b=y;
#else
    E a=y,b=x;
#endif
    U r=sub(a.c1,a.c0);
    Wide p=wide(a.c0,add(b.c0,b.c1));
    return {reduce_pair(p,wide(add(a.c1,r),b.c1)),reduce_pair(p,wide(r,b.c0))};
#endif
}
D E fold(E a,E b,E r){return a+r*(b-a);}
#else
using E=Ext;
#endif
static_assert(sizeof(E)==16 && alignof(E)==16);
constexpr E ONE{1,0};
#if Q4_ARITH==2
constexpr U BETA=17856189548685137308ULL;
constexpr E MARK{BETA,17265635023660723059ULL};
D E inside(Ext v){
    U b=reduce(wide(BETA,v.c1));
    return {add(v.c0,b),add(b,b)};
}
D Ext outside(E v){
    U h=(v.c1>>1)+(v.c1&1)*U(HALF_WORD);
    return {sub(v.c0,h),reduce(wide(v.c1,3873492862146870078ULL))};
}
D E at_mark(E v){
    return {reduce(wide(add(v.c0,add(v.c1,v.c1)),BETA)),
            reduce(wide(sub(add(v.c0,v.c0),v.c1),BETA))};
}
#else
constexpr E MARK{0,1};
D E inside(Ext v){return {v.c0,v.c1};}
D Ext outside(E v){return {v.c0,v.c1};}
D E at_mark(E v){return {add(v.c1,v.c1),v.c0};}
#endif
// A late commitment occupies 16 raw slots. Its byte string need not
// consist of field elements. The nonce lives in the fixed base field.
D Ext wire_field(const E* fields,int i,int raw){
    E v=fields[i];
    if(unsigned(i-raw)<16)return {v.c0,v.c1};
    return outside(v);
}

// F5763-F5767. At most 512 wide terms per coordinate for this grid.
#ifndef Q4_DOT
#define Q4_DOT 0
#endif
struct RunningSum {
    U lo{},hi{};
    U32 carry{};
    D void put(Wide p){
#ifdef __CUDA_ARCH__
        U x,y;
        U32 c;
        asm("{ .reg .u64 l,h;\n\t"
            "add.cc.u64 l,%3,%5;\n\t"
            "addc.cc.u64 h,%4,%6;\n\t"
            "addc.u32 %2,%7,0;\n\t"
            "mov.u64 %0,l; mov.u64 %1,h; }"
            : "=l"(x),"=l"(y),"=r"(c)
            : "l"(lo),"l"(hi),"l"(p.lo),"l"(p.hi),"r"(carry));
        lo=x;hi=y;carry=c;
#else
        U x=lo+p.lo,h=hi+p.hi,y=h+(x<lo);
        carry+=U32((h<hi)|(y<h));
        lo=x;hi=y;
#endif
    }
    D U value()const{return fold59(lo,hi,carry);}
};
struct WeightedDot {
#if Q4_DOT>=2
    RunningSum x,y;
    D void put(E a,E b){
#if Q4_ARITH==2
        Wide p=wide(a.c0,b.c0);
        x.put(p);y.put(p);
        x.put(wide(a.c1,b.c1));
        y.put(wide(sub(a.c0,a.c1),sub(b.c1,b.c0)));
#elif Q4_ARITH
        U r=sub(a.c1,a.c0);
        Wide p=wide(a.c0,add(b.c0,b.c1));
        x.put(p);y.put(p);
        x.put(wide(add(a.c1,r),b.c1));
        y.put(wide(r,b.c0));
#else
        x.put(wide(a.c0,b.c0));x.put(wide(add(a.c1,a.c1),b.c1));
        y.put(wide(a.c0,b.c1));y.put(wide(a.c1,b.c0));
#endif
    }
    D E value()const{return {x.value(),y.value()};}
#else
    E sum{};
    D void put(E a,E b){sum=sum+a*b;}
    D E value()const{return sum;}
#endif
};
