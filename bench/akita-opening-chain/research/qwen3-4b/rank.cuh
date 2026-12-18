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
