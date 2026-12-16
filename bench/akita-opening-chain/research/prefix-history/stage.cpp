// I0523 and I0525. Call the same ladder with one stabilizer per mass.
#include "../discrete-radius/radius.cpp"
static w ceilp(w a, w b) { return (a+b-1)/b; }
extern "C" void apply(z p,z h,z rows,const z *x,int32_t *y,z *log) {
    assert(14<=p && p<=20 && (h==8 || h==10));
    w E=w(4295)<<(22+2*p);
    z R=32<<h, L=R+16+(R+16383)/16384, W=z(1)<<(h+12);
    for (z i=0;i<rows;++i,x+=n,y+=n,log+=22) {
        one(R,x,y,log,E);
        z d=log[0],a=log[1],S=log[5],M=log[6],l1=log[9];
        assert(S<=sq(L) && log[2]>=1 && log[2]<=32);
        w J=0;
        if (l1) {
            for (z j=0;j<n;++j) {
                z v=rn(x[j],a)-y[j];
                J+=2*w(v)*(x[j]-w(a)*y[j])-a*sq(v);
            }
            assert(0<J && J<(w(1)<<62));
        }
        w U=std::max(w(W-1),std::min(sq(L),sq(R)-ceilp(E,sq(d))+W/2));
        w V=U-W+1, c=ceilp(E,d), f=ceilp(E,a);
        w A=(d-a)*(V+sq(R))+f-c+J, B1=A+(d-a)*(W-1);
        w e=d*(sq(R)-S)-c-2*w(M);
        w g=(d-a)*(S+sq(R))+f-c+J-1-e;
        assert(e>=0 && g>=0);
        w jb=w(l1)*(d+2*w(d-a)*L)+sq(l1)*a;
        bool ok=A>=1 && B1<=w(1)<<60 && V<=S && S<=U && sq(d)*U<=w(1)<<114 &&
                d*(sq(R)-V)-c<=w(1)<<63 && d*(U-sq(R))+c<=w(1)<<63 &&
                jb<(w(1)<<62);
        z q=0,choice=0,cost=0,t=0;
        if (ok) {
            q=63-__builtin_clzll(uint64_t(A));
            w N=w(1)<<q;
            ok=B1<=A+N;
            if (ok) {
                cost=1+(B1>2*N);
                choice=e<N ? 0 : g<N ? 1 : 2;
                assert(choice<2 || cost==2);
                w u=choice==0 ? e : choice==1 ? g : e-(A-N);
                assert(0<=u && u<N && A<=e+g+1 && e+g+1<=B1);
                t=z(u);
            }
        }
        // Count each virtual low once. All additional partial digits are early.
        z other[]={h,z(J),z(!ok),ok ? z(U-S) : 0,ok ? q : 0,cost,choice,t,
                   ok ? (q+15)/16+(h+27)/16 : 0,ok ? q+h+12-32 : 0};
        std::copy_n(other,10,log+12);
    }
}
