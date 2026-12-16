// I0431. Expected inner products in physical units. No sampled states.
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
using namespace std;
using U=uint64_t;
struct Stamp {int n,s;};
double clock_ratio(Stamp a,Stamp b) {return ldexp(double(a.s)/b.s,a.n-b.n);}
struct Pair {double ee,ey,yy;};
struct Gram {
    // Active variables are E=window-reference and Y=reference.
    // Store each old group at its own last live clock.
    double C[16][16]{},e[16]{},y[16]{},w[16]{};
    Stamp end[16]{};
    int first=0,size=0;
    Pair g{};
    int at(int i) const {return (first+i)&15;}
    void jump(Stamp p,Stamp q,int W) {
        if (q.n-p.n>W) {
            g.ee=g.yy; g.ey=-g.yy;
            first=size=0;
            return;
        }
        int t=at(size);
        assert(size<=W&&W<=12);
        end[t]=p;
        // New frozen component is E+Y minus all previously frozen components.
        e[t]=g.ee+g.ey; y[t]=g.ey+g.yy;
        for (int i=0;i<size;i++) {
            int a=at(i);
            w[a]=clock_ratio(end[a],p);
            e[t]-=w[a]*e[a];
            y[t]-=w[a]*y[a];
        }
        C[t][t]=e[t]+y[t];
        for (int i=0;i<size;i++) {
            int a=at(i);
            double v=e[a]+y[a];
            for (int j=0;j<size;j++) {
                int b=at(j);
                v-=w[b]*C[a][b];
            }
            C[t][a]=C[a][t]=v;
            C[t][t]-=w[a]*v;
        }
        w[t]=1; size++;
        while (size&&q.n-end[first].n>W) {
            int a=first;
            g.ee+=w[a]*(w[a]*C[a][a]-2*e[a]);
            g.ey-=w[a]*y[a];
            first=at(1); size--;
            for (int j=0;j<size;j++) e[at(j)]-=w[a]*C[a][at(j)];
        }
    }
    void step(Stamp p,Stamp q,int W,double d,double K) {
        if (p.n!=q.n) jump(p,q,W);
        double a=clock_ratio(p,q),t=a-d;
        double mu=1-.5/K,lambda=1-.75/K;
        for (int i=0;i<size;i++) {
            int j=at(i);
            e[j]=mu*(a*e[j]+t*y[j]);
            y[j]*=mu*d;
        }
        g={lambda*(a*a*g.ee+2*a*t*g.ey+t*t*g.yy),lambda*d*(a*g.ey+t*g.yy),
           lambda*d*d*g.yy+.25};
    }
};

// Compare with every sequence of coordinate keys and every unit impulse.
void verify() {
    constexpr int N=8;
    int cases=0;
    for (int K : {1,2}) for(int W=0;W<=4;W++) for(int rule=0;rule<3;rule++) {
        Stamp p[N+1]={{0,16}};
        double d=.81;
        Gram a;
        for(int i=1;i<=N;i++){
            int n=rule==0?i/2:rule==1?i:i+(i>=5?2:0);
            p[i]={n,16+(rule==0?i%2:i%3)};
            a.step(p[i-1],p[i],W,d,K);
        }
        Pair sum{};
        int count=K==1?1:(1<<N);
        for(int mask=0;mask<count;mask++)for(int impulse=1;impulse<=N;impulse++) {
            double X[N+1][2]{},Y[2]{},Z[2]{};
            for (int i=1;i<=N;i++) {
                int k=(mask>>(i-1))&1;
                for (int j=0;j<2;j++) {
                    Y[j]*=d;
                    Z[j]=0;
                    for (int h=1;h<i;h++)if(p[i].n-p[h].n<=W)
                        Z[j]+=clock_ratio(p[h],p[i])*X[h][j];
                }
                double v=i==impulse;
                X[i][k]=.5*(v-Z[k]);
                Z[k]+=X[i][k];
                Y[k]+=.5*(v-Y[k]);
            }
            for (int j=0;j<K;j++) {
                double E=Z[j]-Y[j];
                sum.ee+=E*E/count; sum.ey+=E*Y[j]/count; sum.yy+=Y[j]*Y[j]/count;
            }
        }
        assert(abs(a.g.ee-sum.ee)<1e-12&&abs(a.g.ey-sum.ey)<1e-12&&abs(a.g.yy-sum.yy)<1e-12);
        cases++;
    }
    fprintf(stderr,"checked %i exact key sweeps\n",cases);
}
int main() {
    verify();
    static int lookup[13][65536];
    for(int w=5;w<=12;w++)for(int j=0;j<65536;j++)
        lookup[w][j]=int((1<<(17-w))*exp2((j+.5)/65536)+.5);
    unsigned long long inc;
    int W,N;
    double rate;
    while(scanf("%d %llu %lf %d",&W,&inc,&rate,&N)==4) {
        double d=exp2(-rate);
        Stamp prev={0,1<<(17-W)};
        array<Gram,3> a{};
        for(int i=1;i<=N;i++) {
            U t=inc*i;
            Stamp next={int(t>>32),lookup[W][(t>>16)&65535]};
            a[0].step(prev,next,W,d,1);
            a[1].step(prev,next,W,d,16);
            a[2].step(prev,next,W,d,128);
            prev=next;
        }
        printf("%d %d",prev.n,prev.s);
        for (const auto &z:a) printf(" %.17g %.17g %.17g",z.g.ee,z.g.ey,z.g.yy);
        printf("\n");
    }
}
