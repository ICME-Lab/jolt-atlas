// I0278. Integer screening of centered square bounds on the Q10 zero tail.
// Each row uses complete contiguous blocks anchored at key zero.
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
using I = int64_t;
using Z = __int128_t;
constexpr Z prime = (Z(1)<<64)-59;
constexpr I threshold = 63L<<20;
constexpr int centers = 23;

static I center(int j) { return I(2+(j&1)) << (18+j/2); }
static I root(Z x) {
    I r = std::sqrt((long double)x);
    while (Z(r)*r < x) ++r;
    while (r && Z(r-1)*(r-1) >= x) --r;
    return r;
}
static Z sq(I a) { return Z(a)*a; }

extern "C" void screen(int n, const I *scores, I q2, I k2, I *stats, I *meta) {
    I A = root(Z(q2)*k2);
    assert(A < (1L<<54));
    meta[0] = A;
    for (int i=0; i<n; i++) {
        auto s = scores+i*n;
        I m = *std::max_element(s,s+i+1);
        I offset = m-s[i];
        assert(0<=offset && offset<(1L<<32));
        meta[1] = std::max(meta[1],offset);
        meta[2] += offset==0;
        meta[3] += offset >= (1L<<29);
        I row = 0, marked = 0;
        for (int j=0; j<=i; j++) {
            assert(-A<=s[j] && s[j]<=A);
            I gap = s[i]+offset-s[j];
            assert(0<=gap && gap<(1L<<32));
            bool chosen = !gap && !row;
            I u = chosen ? 1 : gap>>16;
            I r = gap-(u<<16);
            assert(0<=u && u<65536 && (r==-65536 || (r>=0 && r<65536)));
            assert((u>>4)==(gap>>20));
            row += r==-65536;
            marked += (r==-65536)*gap;
            meta[4] += (gap==0 && !chosen);
            meta[5] += gap>=threshold;
            meta[6] = std::max(meta[6],gap);
        }
        assert(row==1 && marked==0);
        for (int j=0; j+4<=i+1; j+=4) {
            I S = 0, lo = (1L<<50);
            Z R = 0;
            for (int power=2; power<=6; power++) {
                int B=1<<power;
                if (j%B || j+B>i+1) break;
                for (int a=(power==2?0:B/2); a<B; a++) {
                    I d=m-s[j+a]-threshold;
                    S+=d;
                    R+=sq(d);
                    lo=std::min(lo,d);
                }
                I *v=stats+16*(power-2);
                v[0]++;
                v[1]+=lo>=0;
                if (S<0 || sq(S)<(B-1)*R) continue;
                assert(lo>=0);
                v[2]++;
                bool grid=false, head=false, rowcap=false;
                int occ=5;
                // Test the finite list from smallest to largest. It contains c=2^30.
                for (int a=0; a<centers; a++) {
                    I c=center(a);
                    Z cap=sq(c);
                    if ((B-1)*cap-2*Z(c)*S+R>0) continue;
                    grid=true;
                    int bits=2*(19+a/2)+1+(a&1);
                    assert((Z(1)<<(bits-1))<=cap && cap<(Z(1)<<bits));
                    Z high=(Z(1)<<bits)-1;
                    bool uniform=B*sq(2*A+threshold+c)+high<prime;
                    bool tight=B*sq(std::abs(m-threshold-c)+A)+high<prime;
                    assert(!uniform || tight);
                    rowcap|=tight;
                    if (uniform) {
                        head=true;
                        occ=std::min(occ,(bits+15)/16);
                        if (a>=12 && a<=20) v[7+a-12]++;
                    }
                }
                v[3]+=grid;
                v[4]+=head;
                v[5]+=rowcap;
                if(head) v[6]+=occ;
            }
        }
    }
}
