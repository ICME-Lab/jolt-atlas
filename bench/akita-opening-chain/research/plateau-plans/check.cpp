// I0293. Exhaust the actual causal cells and both ends of each clipped bin.
#include <algorithm>
#include <cassert>
#include <cstdint>
using i64 = int64_t;
constexpr int L = 1<<20;

extern "C" void head(int n, int T, int head_id, const i64* z, const i64* e,
                     int* counts, int* tiles, i64* out) {
    const int body = T*T/2, tail = T/2;
    for (int t=0; t<n; ++t) {
        auto row = z+n*t;
        auto win = std::max_element(row,row+t+1);
        i64 den = 0;
        int hits = 0;
        for (int i=0; i<=t; ++i) {
            i64 d = *win-row[i];
            assert(d>=0 && d<=761179291);
            bool mark = win==row+i;
            int j=d>>20, u=d&(L-1);
            int label=e[j];
            den += label;
            hits += mark;
            ++out[0];
            out[1] += label>0;
            out[2] += d==0;
            out[3] = std::max(out[3],d);
            out[4] += j>=256;
            out[5] += j>=512;
            out[6] += j>=255;
            out[7] += j>=511;
            out[8] += j>=447;
            out[9] += j>=639;
            int r=t<T/2?t:T-1-t;
            int loc=t<T/2 ? r*T+i : i<t ? r*T+T-1-i : body+r;
            assert(loc>=0 && loc<body+tail);
            int idx=loc<body ? head_id*body+loc : 448*body+head_id*tail+loc-body;
            int k=0;
            for(int w=8; w<=10; ++w) {
                int M=(1<<w)-1, S=M-63;
                int v=j<63?0:(j-63)/S;
                int q=mark?-1:j-v*S;
                int centered=q+1-(1<<(w-1));
                assert(centered>=-(1<<(w-1)) && centered<(1<<(w-1)));
                int a=d-q*L, b=-2-q;
                assert(b>=-1-M && b<=-1 && v<(1<<(10-w)));
                assert((a==L)==mark && (b==-1)==mark);
                assert((b==-1?e[0]:e[-2-b])==label);
                if(!mark) {
                    assert(a==v*S*L+u && a+q*L==d);
                    ++counts[k+v*L+u];
                }
                if(q<63) {
                    assert(a<=L && a>=0);
                    if(w==8) tiles[idx/128]+=a;
                }
                k+=(1<<(10-w))*L;
            }
        }
        assert(hits==1);
        out[10]=std::max(out[10],den);
    }
}

extern "C" void clipped(int w, i64* out) {
    const int M=(1<<w)-1, J=2307, S=M-J, max_d=1072693504;
    const int K=(max_d/128+1-J+S-1)/S;
    for(int j=0;j<=max_d/128;++j) {
        for(int r : {0,127}) {
            if(j*128+r>max_d) continue;
            int t=j<J?0:(j-J)/S;
            int q=j-t*S, d=j*128+r, a=d-q*128;
            assert(0<=q && q<M && t<K && a==t*S*128+r && a!=128);
            assert(q==j || (q>=J && j>=J));
            assert(q<J ? a<128 : a>=0);
            ++out[0];
            out[1]=std::max(out[1],i64(a));
            out[2]=std::max(out[2],i64(q));
        }
    }
    out[3]=K;
}
