// I0486. Every coarse comparison and every induced direct edge.
#include <algorithm>
#include <cassert>
#include <cstdint>
using I=int64_t;
extern "C" void scan(int j,int n,int N,int V,int G, const int* col,const uint8_t* seen,
    const int* start,const int* site,const int* cap,const int* win,const int* H,
    const int* coarse,const int* orig, I* totals, uint8_t* active){
  assert(j%8==0 && n%8==0);
  for (int q=0;q<N;q++){
    I* out=totals+q*13;
    auto lo=start[q],hi=start[q+1];
    for (int b=0;b<n;b++){
      int i=j+b,g=col[i],a=coarse[q*n+b];
      int delta=cap[lo*G+g]-a;
      for(int f=lo+1;f<hi;f++) delta=std::min(delta,cap[f*G+g]-a);
      out[0]=std::max(out[0],I(delta));
      out[1]=std::max(out[1],I(-delta));
      int shift=delta<0 ? delta : delta/65536*65536;
      assert(delta-shift>=0 && delta-shift<65536);
      if(shift>0){ out[2]++; out[3]+=shift/65536; }
      if(delta>=0) continue;
      out[4]++;
      out[5]+=hi-lo;
      bool any=false;
      for(int f=lo;f<hi;f++){
        int t=site[f];
        if(a<=cap[f*G+g])continue;
        int score=orig[t*n+b];
        int gap=H[t]-1+1024*(i>=win[t])-score;
        assert(gap>=0 && gap<(1<<29));
        out[6]++;
        if(i==win[t]){out[7]++;continue;}
        out[8]++;
        out[9]+=gap>=65536;
        if(!seen[i]){
          any=true;
          out[10]++;
          out[11]+=gap>=65536;
          out[12]=std::max(out[12],I(gap));
        }
      }
      if(any)active[q*(V/8)+i/8] |= uint8_t(1U<<(i%8));
    }
  }
}
