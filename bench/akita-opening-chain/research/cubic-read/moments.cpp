// I0488. Per-channel calibration and evaluation moments.
#include <cmath>
#include <cstdint>
#include <algorithm>
static constexpr int n=3072;
extern "C" void add(int t,const double *x,const int32_t *gate,const int32_t *up,
                    const int32_t *tab,double *gram) {
  for (int i=0;i<t;++i){
    for (int j=0;j<n;++j){
      const int a=gate[i*n+j],k=(a+32)>>6;
      const int f=k<-16384?0:k>16384?std::min(k,32768):tab[k+16384];
      double g=a*0x1p-16,u=up[i*n+j]*0x1p-20,b=g*u;
      double v[9]={u,b,b*g,b*u,b*x[i*4],b*x[i*4+1],b*x[i*4+2],b*x[i*4+3],u*f*0x1p-10};
      double *z=gram+j*81;
      for (int r=0;r<9;r++)
        for(int c=0;c<9;c++)z[9*r+c]+=v[r]*v[c];
    }
  }
}
