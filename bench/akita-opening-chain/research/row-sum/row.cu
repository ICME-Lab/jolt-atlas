// Seven row coins leave an ordinary scalar and a public time vector.
// Keep only the clamped input to each rotating Q/K pair.
#include "../shift-opening/shift.cu"

DEV E lateDot(const short *x,const E *w,int k){
    E z={};
    for(int j=0;j<1024;j++)z=z+scale(w[j],x[5120*j+k]);
    return z;
}
#ifdef __CUDA__
GPU void scaleDirect(E *v,E alpha){
    int j=by_index()*C*N+39*N+bx()*256+lane();
    v[j]=v[j]*alpha;
}
GPU void lateInput(const short *x,const E *w,const int *base,const E *tags,E *v){
    int s=by_index(),k=bx()*256+lane();
    E z=lateDot(x+s*1024*5120,w,k);
    for(int i=0;i<6;i++)v[s*C*N+permute(base[i]+k)]=z*tags[i];
}
#else
extern "C" void hostLate(const short *x,const E *w,E *out){
    for(int k=0;k<5120;k++)out[k]=lateDot(x,w,k);
}
#endif
