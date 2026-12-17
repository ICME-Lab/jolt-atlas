#include "../split-opening/split.cu"
// One 256-coefficient ring per position. F3876 and F3877.
GPU void digitFold(const short* w,const u* offsets,u mass,u bits,int* out) {
    __shared__ int win[512];
    int a=0,b=0;
    u i=group(),k=tid();
    for(u r=0;r<2*M;++r) {
#pragma unroll
        for(u j=0;j<2;++j) {
            u t=k+j*T;
            int x=w[(r*2048+i)*256+t];
            int y=bits==8 ? ((x+128)&255)-128 : x;
            win[t]=y;win[t+256]=-y;
        }
        sync();
        for(u j=0;j<mass;++j){
            u start=offsets[r*mass+j]+k;
            a+=win[start&511];b+=win[(start+T)&511];
        }
        sync();
    }
    out[i*256+k]=a;out[i*256+k+T]=b;
}
