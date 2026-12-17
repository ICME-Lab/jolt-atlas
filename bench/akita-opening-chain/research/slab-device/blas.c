// Keep the row-major CBLAS call from I0565, using the installed NumPy library.
#include <dlfcn.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#define SGEMM(I) void (*)(int,int,int,I,I,I,float,const float*,I,const float*,I,float,float*,I)
void cblas_sgemm(int order,int a,int b,int m,int n,int k,float alpha,
                 const float *u,int ldu,const float *v,int ldv,float beta,float *out,int ldout){
    const char *symbol=getenv("CPU_SGEMM");
    void *handle=dlopen(getenv("CPU_BLAS"),RTLD_NOW|RTLD_LOCAL);
    void *f=handle && symbol ? dlsym(handle,symbol) : NULL;
    if(!f)abort();
    if(strstr(symbol,"64"))
        ((SGEMM(int64_t))f)(order,a,b,m,n,k,alpha,u,ldu,v,ldv,beta,out,ldout);
    else
        ((SGEMM(int))f)(order,a,b,m,n,k,alpha,u,ldu,v,ldv,beta,out,ldout);
}
