/* I0457. All Gram entries fit 53 magnitude bits. Products and one
 * addition fit signed 128 bits. Round up the absolute value once. */
#include <stdint.h>
typedef __int128 Z;
void packed(int n, int mode, int shift, const int64_t *u, const int64_t *g,
            const int64_t *c, double *a) {
    Z bias = ((Z)1 << shift) - 1;
    for (int i=0; i<n; i++) {
        for (int j=i; j<n; j++) {
            int k=i*n+j;
            Z v=u[k], w=g[k], t;
            switch(mode) {
                case 0: t=v; break;
                case 1: t=v*v; break;
                case 2: t=w*w; break;
                case 3: t=v*w; break;
                default: t=v*w + (Z)c[k]*c[j*n+i]; break;
            }
            if(t<0)t=-t;
            a[k]=a[j*n+i]=(double)(int64_t)((t+bias)>>shift);
        }
    }
}
