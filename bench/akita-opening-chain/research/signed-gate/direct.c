/* Check each signed matrix from its per-neuron integer summands.
 * Input bounds are required by validate.py. */
#include <stdint.h>
typedef __int128 I;
typedef unsigned __int128 U;
void rebuild(int sign, const int64_t *d, const int64_t *a, const int64_t *b,
             const int64_t *g, const int64_t *u, uint64_t *s) {
    const int n=1024,m=3072;
    for(int i=0;i<n;i++){
        I row[1024]={0};
        for(int t=0;t<m;t++){
            int k=t*n;
            int64_t mass=d[t]<0?-d[t]:d[t], z=65536*sign*d[t];
            I x=(I)a[t]*mass*u[k+i]+(I)z*g[k+i];
            I y=(I)b[t]*mass*g[k+i]+(I)z*u[k+i];
            for(int l=i;l<n;l++)
                row[l]+=x*u[k+l]+y*g[k+l];
        }
        for(int l=i;l<n;l++){
            U z=row[l]<0?(U)(-row[l]):(U)row[l];
            s[2*(i*n+l)]=(uint64_t)z;
            s[2*(i*n+l)+1]=(uint64_t)(z>>64);
        }
    }
}
