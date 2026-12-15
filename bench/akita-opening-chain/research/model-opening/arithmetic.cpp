// Direct independent negacyclic products for two 64-bit setup rows and 17 positions.
#include "inner.cu"
#include <cassert>
#include <cstdio>
#include <random>
using Big=__int128;
constexpr int L0=17;
U key[2][L0][D];
int w[L0][D];
U32 v[2][2][3][D];
W roots[2][D];
void transform(U32 *s,U32 m){
    for(int n=1;n<=256;n*=4){
        for(int j=0;j<256;j++)level<false>(s,j,n,roots[0],m);
        for(int i=0;i<D;i++)assert(s[i]<4*m);
    }
}
W make(U32 x,U32 m){return {x,U32((U(x)<<32)/m)};}
void test(int id,U32 m,U32 root,U32 inv,U32 scale){
    U x=1,y=1;
    for(int i=0;i<D;i++){
        int t=0;
        for(int j=0;j<10;j++)t=2*t+((i>>j)&1);
        roots[0][t]=make(x,m);roots[1][t]=make(y,m);
        x=x*root%m;y=y*inv%m;
    }
    assert(x==m-1&&y==m-1);
    U32 a[D],z[D];
    for(int i=0;i<L0;i++){
        for(int t=0;t<D;t++)z[t]=m+w[i][t];
        transform(z,m);
        for(int r=0;r<2;r++)for(int l=0;l<3;l++){
            for(int t=0;t<D;t++)a[t]=limb(key[r][i][t],l,m);
            transform(a,m);
            for(int t=0;t<D;t++){
                W f=make(a[t]%m,m);
                auto &s=v[id][r][l][t];
                s=trim(s+times(z[t],f,m),2*m);
            }
        }
    }
    for(auto &row:v[id])for(auto &s:row){
        for(int j=0;j<D;j++)s[j]=trim(s[j],m);
        for(int n=256;n;n/=4)for(int j=0;j<256;j++)level<true>(s,j,n,roots[1],m);
        for(int j=0;j<D;j++)s[j]=U(s[j])*scale%m;
    }
}
int main(){
    std::mt19937_64 g(12345);
    for(int i=0;i<L0;i++)for(int t=0;t<D;t++){
        for(int r=0;r<2;r++)key[r][i][t]=(i==0?p-1:g()%p);
        w[i][t]=i==0?-4096:int(g()%8192)-4096;
    }
    test(0,1073692673,295993548,898357112,1072644145);
    test(1,1073668097,409813024,823179741,1072619593);
    for(int r=0;r<2;r++)for(int t=0;t<D;t++){
        Big total=0,z=0;
        for(int j=0;j<L0;j++)for(int i=0;i<D;i++)
            total+=Big(key[r][j][i])*w[j][(D+t-i)%D]*(i<=t?1:-1);
        for(int l=0;l<3;l++){
            I a=v[0][r][l][t],b=v[1][r][l][t];
            I u=(b-a)*357845678%1073668097;
            if(u<0)u+=1073668097;
            I f=a+u*1073692673;
            if(f>576394784491376640)f-=1152789568982753281;
            z+=Big(f)*(Big(1)<<(l==0?0:l==1?22:43));
        }
        assert(z==total);
    }
    puts("2048 direct integer coefficients passed with 17 positions, two rows and both CRT moduli");
}
