// One local input plane. Field operations use the same two 64-bit residues as the model control.
#include "../single-root/dense.cu"
#include <array>
#include <cstdio>
#include <cassert>
using namespace std;
using Bits=array<E,7>;
using Table=array<E,128>;
constexpr E zero{0,0},one{1,0};
inline E mix(E a,E b,E x){return a+(b-a)*x;}
inline E select(Table v,const Bits& bits){
    int n=128;
    for(auto b:bits){
        n/=2;
        for(int j=0;j<n;j++)v[j]=mix(v[2*j],v[2*j+1],b);
    }
    return v[0];
}
struct Cell{
    E x,s,u,z;
    Cell at(const Cell& b,E t)const{
        return {mix(x,b.x,t),mix(s,b.s,t),mix(u,b.u,t),mix(z,b.z,t)};
    }
};
static Cell values[1024][1024];
template<class T> void read(T& x){assert(fread(&x,sizeof(x),1,stdin)==1);}
void write(E x){assert(fwrite(&x,sizeof(x),1,stdout)==1);}
int main(){
    array<unsigned char,1024> route;
    Table g,dn;
    array<E,1024> low,row,time_w;
    array<E,20> coins;
    E B;
    read(route);read(g);read(dn);read(low);read(row);read(time_w);read(B);read(coins);
    read(values);
    assert(getchar()==EOF);
    array<Bits,1024> bits;
    for(int t=0;t<1024;t++)for(int b=0;b<7;b++)bits[t][b]=route[t]>>b&1?one:zero;
    int n=1024;
    for(int j=0;j<10;j++){
        n/=2;
        E c=coins[j],sums[4]{};
        for(int t=0;t<1024;t++){
            E a=g[route[t]],b=dn[route[t]];
            E subtotal[4]{};
            for(int i=0;i<n;i++){
                const Cell x=values[t][2*i],y=values[t][2*i+1];
                for(U k=0;k<4;k++){
                    E z{k,0};
                    Cell v=k==0?x:k==1?y:x.at(y,z);
                    E f=mix(low[2*i],low[2*i+1],z);
                    E h=mix(row[2*i],row[2*i+1],z);
                    subtotal[k]=subtotal[k]+f*(a*v.x+b*v.s*v.u)-B*h*v.z;
                }
                values[t][i]=x.at(y,c);
            }
            for(int k=0;k<4;k++)sums[k]=sums[k]+time_w[t]*subtotal[k];
        }
        for(int i=0;i<n;i++){
            low[i]=mix(low[2*i],low[2*i+1],c);
            row[i]=mix(row[2*i],row[2*i+1],c);
        }
        for(int k=0;k<4;k++)if(k!=1)write(sums[k]);
    }
    n=1024;
    auto fold=[](Bits a,const Bits& b,E z){
        for(int j=0;j<7;j++)a[j]=mix(a[j],b[j],z);
        return a;
    };
    for(int j=10;j<20;j++){
        n/=2;
        E c=coins[j],sums[11]{};
        for(int i=0;i<n;i++){
            Cell x=values[2*i][0],y=values[2*i+1][0];
            for(U k=0;k<11;k++)if(k!=1){
                E z{k,0};
                Bits q=fold(bits[2*i],bits[2*i+1],z);
                Cell v=x.at(y,z);
                E tw=mix(time_w[2*i],time_w[2*i+1],z);
                E l=select(g,q)*v.x+select(dn,q)*v.s*v.u;
                sums[k]=sums[k]+tw*(low[0]*l-B*row[0]*v.z);
            }
            bits[i]=fold(bits[2*i],bits[2*i+1],c);
            time_w[i]=mix(time_w[2*i],time_w[2*i+1],c);
            values[i][0]=x.at(y,c);
        }
        for(int k=0;k<11;k++)if(k!=1)write(sums[k]);
    }
    return 0;
}
