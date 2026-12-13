// Exact untimed oracle for a circulant public matrix. No model weights are loaded.
#include "sampled.h"
#include <algorithm>
#include <cassert>
#include <iostream>
#include <fstream>
#include <vector>
#include <string>
using namespace sample;
using u=uint64_t;
using Vec=std::vector<u>;
u addG(u a,u b){u x=a+b;return x<a?x+(0xffffffffULL):x>=gold?x-gold:x;}
u mulG(u a,u b){return __uint128_t(a)*b%gold;}
u power(u a,u b){u r=1;for(;b;b>>=1,a=mulG(a,a))if(b&1)r=mulG(r,a);return r;}
void ntt(Vec& a,bool inv){
    int n=a.size();
    for(int i=1,j=0;i<n;++i){
        int k=n>>1;for(;j&k;k>>=1) j^=k;j^=k;
        if(i<j)std::swap(a[i],a[j]);
    }
    for(int L=1;L<n;L*=2){
        u d=power(7,(gold-1)/(L*2));if(inv)d=power(d,gold-2);
        for(int i=0;i<n;i+=L*2){
            u w=1;
            for(int j=0;j<L;++j,w=mulG(w,d)){
                auto x=a[i+j],y=mulG(a[i+j+L],w);
                a[i+j]=addG(x,y);a[i+j+L]=x>=y?x-y:gold-(y-x);
            }
        }
    }
    if(inv){u dn=power(n,gold-2);for(auto& e:a)e=mulG(e,dn);}
}
Vec extend(const Vec& a){
    Vec c=a,y=a;ntt(c,true);
    for(int j=1;j<4;++j){
        Vec v=c;u d=power(7,(gold-1)/(4*C)*j),p=1;
        for(auto& x:v){x=mulG(x,p);p=mulG(p,d);}
        ntt(v,false);y.insert(y.end(),v.begin(),v.end());
    }
    return y;
}
template<class V> void save(std::ofstream& out,const V& v){out.write((char*)v.data(),v.size()*sizeof(v[0]));assert(out);}
template<class V> void take(std::ifstream& in,V& v){in.read((char*)v.data(),v.size()*sizeof(v[0]));assert(in);}
void generate(){
    Vec a(C);
    for(int i=0;i<C;i++)a[i]=addG(gold-4096,rnd(i)&8191);
    Vec y=extend(a);std::ofstream base("cycles",std::ios::binary);save(base,y);
    ntt(a,false);
    std::ofstream out("responses",std::ios::binary);
    for(int c=0;c<24;++c)for(int h=0;h<3;++h){
        Vec v(C);
        for(int i=0;i<m;i++){auto& x=v[(-i)&(C-1)];x=addG(x,coefficient(c,h,i));}
        ntt(v,false);for(int i=0;i<C;i++)v[i]=mulG(v[i],a[i]);ntt(v,true);
        auto w=extend(v);
        for(int t:{0,C+579,2*C+7,4*C-1}){
            u q=0;uint32_t j=t;
            for(int i=0;i<m;i++)q=addG(q,mulG(coefficient(c,h,i),encoded(y.data(),&j,0,i)));
            assert(q==w[t]);
        }
        save(out,w);
    }
    std::cout<<"24x3 cyclic convolutions, 288 independent direct Goldilocks dots OK\n";
}
int main(int argc,char** argv){
    if(argc==1){generate();return 0;}
    assert(argc==4);
    std::string path=std::string(argv[1])+"/";int logk=std::stoi(argv[2])-22,k=1<<logk,B=std::stoi(argv[3]);
    Vec y(4*C);std::ifstream base("cycles",std::ios::binary);take(base,y);
    std::vector<uint32_t> j(k);std::ifstream choices(path+"indices",std::ios::binary);take(choices,j);
    std::vector<Ext> alpha(B*18),pt(22+logk),endpoints(B+1);
    std::ifstream in(path+"check",std::ios::binary);take(in,alpha);take(in,pt);take(in,endpoints);
    auto eq=[](Ext a,Ext b){return a.c0==b.c0&&a.c1==b.c1;};
    std::vector<Ext> chi(m),eta(k);
    for(int i=0;i<m;i++)chi[i]=eq_weight(i,&pt[1],21);
    for(int s=0;s<k;s++)eta[s]=eq_weight(s,&pt[22],logk);
    Ext expected{};
    for(int s=0;s<k;s++){
        Ext low{},high{};
        for(int i=0;i<m;i++){
            u x=encoded(y.data(),j.data(),s,i);
            low=low+scale(chi[i],uint32_t(x));high=high+scale(chi[i],x>>32);
        }
        expected=expected+eta[s]*akita_cuda::fold(low,high,pt[0]);
    }
    assert(eq(expected,endpoints[B]));
    for(int c=0;c<B;c++){
        Ext sum{};
        for(int i=0;i<m;i++){
            Ext val{};
            for(int h=0;h<3;h++){
                u x=coefficient(c,h,i);
                for(int d=0;d<6;d++,x>>=11)val=val+scale(alpha[18*c+6*h+d],x&2047);
            }
            sum=sum+val*chi[i];
        }
        assert(eq(sum,endpoints[c]));
    }
    std::cout<<"k="<<k<<" B="<<B<<" recomputed "<<B+1<<" terminal factors OK\n";
}
