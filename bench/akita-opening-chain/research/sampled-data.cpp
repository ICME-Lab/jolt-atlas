// Exact untimed oracle for a circulant public matrix. No model weights are loaded.
#include "sampled.h"
#include <algorithm>
#include <cassert>
#include <iostream>
#include <fstream>
#include <vector>
#include <string>
using namespace sample;
#include "sampled-ntt.h"
template<class V> void save(std::ofstream& out,const V& v){out.write((char*)v.data(),v.size()*sizeof(v[0]));assert(out);}
template<class V> void take(std::ifstream& in,V& v){in.read((char*)v.data(),v.size()*sizeof(v[0]));assert(in);}
void generate(bool model_only){
    Vec a(C);
    for(int i=0;i<C;i++)a[i]=addG(gold-4096,rnd(i)&8191);
    Vec y=extend(a);std::ofstream base("cycles",std::ios::binary);save(base,y);
    if(model_only)return;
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
    if(argc==1||(argc==2&&std::string(argv[1])=="model")){generate(argc==2);return 0;}
    if(argc==2 && std::string(argv[1])=="sums"){
        std::ofstream out("sums",std::ios::binary);
        Vec sums(24*3);
        for(int i=0;i<24*3;i++)for(int j=0;j<m;j++)
            sums[i]=addG(sums[i],coefficient(i/3,i%3,j));
        save(out,sums);return 0;
    }
    if(argc==4&&std::string(argv[1])=="member"){
        int c=std::stoi(argv[3]);
        std::ifstream file(argv[2],std::ios::binary);
        std::vector<Ext> alpha(18),pt(29),last(1);
        take(file,alpha);take(file,pt);take(file,last);
        assert(file.peek()==EOF);
        Ext actual{};
        for(int i=0;i<m;i++){
            Ext v{};
            for(int h=0;h<3;h++){
                auto x=coefficient(c,h,i);
                for(int j=0;j<6;j++,x>>=11)v=v+scale(alpha[h*6+j],x&2047);
            }
            actual=actual+v*eq_weight(i,&pt[1],21);
        }
        return actual.c0==last[0].c0&&actual.c1==last[0].c1?0:1;
    }
    assert(argc==4);
    std::string path=std::string(argv[1])+"/";int logk=std::stoi(argv[2])-22,k=1<<logk,B=std::stoi(argv[3]);
    Vec y(4*C);std::ifstream base("cycles",std::ios::binary);take(base,y);
    std::vector<uint32_t> j(k);std::ifstream choices(path+"indices",std::ios::binary);take(choices,j);
    std::vector<Ext> e(bandBits),alpha(B*D),pt(22+logk),endpoints(B+1);
    std::ifstream in(path+"check",std::ios::binary);if(bandBits)take(in,e);take(in,alpha);take(in,pt);take(in,endpoints);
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
                for(int d=0;d<digits;d++,x>>=width)val=val+scale(alpha[D*c+digits*h+d],x&digitMask);
            }
            if(bandBits)val=val*eq_weight(i/bandRows,e.data(),bandBits);
            sum=sum+val*chi[i];
        }
        assert(eq(sum,endpoints[c]));
    }
    std::cout<<"width="<<width<<" k="<<k<<" B="<<B<<" recomputed "<<B+1<<" terminal factors OK\n";
}
