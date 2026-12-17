// I0616. Same 17 returned components on the Qwen3 dense core, two exact algorithms.
// Reuse only the arithmetic and transposed polynomial primitives from I0295.
#define main old_counter
#include "../dual-evaluation/verify.cpp"
#undef main
constexpr int N=2048, WIDE=1<<18, OFFSET=1<<17;
struct Pair { E v; F q=1; };
using Block=array<Pair,17>;
int block(int i) {return (OFFSET+i*N)/WIDE;}
int high(int i) {return (OFFSET/N+i)%(WIDE/N);}
Block stream(const VE& chi,E a,E b,E c) {
    Block sums{};
    for(int piece=0;piece<17;piece++){
        int first=max(0,piece*WIDE-OFFSET),end=min(N*N,(piece+1)*WIDE-OFFSET);
        E base=E{F(first)-F(N*N/2)};
        Pair d[5];
        for(int i=0;i<5;i++){
            E x=base+E{i+0u},den=(a-x)*(b-x);
            d[i]={(c-x)*conjg(den),norm2(den)};
        }
        for(int i=1;i<5;i++)for(int j=4;j>=i;--j) {
            d[j].v=d[j].v-d[j-1].v;
            d[j].q=d[j].q-d[j-1].q;
        }
        Pair acc;
        for(int j=first;j<end;++j){
            E w=chi[(OFFSET+j)%WIDE];
            acc.v=acc.v*d[0].q+(w*d[0].v)*acc.q;
            acc.q=acc.q*d[0].q;
            for(int u=0;u<3;u++)d[u].v=d[u].v+d[u+1].v;
            for(int u=0;u<4;u++)d[u].q=d[u].q+d[u+1].q;
        }
        sums[piece]=acc;
    }
    return sums;
}
using Returns=array<E,17>;
Returns evaluate(const Tree& tr,const VE& f,const VE& highw,E z) {
    z=z+E{F(N*N/2)};
    auto b=tr.evaluate(tr.shift(tr.lo.back(),z,true),true);
    auto a=tr.evaluate(tr.shift(f,z,false),false);
    VF q(N);
    for(int i=0;i<N;i++)q[i]=norm2(b[i]);
    batch(q);
    Returns ret{};
    for(int i=0;i<N;i++)ret[block(i)]=ret[block(i)]+highw[high(i)]*a[i]*conjg(b[i])*q[i];
    return ret;
}
int main(){
    Grid g(N,N,0,N,N,N*N);
    mt19937_64 rng(616);
    auto next=[&](){return E{rng(),rng()};};
    cout<<"case,cut,words,stream_add,stream_mul,stream_inv,setup_add,setup_mul,setup_inv,"
          "dual_add,dual_mul,dual_inv,blocks,zero_denominator,first_re,first_im"<<endl;
    for(string label:{"generic","equal","zero_mask","first","last","zero_weight_pole","below","above"}){
        VE point(18);
        for(auto& x:point)x=next();
        E a=next(),b=next(),t=next();
        if(label=="equal")b=a;
        if(label=="zero_mask"||label=="zero_weight_pole")point[0]=E{};
        if(label=="first")a=E{}-E{N*N/2};
        if(label=="last"||label=="zero_weight_pole")b=E{N*N/2-1};
        if(label=="below")a=E{}-E{N*N/2+1};
        if(label=="above")b=E{N*N/2};
        bool pole=label=="first"||label=="last"||label=="zero_weight_pole";
        E c=a+(b-a)*t;
        ops={};
        auto v=stream(weights(point),a,b,c);
        Count direct=ops;
        int invalid=0;
        for(auto h:v)invalid+=h.q==F(0);
        assert(invalid==int(pole));
        for(int cut:{1,4,8,16}){
            cutoff=cut;
            ops={};Tree tree(g);
            Count setup=ops;
            ops={};
            VE lower(point.begin(),point.begin()+11),upper(point.begin()+11,point.end());
            auto f=tree.numerator(lower,g.b);
            auto hi=weights(upper);
            Returns out{};
            bool hit=false;
            try {
                auto p=evaluate(tree,f,hi,a);
                auto r=evaluate(tree,f,hi,b);
                for(int i=0;i<17;++i)out[i]=r[i]+t*(p[i]-r[i]);
            } catch (int e) { assert(e==0);hit=true; }
            Count online=ops;
            assert(pole==hit);
            if(!hit)for(int i=0;i<17;++i)assert(out[i]*v[i].q==v[i].v);
            cout<<label<<','<<cut<<','<<tree.stored()<<','<<direct<<','<<setup<<','<<online
                <<','<<(hit?0:17)<<','<<invalid<<','<<out[0].a.x<<','<<out[0].b.x<<endl;
        }
    }
    return 0;
}
