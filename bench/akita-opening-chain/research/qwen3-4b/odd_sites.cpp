// Exercise the same grouped row allocator as the device on archived inputs.
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <fstream>
#include <iostream>
using std::min;
using std::max;
using W=uint16_t;
using U32=uint32_t;
constexpr int CLASSES=4695;
#define D inline
#define __popc __builtin_popcount
#include "odd_sites.cuh"

int main(int argc,char** argv){
    assert(argc==2);
    W lut[17231],code[CLASSES],cls[17231];
    std::ifstream file(argv[1],std::ios::binary);
    file.seekg(287472);
    assert(file.read((char*)lut,sizeof lut));
    int last=-1;
    for(int i=0;i<=17230;i++){
        int e=lut[i],d=(i?lut[i-1]:4097)-e,c=4*e+d;
        assert(0<=d&&d<=3);
        if(last<0||code[last]!=c){
            assert(last+1<CLASSES);
            code[++last]=c;
        }
        cls[i]=last;
    }
    assert(last+1==CLASSES);
    int n;
    while(std::cin.read((char*)&n,4)){
        int mass=0,delta=0,active=0,g;
        U32 cnt[CLASSES]{};
        for(int i=0;i<n;i++){
            assert(std::cin.read((char*)&g,4)&&g>=0&&g<131072);
            if(g<=17230){
                cnt[cls[g]]++;
                active++;
                mass+=lut[g];
                delta+=(g?lut[g-1]:4097)-lut[g];
            }
        }
        OddCounts z{};
        int fill=4096-mass,border=cnt[CLASSES-1],prefix=0;
        for(int j=0;j<256;j++){
            int left=2*(fill-prefix)+1;
            for(int i=j*WALK;i<min(CLASSES,(j+1)*WALK);i++){
                z.visit(code,cnt,i,left);
                prefix+=(code[i]%4)*cnt[i];
            }
        }
        int kept=active-border+z.extra;
        assert(prefix==delta&&z.weighted==8193&&z.partial==1&&kept<=4097&&z.runs<=128&&z.chunks<=174);
        for(int v:{active-border,border,z.extra,int(z.extra!=0),fill,delta-fill-1,z.selected,
                     kept,z.runs,z.chunks,z.plain,z.plain_bits,kept,z.runs,z.chunks,fill})
            std::cout<<v<<' ';
        std::cout<<'\n';
    }
}
