#include <metal_stdlib>
using namespace metal;

// A workgroup owns an entire response row. A subring shift is a
// multiple of 16 words, hence it preserves each short4 and its sign.
// Read four column buffers per dispatch and keep the running sum
// across dispatches in one 8 MiB buffer.
template <uint Mode, typename Acc>
inline void fold_rows(device const short4 *w0, device const short4 *w1,
                      device const short4 *w2, device const short4 *w3,
                      constant ushort *offsets, device int4 *dst, uint first,
                      uint r, uint lane, threadgroup short4 *row) {
    device const short4 *w[4] = {w0, w1, w2, w3};
    int4 z[2];
    for (uint j = 0; j < 2; ++j)
        z[j] = first ? dst[r*512+lane+256*j] : int4(0);
    for (uint p=0; p<4; ++p) {
        Acc sum[2] = { Acc(0), Acc(0) };
        for (uint b=0; b<8; ++b) {
            uint block = 8*(first+p)+b;
            // 568 complete tiles and 384 rows from the final tile.
            if (block>284 || (block==284 && r>=384)) break;
            for (uint j=0; j<2; ++j) {
                uint x = lane+256*j;
                short4 v = w[p][(1024*b+r)*512+x];
                if (Mode == 0) {
                    row[x] = v;
                } else {
                    row[x] = -v;
                    row[512+x] = v;
                    row[1024+x] = -v;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            // The host has already checked the 31 distinct, aligned terms.
            for (uint t=0; t<31; ++t) {
                uint start = offsets[31*block+t];
                for (uint j=0; j<2; ++j) {
                    uint x = lane + 256*j;
                    if (Mode == 0) {
                        uint d = (start>512 ? 1024u : 512u) - start;
                        int sign = ((x<d) != (start>512)) ? -1 : 1;
                        sum[j] += Acc(row[(x-d)&511]) * Acc(sign);
                    } else {
                        sum[j] += Acc(row[x + start]);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        for (uint j=0; j<2; ++j) z[j] += int4(sum[j]);
    }
    for (uint j=0; j<2; ++j) dst[r*512+lane+256*j] = z[j];
}

#define FOLD(Name, M, T, Words) \
kernel void Name(device const short4 *a [[buffer(0)]], device const short4 *b [[buffer(1)]], \
                 device const short4 *c [[buffer(2)]], device const short4 *d [[buffer(3)]], \
                 constant ushort *off [[buffer(4)]], device int4 *dst [[buffer(5)]], \
                 constant uint &first [[buffer(6)]], uint r [[threadgroup_position_in_grid]], \
                 uint lane [[thread_index_in_threadgroup]]) { \
    threadgroup short4 row[Words]; \
    fold_rows<M,T>(a,b,c,d,off,dst,first,r,lane,row); \
}
FOLD(direct_fold,0,int4,512)
FOLD(window_fold,1,int4,1536)
FOLD(short_fold,2,short4,1536)

// Natural source order (block, shift lane, position, residue). A tile
// owns W consecutive values of x=position*H+residue. U=X^H moves whole
// slices at fixed x. Only the final store uses Akita's physical order.
inline char2 encode_digit(char2 v, char2) { return v; }
inline int encode_digit(char2 v, int) { return int(v.x)+65536*int(v.y); }
inline int2 unpack_digit(short2 v) { return int2(v); }
inline int2 unpack_digit(int v) {
    int y=(v+32768)>>16;
    return int2(v-65536*y,y);
}
template <uint S, uint H, uint W, uint Threads, typename Word, typename Sum, uint Blocks>
inline void digit_rows(device const uchar *s0, device const uchar *s1, device const uchar *s2,
                       device const uchar *s3, device const uchar *s4, device const uchar *s5,
                       device const uchar *s6, constant uchar *off, device int2 *dst,
                       uint terms, uint width, uint start, uint tile, uint tid, threadgroup Word *plane) {
    device const uchar *src[7] = {s0,s1,s2,s3,s4,s5,s6};
    constexpr uint pitch = W/2, height = Threads/pitch, count = S/height;
    constexpr uint span = (1u<<24)/(S*Blocks);
    uint pair = tid % pitch, line = tid / pitch;
    uint x = tile*W+2*pair;
    Sum total[count];
    for (uint j=0; j<count; ++j) total[j]=Sum(0);
    for (uint c=0; c<width; ++c) {
        for (uint b=0; b<Blocks; ++b) {
            for (uint j=0; j<count; ++j) {
                uint i = line+j*height;
                uint cell = (b*S+i)*span+x;
                device const uchar *p = src[c]+3*(cell>>3);
                uint word = (uint(p[0]) | (uint(p[1])<<8) | (uint(p[2])<<16)) >> (3*(cell&7));
                Word v = encode_digit(char2(word&7, (word>>3)&7) - char2(4),Word(0));
                plane[i*pitch+pair] = v;
                plane[(S+i)*pitch+pair] = -v;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint t=0; t<terms; ++t) {
                uint base = line+off[(c*Blocks+b)*terms+t];
                for (uint j=0; j<count; ++j) {
                    uint k = (base+j*height)&(2*S-1);
                    Sum v=Sum(plane[k*pitch+pair]);
                    total[j] += t<31 ? v : v+v;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    for (uint j=0; j<count; ++j) {
        uint i = line+j*height;
        uint outIndex=(((x/H)*S+i)*H+x%H)/2;
        int2 part=unpack_digit(total[j]);
        if (Blocks<16 && start!=0) part+=dst[outIndex];
        dst[outIndex]=part;
    }
}
#define DIGIT(Name, S, H, W, T, Store, Acc, Blocks) \
kernel void Name(device const uchar *a [[buffer(0)]], device const uchar *b [[buffer(1)]], \
                 device const uchar *c [[buffer(2)]], device const uchar *d [[buffer(3)]], \
                 device const uchar *e [[buffer(4)]], device const uchar *f [[buffer(5)]], \
                 device const uchar *g [[buffer(6)]], constant uchar *off [[buffer(7)]], \
                 device int2 *dst [[buffer(8)]], constant uint &terms [[buffer(9)]], constant uint &width [[buffer(10)]], constant uint &start [[buffer(11)]], \
                 uint tile [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) { \
    threadgroup Store plane[S*W]; \
    digit_rows<S,H,W,T,Store,Acc,Blocks>(a,b,c,d,e,f,g,off,dst,terms,width,start,tile,tid,plane); \
}
DIGIT(single_one,64,16,16,256,char2,short2,16)
DIGIT(single_tile,64,16,64,256,char2,short2,16)
DIGIT(left_one,128,8,8,256,char2,short2,16)
DIGIT(left_tile,128,8,64,256,char2,short2,16)
DIGIT(right_one,128,2,2,128,char2,short2,16)
DIGIT(right_tile,128,2,64,256,char2,short2,16)
DIGIT(single_pair,64,16,64,256,int,int,16)
DIGIT(left_pair,128,8,64,256,int,int,16)
DIGIT(right_pair,128,2,64,256,int,int,16)
DIGIT(duo_one,128,4,4,256,char2,short2,16)
DIGIT(duo_tile,128,4,64,256,char2,short2,16)
DIGIT(duo_pair,128,4,64,256,int,int,16)
DIGIT(narrow_one,128,2,2,128,char2,short2,32)
DIGIT(narrow_tile,128,2,64,256,char2,short2,32)
DIGIT(narrow_pair,128,2,64,256,int,int,32)
DIGIT(wide_one,128,8,8,256,char2,short2,32)
DIGIT(wide_tile,128,8,64,256,char2,short2,32)
DIGIT(wide_pair,128,8,64,256,int,int,32)
DIGIT(panel_one,64,16,16,256,char2,short2,8)
DIGIT(panel_tile,64,16,64,256,char2,short2,8)
DIGIT(panel_pair,64,16,64,256,int,int,8)
DIGIT(long_one,64,16,16,256,char2,short2,4)
DIGIT(long_tile,64,16,64,256,char2,short2,4)
DIGIT(long_pair,64,16,64,256,int,int,4)
