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
