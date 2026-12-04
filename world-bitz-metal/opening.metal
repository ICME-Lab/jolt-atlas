#include <metal_stdlib>
using namespace metal;

using F = ulong2;
constant F zero(0, 0), one(1, 0);
constant uint rate = 168, block = 128;
struct Pair { F a, b; };
struct Args { uint n, a, b, c; };
struct State {
    ulong absorbed[25], reader[25];
    uint position, reading, cursor, error;
    F point[36], next[36], rho[36], batch[7], powers[128];
    F bound, target, check, ood;
};

inline uint bit(F value, uint i) {
    return uint((value[i >> 6] >> (i & 63)) & 1);
}

inline F shift4(F value) {
    ulong carry = value.y >> 60;
    return F((value.x << 4) ^ carry ^ (carry << 1) ^ (carry << 2) ^ (carry << 7),
             (value.y << 4) | (value.x >> 60));
}

inline F shift1(F value) {
    return F((value.x << 1) ^ ((value.y >> 63) * 0x87ul), (value.y << 1) | (value.x >> 63));
}

// Four-bit Horner multiplication in the World polynomial basis.
inline F mul(F a, F b) {
    F x1 = shift1(a), x2 = shift1(x1), x3 = shift1(x2);
    F out = zero;
    for (int limb = 1; limb >= 0; --limb) {
        ulong part = b[limb];
        for (int offset = 60; offset >= 0; offset -= 4) {
            ulong nibble = part >> offset;
            out = shift4(out) ^ (a & F(0ul - (nibble & 1)))
                ^ (x1 & F(0ul - ((nibble >> 1) & 1)))
                ^ (x2 & F(0ul - ((nibble >> 2) & 1)))
                ^ (x3 & F(0ul - ((nibble >> 3) & 1)));
        }
    }
    return out;
}

inline F fold(F a, F b, F r) { return a ^ mul(a ^ b, r); }
inline F eq(device const F* point, uint length, uint index) {
    F out = one;
    for (uint j = 0; j < length; ++j)
        out = mul(out, point[j] ^ F(1 ^ ((index >> j) & 1), 0));
    return out;
}
inline F add_integer(F a, F b) {
    ulong lo = a.x + b.x;
    return F(lo, a.y + b.y + (lo < a.x));
}

constant ulong keccak_rc[24] = {
    0x0000000000000001ul,0x0000000000008082ul,0x800000000000808aul,0x8000000080008000ul,
    0x000000000000808bul,0x0000000080000001ul,0x8000000080008081ul,0x8000000000008009ul,
    0x000000000000008aul,0x0000000000000088ul,0x0000000080008009ul,0x000000008000000aul,
    0x000000008000808bul,0x800000000000008bul,0x8000000000008089ul,0x8000000000008003ul,
    0x8000000000008002ul,0x8000000000000080ul,0x000000000000800aul,0x800000008000000aul,
    0x8000000080008081ul,0x8000000000008080ul,0x0000000080000001ul,0x8000000080008008ul
};
constant uint keccak_rot[25] = {0,1,62,28,27,36,44,6,55,20,3,10,43,25,39,41,45,15,21,8,18,2,61,56,14};
inline ulong rol(ulong a, uint n) { return n ? (a << n) | (a >> (64 - n)) : a; }
inline void permute(device ulong* state) {
    ulong a[25], b[25], c[5], d[5];
    for (uint j = 0; j < 25; ++j) a[j] = state[j];
    for (uint round = 0; round < 24; ++round) {
        for (uint x = 0; x < 5; ++x) c[x] = a[x]^a[x+5]^a[x+10]^a[x+15]^a[x+20];
        for (uint x = 0; x < 5; ++x) d[x] = c[(x+4)%5] ^ rol(c[(x+1)%5], 1);
        for (uint y = 0; y < 5; ++y)
            for (uint x = 0; x < 5; ++x)
                b[y+5*((2*x+3*y)%5)] = rol(a[x+5*y]^d[x], keccak_rot[x+5*y]);
        for (uint y = 0; y < 5; ++y)
            for (uint x = 0; x < 5; ++x)
                a[x+5*y] = b[x+5*y] ^ (~b[(x+1)%5+5*y] & b[(x+2)%5+5*y]);
        a[0] ^= keccak_rc[round];
    }
    for (uint j = 0; j < 25; ++j) state[j] = a[j];
}

inline void absorb_byte(device State& s, uchar value) {
    s.absorbed[s.position >> 3] ^= ulong(value) << ((s.position & 7) * 8);
    if (++s.position == rate) {
        permute(s.absorbed);
        s.position = 0;
    }
}
inline uchar challenge_byte(device State& s) {
    if (s.reading == 0) {
        for (uint i = 0; i < 25; ++i) s.reader[i] = s.absorbed[i];
        s.reader[s.position >> 3] ^= 0x1ful << ((s.position & 7) * 8);
        s.reader[20] ^= 0x8000000000000000ul;
        permute(s.reader);
    } else if ((s.reading) % rate == 0) {
        permute(s.reader);
    }
    uint i = s.reading++ % rate;
    return uchar(s.reader[i >> 3] >> (8 * (i & 7)));
}

// The event stream is an internal handoff to the native Flock prover. Only
// kind 1 is written into the World proof. Kinds 0 and 2 replay public data
// and challenge draws into the already-open native transcript.
inline void header(device State& s, device uchar* log, uint kind, uint n) {
    log[s.cursor++] = uchar(kind);
    for (uint j = 0; j < 4; ++j) log[s.cursor++] = uchar(n >> (8*j));
}
inline void payload(device State& s, device uchar* log, uchar value) {
    log[s.cursor++] = value;
    absorb_byte(s, value);
}
inline void message(device State& s, device uchar* log, F v) {
    header(s, log, 1, 16);
    s.reading = 0;
    for (uint b = 0; b < 16; ++b) payload(s, log, uchar(v[b>>3] >> (8*(b&7))));
}
inline void public_bytes(device State& s, device uchar* log, device const uchar* v, uint n) {
    header(s, log, 0, n);
    s.reading = 0;
    for (uint i = 0; i < n; ++i) payload(s, log, v[i]);
}
inline void public_tag(device State& s, device uchar* log, constant const char* tag, uint n) {
    header(s, log, 0, n);
    s.reading = 0;
    for (uint i = 0; i < n; ++i) payload(s, log, uchar(tag[i]));
}
inline void public_u64(device State& s, device uchar* log, ulong v) {
    header(s, log, 0, 8);
    s.reading = 0;
    for (uint j = 0; j < 8; ++j) payload(s, log, uchar(v >> (8*j)));
}
inline void public_field(device State& s, device uchar* log, F v) {
    header(s, log, 0, 16);
    s.reading = 0;
    for (uint j = 0; j < 16; ++j) payload(s, log, uchar(v[j>>3] >> (8*(j&7))));
}
inline F draw(device State& s, device uchar* log) {
    header(s, log, 2, 16);
    F result = zero;
    for (uint b = 0; b < 16; ++b) {
        uchar v = challenge_byte(s);
        log[s.cursor++] = v;
        result[b>>3] |= ulong(v) << (8*(b&7));
    }
    return result;
}

kernel void initialize(constant Args& u [[buffer(0)]], device State& s [[buffer(1)]],
                       device const ulong* initial [[buffer(2)]]) {
    s.position = s.cursor = s.reading = s.error = 0;
    s.bound = one;
    for (uint i = 0; i < 25; ++i) s.absorbed[i] = 0;
    const uint blocks = u.n / rate;
    for (uint j = 0; j < blocks; ++j) {
        for (uint lane = 0; lane < rate / 8; ++lane)
            s.absorbed[lane] ^= initial[j * (rate / 8) + lane];
        permute(s.absorbed);
    }
    device const uchar* tail = reinterpret_cast<device const uchar*>(initial);
    for (uint i = blocks*rate; i < u.n; ++i) absorb_byte(s, tail[i]);
}
kernel void generator_powers(device State& s [[buffer(1)]],
                             device const F* generator [[buffer(2)]]) {
    s.powers[0] = *generator;
    for (uint i = 1; i < 128; ++i) s.powers[i] = mul(s.powers[i-1], s.powers[i-1]);
}

kernel void integer_columns(constant Args& u [[buffer(0)]], device const F* packed [[buffer(1)]],
                            device const F* rows [[buffer(2)]], device F* columns [[buffer(3)]],
                            uint i [[thread_position_in_grid]]) {
    if (i >= u.n) return;
    F sum = zero;
    for (uint word = 0; word < u.a/128; ++word) {
        F w = packed[i*(u.a/128)+word];
        for (uint limb = 0; limb < 2; ++limb) {
            ulong bits = w[limb];
            while (bits) {
                uint at = ctz(bits);
                sum = add_integer(sum, rows[word*128 + limb*64 + at]);
                bits &= bits - 1;
            }
        }
    }
    columns[i] = sum;
}

kernel void column_challenge(constant Args& u [[buffer(0)]], device State& s [[buffer(1)]],
                             device uchar* log [[buffer(2)]], device const uchar* columns [[buffer(3)]]) {
    header(s, log, 1, 16*u.n);
    s.reading = 0;
    for (uint i = 0; i < 16*u.n; ++i) payload(s, log, columns[i]);
    for (uint j = 0; j < u.a; ++j) s.point[j] = draw(s, log);
}

kernel void row_images(constant Args& u [[buffer(0)]], device const State& s [[buffer(1)]],
                       device const F* rows [[buffer(2)]], device F* images [[buffer(3)]],
                       uint i [[thread_position_in_grid]]) {
    if (i >= u.n) return;
    F value = one, exponent = rows[i];
    for (uint limb = 0; limb < 2; ++limb) {
        ulong bits = exponent[limb];
        while (bits) {
            value = mul(value, s.powers[limb*64+ctz(bits)]);
            bits &= bits - 1;
        }
    }
    images[i] = value;
}

inline uint packed_bit(device const F* packed, uint i) { return bit(packed[i >> 7], i & 127); }

// Dense layers are the Metal diagnostic layout, with columns in the low
// bits of node indices. The proof format does not encode this layout.
kernel void leaves(constant Args& u [[buffer(0)]], device const F* packed [[buffer(1)]],
                   device const F* images [[buffer(2)]], device F* out [[buffer(3)]],
                   uint i [[thread_position_in_grid]]) {
    if (i >= u.n) return;
    uint row = i >> u.a, column = i & ((1u << u.a)-1);
    out[i] = packed_bit(packed, (column << u.b) | row) ? images[row] : one;
}
kernel void products(constant Args& u [[buffer(0)]], device const F* in [[buffer(1)]],
                     device F* out [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i < u.n) out[i] = mul(in[i], in[i + u.n]);
}
kernel void equality_prefixes(constant Args& u [[buffer(0)]], device const State& s [[buffer(1)]],
                              device F* lo [[buffer(2)]], device F* hi [[buffer(3)]],
                              uint i [[thread_position_in_grid]]) {
    if (i >= u.n) return;
    uint bits = 31 - clz(i + 1);
    uint index = i - ((1u << bits) - 1);
    if (i < u.a) lo[i] = eq(s.point, bits, index);
    if (i < u.b) hi[i] = eq(s.point + u.c, bits, index);
}

inline void sums(device Pair* out, Pair value, threadgroup Pair* scratch, uint lane, uint group) {
    scratch[lane] = value;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint step = block/2; step; step >>= 1) {
        if (lane < step) {
            scratch[lane].a ^= scratch[lane+step].a;
            scratch[lane].b ^= scratch[lane+step].b;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lane == 0) out[group] = scratch[0];
}
inline Pair finish_sums(device const Pair* partial, uint n) {
    Pair result{zero, zero};
    for (uint i = 0; i < n; ++i) {
        result.a ^= partial[i].a;
        result.b ^= partial[i].b;
    }
    return result;
}
kernel void cubic_partials(constant Args& u [[buffer(0)]], device const State& s [[buffer(1)]],
                            device const F* nodes [[buffer(2)]], device const F* lo [[buffer(3)]],
                            device const F* hi [[buffer(4)]], device Pair* partial [[buffer(5)]],
                            uint i [[thread_position_in_grid]], uint lane [[thread_index_in_threadgroup]],
                            uint group [[threadgroup_position_in_grid]]) {
    threadgroup Pair scratch[block];
    Pair pair{zero, zero};
    if (i < u.n) {
        F l0 = nodes[i], l1 = nodes[i+u.n], r0 = nodes[i+u.a], r1 = nodes[i+u.a+u.n];
        uint low_bits = min(u.b, u.c);
        uint span = 1u << low_bits;
        F w = lo[span-1+(i & (span-1))];
        if (u.b > u.c) w = mul(w, hi[(1u << (u.b-u.c))-1+(i >> u.c)]);
        bool at_one = all(s.point[u.b] == zero);
        pair = {mul(w, mul(at_one ? l1 : l0, at_one ? r1 : r0)),
                mul(w, mul(l0^l1, r0^r1))};
    }
    sums(partial, pair, scratch, lane, group);
}
kernel void cubic_challenge(constant Args& u [[buffer(0)]], device State& s [[buffer(1)]],
                             device uchar* log [[buffer(2)]], device const Pair* partial [[buffer(3)]]) {
    Pair sum = finish_sums(partial, u.n);
    message(s, log, mul(s.bound, sum.a));
    message(s, log, mul(s.bound, sum.b));
    F r = draw(s, log);
    s.next[u.a] = r;
    s.bound = mul(s.bound, one ^ r ^ s.point[u.a]);
}
kernel void cubic_fold(constant Args& u [[buffer(0)]], device const State& s [[buffer(1)]],
                       device F* nodes [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i >= u.n) return;
    F r = s.next[u.b];
    nodes[i] = fold(nodes[i], nodes[i+u.n], r);
    nodes[i+u.a] = fold(nodes[i+u.a], nodes[i+u.a+u.n], r);
}
kernel void cubic_finish(constant Args& u [[buffer(0)]], device State& s [[buffer(1)]],
                         device uchar* log [[buffer(2)]], device const F* nodes [[buffer(3)]]) {
    F l = nodes[0], r = nodes[u.a];
    message(s, log, l);
    message(s, log, r);
    F t = draw(s, log);
    for (uint i = 0; i < u.n; ++i) s.point[i] = s.next[i];
    s.point[u.n] = t;
    s.target = fold(l, r, t) ^ one;
    s.bound = one;
}
kernel void factors(constant Args& u [[buffer(0)]], device const State& s [[buffer(1)]],
                    device const F* images [[buffer(2)]], device F* out [[buffer(3)]],
                    uint i [[thread_position_in_grid]]) {
    if (i < u.a) out[i] = mul(images[i]^one, eq(s.point+u.c, u.b, i));
    else if (i < u.n) out[i] = eq(s.point, u.c, i-u.a);
}

struct Digest { uint w[8]; };
constant uint blake_iv[8] = {0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a,
                            0x510e527f,0x9b05688c,0x1f83d9ab,0x5be0cd19};
constant uint blake_perm[16] = {2,6,3,10,7,0,4,13,1,11,12,5,9,14,15,8};
inline uint ror(uint x,uint n) { return (x>>n)|(x<<(32-n)); }
inline void mix(thread uint* v,uint a,uint b,uint c,uint d,uint x,uint y) {
    v[a]+=v[b]+x; v[d]=ror(v[d]^v[a],16); v[c]+=v[d]; v[b]=ror(v[b]^v[c],12);
    v[a]+=v[b]+y; v[d]=ror(v[d]^v[a],8); v[c]+=v[d]; v[b]=ror(v[b]^v[c],7);
}
inline Digest compress(Digest cv, thread uint* m, ulong index, uint size, uint flags) {
    uint v[16], reordered[16];
    for (uint j=0;j<8;++j) v[j]=cv.w[j];
    for (uint j=0;j<4;++j) v[j+8]=blake_iv[j];
    v[12]=uint(index); v[13]=uint(index>>32); v[14]=size; v[15]=flags;
    for (uint r=0;r<7;++r) {
        mix(v,0,4,8,12,m[0],m[1]); mix(v,1,5,9,13,m[2],m[3]);
        mix(v,2,6,10,14,m[4],m[5]); mix(v,3,7,11,15,m[6],m[7]);
        mix(v,0,5,10,15,m[8],m[9]); mix(v,1,6,11,12,m[10],m[11]);
        mix(v,2,7,8,13,m[12],m[13]); mix(v,3,4,9,14,m[14],m[15]);
        for (uint j=0;j<16;++j) reordered[j]=m[blake_perm[j]];
        for (uint j=0;j<16;++j) m[j]=reordered[j];
    }
    for (uint j=0;j<8;++j) cv.w[j]=v[j]^v[j+8];
    return cv;
}
constant char digest_context[] = "bitz/pcs/bit-inner-product-weights/v1";
kernel void digest_key(device Digest* key [[buffer(1)]]) {
    Digest iv;
    uint words[16]={};
    for (uint j=0;j<8;++j) iv.w[j]=blake_iv[j];
    for (uint j=0;j<sizeof(digest_context)-1;++j)
        words[j/4] |= uint(digest_context[j]) << (8*(j&3));
    *key = compress(iv, words, 0, sizeof(digest_context)-1, 32|1|2|8);
}
kernel void digest_chunks(constant Args& u [[buffer(0)]], device const Digest* key [[buffer(1)]],
                          device const uint* input [[buffer(2)]], device Digest* out [[buffer(3)]],
                          uint i [[thread_position_in_grid]]) {
    if (i >= u.n) return;
    Digest chain = *key;
    for (uint part=0;part<16;++part) {
        uint words[16];
        for (uint j=0;j<16;++j) words[j]=input[i*256+part*16+j];
        chain=compress(chain,words,i,64,64|(part==0?1:0)|(part==15?2:0));
    }
    out[i]=chain;
}
kernel void digest_parents(constant Args& u [[buffer(0)]], device const Digest* key [[buffer(1)]],
                           device const Digest* in [[buffer(2)]], device Digest* out [[buffer(3)]],
                           uint i [[thread_position_in_grid]]) {
    uint left = 2*i;
    if (left >= u.n) return;
    if (left+1 == u.n) { out[i]=in[left]; return; }
    uint words[16];
    for (uint j=0;j<8;++j) { words[j]=in[left].w[j]; words[j+8]=in[left+1].w[j]; }
    out[i]=compress(*key,words,0,64,64|4|(u.n==2?8:0));
}

constant char ip_label[] = "bitz/pcs/bit-inner-product/v3";
constant char sum_label[] = "bitz/pcs/inner-product-sumcheck/v2";
constant char mle_label[] = "bitz/pcs/mle-opening/v1";
constant char claims_label[] = "bitz/pcs/mle-claims/v1";
constant char batch_label[] = "bitz/pcs/ring-switch-challenges/v1";
constant char ood_label[] = "bitz/pcs/ood-batching/v1";
kernel void quadratic_begin(constant Args& u [[buffer(0)]], device State& s [[buffer(1)]],
                            device uchar* log [[buffer(2)]], device const uchar* binding [[buffer(3)]],
                            device const uchar* digest [[buffer(4)]]) {
    public_tag(s,log,ip_label,sizeof(ip_label)-1);
    public_bytes(s,log,binding,u.n);
    public_u64(s,log,u.a);
    public_u64(s,log,u.b);
    public_bytes(s,log,digest,32);
    public_field(s,log,s.target);
    public_tag(s,log,sum_label,sizeof(sum_label)-1);
    s.check = s.target;
}
kernel void quadratic_expand(constant Args& u [[buffer(0)]], device const F* packed [[buffer(1)]],
                             device const F* factor [[buffer(2)]], device F* values [[buffer(3)]],
                             device F* weights [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    if (i >= u.n) return;
    values[i] = F(packed_bit(packed,i),0);
    uint mask = (1u<<u.a)-1;
    weights[i] = mul(factor[i&mask],factor[mask+1+(i>>u.a)]);
}
kernel void quadratic_partials(constant Args& u [[buffer(0)]], device const F* values [[buffer(1)]],
                                device const F* weights [[buffer(2)]], device Pair* partial [[buffer(3)]],
                                uint i [[thread_position_in_grid]], uint lane [[thread_index_in_threadgroup]],
                                uint group [[threadgroup_position_in_grid]]) {
    threadgroup Pair scratch[block];
    Pair p{zero,zero};
    if (i < u.n) {
        F v = values[2*i], w = weights[2*i];
        p = {mul(v,w),mul(v^values[2*i+1],w^weights[2*i+1])};
    }
    sums(partial,p,scratch,lane,group);
}
kernel void quadratic_challenge(constant Args& u [[buffer(0)]], device State& s [[buffer(1)]],
                                 device uchar* log [[buffer(2)]], device const Pair* partial [[buffer(3)]]) {
    Pair sum = finish_sums(partial,u.n);
    message(s,log,sum.a);
    message(s,log,sum.b);
    F r = draw(s,log);
    s.rho[u.a]=r;
    s.check=sum.a ^ mul(r,s.check ^ sum.b ^ mul(r,sum.b));
}
kernel void quadratic_fold(constant Args& u [[buffer(0)]], device const State& s [[buffer(1)]],
                           device const F* values [[buffer(2)]], device const F* weights [[buffer(3)]],
                           device F* next_values [[buffer(4)]], device F* next_weights [[buffer(5)]],
                           uint i [[thread_position_in_grid]]) {
    if (i >= u.n) return;
    F r=s.rho[u.a];
    next_values[i]=fold(values[2*i],values[2*i+1],r);
    next_weights[i]=fold(weights[2*i],weights[2*i+1],r);
}
kernel void quadratic_finish(constant Args& u [[buffer(0)]], device State& s [[buffer(1)]],
                              device uchar* log [[buffer(2)]], device const F* values [[buffer(3)]],
                              device const F* weights [[buffer(4)]], device const uchar* binding [[buffer(5)]]) {
    s.target=values[0];
    if (any(mul(weights[0],s.target)!=s.check)) s.error=1;
    message(s,log,s.target);
    public_tag(s,log,mle_label,sizeof(mle_label)-1);
    public_bytes(s,log,binding,u.n);
    public_u64(s,log,u.a);
    for (uint j=0;j<u.a;++j) public_field(s,log,s.rho[j]);
    public_field(s,log,s.target);
}
kernel void suffix_weights(constant Args& u [[buffer(0)]], device const State& s [[buffer(1)]],
                            device F* out [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i<u.n) out[i]=eq(s.rho+7,u.a,i);
}
kernel void ring_claims(constant Args& u [[buffer(0)]], device const F* witness [[buffer(1)]],
                       device const F* suffix [[buffer(2)]], device F* claims [[buffer(3)]],
                       uint bit_index [[thread_position_in_grid]]) {
    F acc=zero;
    for (uint j=0;j<u.n;++j) acc ^= suffix[j] & F(0ul-ulong(bit(witness[j],bit_index)));
    claims[bit_index]=acc;
}
kernel void ring_challenge(constant Args& u [[buffer(0)]], device State& s [[buffer(1)]],
                           device uchar* log [[buffer(2)]], device const F* claims [[buffer(3)]]) {
    F check=zero;
    for (uint i=0;i<128;++i) check ^= mul(claims[i],eq(s.rho,7,i));
    if (any(check!=s.target)) s.error=2;
    public_tag(s,log,claims_label,sizeof(claims_label)-1);
    header(s,log,1,128*16);
    s.reading=0;
    for (uint i=0;i<128;++i) {
        F v=claims[i];
        for(uint b=0;b<16;++b) payload(s,log,uchar(v[b>>3]>>(8*(b&7))));
    }
    public_tag(s,log,batch_label,sizeof(batch_label)-1);
    for (uint i=0;i<7;++i) s.batch[i]=draw(s,log);
    if (u.a) {
        public_tag(s,log,ood_label,sizeof(ood_label)-1);
        s.ood=draw(s,log);
    }
}
kernel void ring_batch(device const State& s [[buffer(1)]], device const F* claims [[buffer(2)]],
                       device F* weights [[buffer(3)]], device F* terms [[buffer(4)]],
                       uint i [[thread_position_in_grid]]) {
    F row=zero;
    for (uint j=0;j<128;++j) row[j>>6] |= ulong(bit(claims[j],i)) << (j&63);
    weights[i]=eq(s.batch,7,i);
    terms[i]=mul(row,weights[i]);
}
kernel void ring_basis(constant Args& u [[buffer(0)]], device const State& s [[buffer(1)]],
                       device const F* suffix [[buffer(2)]], device const F* weights [[buffer(3)]],
                       device const F* ood [[buffer(4)]], device F* basis [[buffer(5)]],
                       uint i [[thread_position_in_grid]]) {
    if (i>=u.n) return;
    F x=suffix[i], value=zero;
    for (uint j=0;j<128;++j) value ^= weights[j] & F(0ul-ulong(bit(x,j)));
    if(u.a) value ^= mul(s.ood,eq(ood,u.b,i));
    basis[i]=value;
}
kernel void ring_finish(constant Args& u [[buffer(0)]], device const State& s [[buffer(1)]],
                        device const F* terms [[buffer(2)]], device const F* ood [[buffer(3)]],
                        device F* target [[buffer(4)]], device uint* status [[buffer(5)]]) {
    F sum=zero;
    for (uint j=0;j<128;++j) sum ^= terms[j];
    if(u.a) sum ^= mul(s.ood,ood[u.b]);
    *target=sum;
    status[0]=s.cursor;
    status[1]=s.error;
}
