// Public-input bridge between FlashProve LIN and Akita's fp64 dense PCS.
// All wire integers use little endian. The service runs on x86-64.
#include "iop/lin.h"
#include "device.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstring>
#ifdef OMEGA_PROVER
#include <future>
#endif
#include <type_traits>

extern "C" unsigned char *SHA256(const unsigned char *, size_t, unsigned char *);
extern "C" bool omega_pcs_verify(size_t, const uint64_t *, const uint8_t *,
                                 const uint64_t *, const uint8_t *, size_t);
namespace omega {
using blk::E;
using blk::F;
using blk::LinFirst;
using blk::LinShape;
using blk::LinShared;
using Bytes = std::vector<uint8_t>;
using Words = std::vector<E>;
using Path = std::array<H, 6>;
constexpr unsigned slots = 1 << std::tuple_size<Path>::value;
static_assert(__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__ && sizeof(blk::Digest) == sizeof(H));

inline unsigned bits(const LinShape &s) {
    return s.k_row() <= 19 ? 19 : s.k_row() <= 21 ? 21 : 22;
}
void append(Bytes &dst, const void *data, size_t len) {
    auto b = static_cast<const uint8_t *>(data);
    if (len) dst.insert(dst.end(), b, b + len);
}
template<class V> void put(Bytes &dst, const V &v) {
    static_assert(std::is_trivially_copyable_v<V>);
    append(dst, &v, sizeof(v));
}
void put(Bytes &dst, const Words &v) {
    put(dst, uint64_t(v.size()));
    append(dst, v.data(), v.size()*sizeof(E));
}
template<class... Args> H hash(uint8_t domain, const Args &...args) {
    H out{};
    Bytes data;
    data.reserve(16 + (sizeof(args) + ...));
    put(data, uint64_t(0x314147454d4f4b41)); // AKOMEGA1
    put(data, domain);
    (put(data, args), ...);
    if (!SHA256(data.data(), data.size(), out.data())) std::abort();
    return out;
}
H commitment(const LinShape &s, const Payload &pub) {
    return hash(1, uint64_t(bits(s)+7), s.matrix_rows, pub);
}
H initial(const LinShared &x) { return hash(2, x.akita_root, x.psi, x.zeta); }
template<class V> H leaf(const LinFirst &f, const V &v) {
    return hash(3, f.akita_place, f.akita_seal, v);
}
H parent(const H &a, const H &b) { return hash(4, a, b); }
X draw(const H &state, unsigned i) {
    for (uint64_t j=0;; ++j) {
        H bytes = hash(5, state, uint64_t(i), j);
        X x;
        std::memcpy(&x, bytes.data(), sizeof(x));
        if (x.c0 < akita_cuda::modulus && x.c1 < akita_cuda::modulus) return x;
    }
}
void derive(const H &state, Alpha &a, std::vector<X> &s) {
    for (unsigned j=0; j<a.size(); ++j) a[j]=draw(state, j);
    for (unsigned j=0; j<s.size(); ++j) s[j]=draw(state, j+a.size());
}
// FlashProve has already derived the tensors, including the native mask relations.
Words left(const LinShape &s, const LinShared &x, const LinFirst *f) {
    Words g(size_t(1) << s.k_row(), E::zero());
    if (f) {
        Words room;
        for (const auto &t : f->claim.g) t.add_to(g.data(), room);
    } else blk::eq_table(x.zeta.data(), s.k_row(), g.data());
    return g;
}
E reconstruct(const T &t) {
    E sum = E::zero();
    for (int a=0; a<3; ++a) for (int b=0; b<3; ++b) {
        F total=F::zero();
        for (int j=31; j>=0; --j) {
            int i=256*a + 32*b + j;
            total = total*F{4} + F{t[i]} + F{t[i+128]}*F{1ull << 32};
        }
        sum = sum + E::theta(a)*E::theta(b)*E::from(total);
    }
    return sum;
}

#ifdef OMEGA_PROVER
thread_local Payload payload;
thread_local std::chrono::steady_clock::time_point started, committed;
template<class V>
H distribute(const std::vector<LinFirst *> &members, const std::vector<V> &messages) {
    H tree[slots*2]{};
    for (size_t j=0; j<members.size(); ++j) {
        const auto &f=*members[j];
        tree[slots+f.akita_place]=leaf(f, messages[j+1]);
    }
    for (unsigned i=slots-1; i; --i) tree[i]=parent(tree[2*i], tree[2*i+1]);
    for (size_t j=0; j<members.size(); ++j) {
        auto &f=*members[j];
        put(f.akita_proof, messages[0]);
        put(f.akita_proof, messages[j+1]);
        for (size_t i=slots+f.akita_place; i>1; i>>=1) put(f.akita_proof, tree[i^1]);
    }
    return tree[1];
}
void commit(const LinShape &s, LinShared &x, const Words &w) {
    started = std::chrono::steady_clock::now();
    BLK_REQUIRE(s.k_row()<=22 && s.matrix_rows<=w.size(), "Akita Omega geometry");
    BLK_REQUIRE(!x.akita_members.empty() && x.akita_members.size()<=slots, "Akita batch size");
    for (auto *f : x.akita_members) BLK_REQUIRE(f->akita_place<slots, "Akita slot");
    payload = begin(bits(s), s.matrix_rows, x.akita_members.size()+1, w.data());
    std::memcpy(x.akita_root.w, commitment(s, payload).data(), sizeof(H));
    committed = std::chrono::steady_clock::now();
}
void prove(const LinShape &shape, LinShared &x) {
    const unsigned k=bits(shape), n=k+7;
    auto &ms=x.akita_members;
    for (auto *f : ms) {
        f->akita_proof.clear();
        put(f->akita_proof, payload);
    }
    std::vector<T> sums(ms.size()+1);
    // The first chains have joined all g writers. Read at most four requests
    // ahead. Only the original thread touches CUDA or the transcript.
    constexpr size_t ahead=4;
    std::array<std::future<Words>,ahead> queue;
    auto prepare=[&](size_t i) {
        if (i<ms.size()) queue[i%ahead]=std::async(std::launch::async,
            [&,i]{ return left(shape, x, ms[i]); });
    };
    for (size_t i=0; i<ahead; ++i) prepare(i);
    for (unsigned j=0; j<sums.size(); ++j) {
        Words a=j ? queue[(j-1)%ahead].get() : left(shape, x, nullptr);
        partial(j, a.data(), sums[j]);
        if (j) prepare(j-1+ahead);
        (j ? ms[j-1]->akita_dot : x.akita_fold)=reconstruct(sums[j]);
    }
    H state=hash(6, initial(x), sums[0], distribute(ms, sums));
    Alpha alpha;
    std::vector<X> s(n), point(n+1);
    derive(state, alpha, s);
    start(alpha, s.data());
    std::vector<P> products(ms.size()+1);
    for (unsigned q=n; q--;) {
        R r;
        message(q, r, products.data());
        for (auto *f : ms) put(f->akita_proof, r);
        state=q>=k ? hash(7, state, r) : hash(8, state, r, products[0], distribute(ms, products));
        bind(q, point[q]=draw(state, 0));
    }
    point[n]=value();
    auto reduced=std::chrono::steady_clock::now();
    Bytes proof=open(hash(9, state, point[n]), point.data());
    for (auto *f : ms) {
        put(f->akita_proof, point[n]);
        append(f->akita_proof, proof.data(), proof.size());
    }
    auto ms_since=[](auto t, auto t0){return std::chrono::duration<double,std::milli>(t-t0).count();};
    fprintf(stderr, "AKITA-OMEGA rows=%llu n=%u requests=%zu commit_ms=%.3f reduce_ms=%.3f open_ms=%.3f pcs_bytes=%zu packet_bytes=%zu\n",
        (unsigned long long)shape.matrix_rows, n, ms.size(), ms_since(committed,started),
        ms_since(reduced,committed), ms_since(std::chrono::steady_clock::now(),reduced), proof.size(), ms.front()->akita_proof.size());
}
#else
struct Reader {
    const uint8_t *wire;
    size_t len;
    template<class V> bool get(V &v) {
        static_assert(std::is_trivially_copyable_v<V>);
        if (len<sizeof(V)) return false;
        std::memcpy(&v, wire, sizeof(V));
        wire+=sizeof(V);
        len-=sizeof(V);
        return true;
    }
};
template<class V> H root(const LinFirst &f, const V &own, const Path &path) {
    H node=leaf(f, own);
    unsigned j=f.akita_place;
    for (auto &p : path) {
        node=(j&1) ? parent(p,node) : parent(node,p);
        j>>=1;
    }
    return node;
}
bool eq(X x, X y) {return x.c0==y.c0 && x.c1==y.c1;}
bool canonical(X x) {return x.c0<akita_cuda::modulus && x.c1<akita_cuda::modulus;}
template<size_t N> bool canonical(const std::array<X,N> &v) {
    for (auto x : v) if (!canonical(x)) return false;
    return true;
}
template<size_t N> X interpolate(const std::array<X,N> &v, X t) {
    static_assert(N==3 || N==5);
    // L_i(t) = (-1)^(N-1-i) choose(N-1,i) prod_{j!=i}(t-j) / (N-1)!
    constexpr int coeff[]={1,-4,6,-4,1};
    constexpr uint64_t p=akita_cuda::modulus;
    constexpr uint64_t inv=N==3 ? (p+1)/2 : uint64_t((__uint128_t(p)*19+1)/24);
    static_assert(__uint128_t(inv)*(N==3 ? 2 : 24)%p==1);
    X out{};
    for (unsigned i=0; i<N; ++i) {
        X l=akita_cuda::signed_digit(N==3 ? (i==1 ? -2 : 1) : coeff[i]);
        for (unsigned j=0; j<N; ++j) if (i!=j) l=l*(t-X{j,0});
        out=out+v[i]*l;
    }
    return out*X{inv,0};
}
std::vector<X> weights(unsigned k, const X *r) {
    std::vector<X> a(1u<<k);
    a[0]=one;
    for (unsigned j=0; j<k; ++j) for (unsigned i=0; i<(1u<<j); ++i) {
        X hi=a[i]*r[j];
        a[i+(1u<<j)]=hi;
        a[i]=a[i]-hi;
    }
    return a;
}
X project(const T &t, const Alpha &a, const std::vector<X> &w) {
    X v{};
    for (unsigned d=0; d<6; ++d) {
        X u{};
        for (unsigned h=0; h<128; ++h) u=u+w[h]*X{t[128*d+h],0};
        v=v+u*a[d];
    }
    return v;
}
// Factor row equality weights into two small tables. No full witness is needed.
X terminal(const Words &g, size_t m, const Alpha &a, unsigned k, const X *r) {
    unsigned lo=k/2;
    auto l=weights(lo,r), h=weights(k-lo,r+lo);
    X out{};
    for (size_t i=0; i<m; ++i) {
        X v{};
        for (unsigned j=0; j<3; ++j) {
            uint64_t u=g[i].c[j].v;
            v=v+a[2*j]*X{uint32_t(u),0}+a[2*j+1]*X{u>>32,0};
        }
        out=out+v*(l[i&(l.size()-1)]*h[i>>lo]);
    }
    return out;
}
bool verify(const LinShape &shape, const LinShared &x, const LinFirst &f, E dot, Reader in) {
    const unsigned k=bits(shape), n=k+7;
    Payload pub;
    T sums[2];
    Path path;
    H tag;
    std::memcpy(tag.data(), x.akita_root.w, tag.size());
    if (shape.k_row()>22 || f.akita_place>=slots || !in.get(pub) || tag!=commitment(shape,pub)
        || !in.get(sums[0]) || !in.get(sums[1]) || !in.get(path)) return false;
    for (auto &t : sums) for (auto v : t)
        if (v>3*shape.matrix_rows*uint64_t(UINT32_MAX)) return false;
    if (!(reconstruct(sums[0])==x.akita_fold) || !(reconstruct(sums[1])==dot)) return false;
    H state=hash(6, initial(x), sums[0], root(f,sums[1],path));
    std::vector<X> s(n), point(n+1);
    Alpha a;
    derive(state, a, s);
    X gamma=one, target{}, z[2]{};
    for (unsigned q=n; q--;) {
        R r;
        if (!in.get(r) || !canonical(r)) return false;
        if (!eq(gamma*((one-s[q])*r[0]+s[q]*r[1]),target)) return false;
        P msg[2];
        if (q<k) {
            if (q==k-1) {
                auto w=weights(7, point.data()+k);
                for (unsigned j=0; j<2; ++j) z[j]=project(sums[j],a,w);
            }
            if (!in.get(msg[0]) || !in.get(msg[1]) || !in.get(path)) return false;
            for (unsigned j=0; j<2; ++j)
                if (!canonical(msg[j]) || !eq(msg[j][0]+msg[j][1],z[j])) return false;
            state=hash(8, state, r, msg[0], root(f,msg[1],path));
        } else state=hash(7, state, r);
        X t=point[q]=draw(state,0);
        gamma=gamma*akita_cuda::fold(one-s[q],s[q],t);
        target=gamma*interpolate(r,t);
        if (q<k) for (unsigned j=0; j<2; ++j) z[j]=interpolate(msg[j],t);
    }
    X &star=point[n];
    if (!in.get(star) || !canonical(star) || !eq(target,gamma*range(star))) return false;
    for (unsigned j=0; j<2; ++j) {
        Words g=left(shape,x,j ? &f : nullptr);
        if (!eq(z[j], terminal(g,shape.matrix_rows,a,k,point.data())*star)) return false;
    }
    H context=hash(9, state, star);
    return omega_pcs_verify(n,pub.data(),context.data(),reinterpret_cast<const uint64_t*>(point.data()),in.wire,in.len);
}
#endif
} // namespace omega

namespace blk {
#ifdef OMEGA_PROVER
void akita_commit_omega(const LinShape &s, LinShared &x, const std::vector<E> &w) {omega::commit(s,x,w);}
void akita_prove_omega(const LinShape &s, LinShared &x, const std::vector<E> &) {omega::prove(s,x);}
#else
bool akita_verify_omega(const LinShape &s, const LinShared &x, const LinFirst &f,
                        const E &dot, const u8 *wire, size_t size) {
    return omega::verify(s,x,f,dot,{wire,size});
}
#endif
}
