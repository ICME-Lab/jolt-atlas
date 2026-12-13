// First Direct round on a 22-bit public replay vector, fixed test point.
// Compare explicit coefficients with in-register projection. Input is
// already resident. Separate timings with and without folding at a fixed test
// challenge.
#include "field/field.h"
#include "fp64.cuh"
#include <algorithm>
#include <cassert>
#include <cstdio>
#include <vector>
using akita_cuda::Ext;
using blk::E;
using blk::F;
constexpr int N = 1 << 22, B = 256, G = N / (2 * B), L = 1 << 11;
#define CK(call)                                                               \
  do {                                                                         \
    auto s = (call);                                                           \
    if (s != cudaSuccess) {                                                    \
      fprintf(stderr, "%s\n", cudaGetErrorString(s));                          \
      exit(1);                                                                 \
    }                                                                          \
  } while (0)
struct Pair {
  Ext a, b;
};
__host__ __device__ Pair operator+(Pair x, Pair y) {
  return {x.a + y.a, x.b + y.b};
}
__host__ __device__ Ext times(Ext a, uint64_t b) {
  return {akita_cuda::reduce(akita_cuda::wide(a.c0, b)),
          akita_cuda::reduce(akita_cuda::wide(a.c1, b))};
}
__host__ __device__ Ext project(E a) {
  return Ext{a.c[0].v, 0} + times({317, 119}, a.c[1].v) +
         times({151, 773}, a.c[2].v);
}
__device__ void reduce_block(Pair p, Pair *out) {
  __shared__ Pair t[B];
  int i = threadIdx.x;
  t[i] = p;
  for (int j = B / 2; j; j >>= 1) {
    __syncthreads();
    if (i < j)
      t[i] = t[i] + t[i + j];
  }
  if (!i)
    out[blockIdx.x] = t[0];
}
__global__ void materialize(const E *eq, Ext *c) {
  int i = blockIdx.x * B + threadIdx.x;
  c[i] = project(eq[i % L] * eq[L + i / L]);
}
template <bool fused>
__global__ void first(const E *eq, const Ext *c, const uint64_t *y, Pair *out) {
  int i = 2 * (blockIdx.x * B + threadIdx.x);
  Ext a, b;
  if (fused) {
    auto h = eq[L + i / L];
    a = project(eq[i % L] * h);
    b = project(eq[i % L + 1] * h);
  } else {
    a = c[i];
    b = c[i + 1];
  }
  reduce_block({times(a, y[i]), times(b - a, akita_cuda::sub(y[i + 1], y[i]))},
               out);
}
__global__ void finish(const Pair *x, Pair *out) {
  Pair p{};
  for (int i = threadIdx.x; i < G; i += B)
    p = p + x[i];
  reduce_block(p, out);
}
template <bool fused>
__global__ void after(const E *eq, const Ext *c, const uint64_t *y, Pair *next,
                      Ext r) {
  int j = blockIdx.x * B + threadIdx.x, i = 2 * j;
  Ext a, b;
  if (fused) {
    auto h = eq[L + i / L];
    a = project(eq[i % L] * h);
    b = project(eq[i % L + 1] * h);
  } else {
    a = c[i];
    b = c[i + 1];
  }
  next[j] = {akita_cuda::fold(a, b, r),
             Ext{y[i], 0} + times(r, akita_cuda::sub(y[i + 1], y[i]))};
}
int main() {
  std::vector<uint64_t> y(N);
  auto f = fopen("vector", "rb");
  assert(f && fread(y.data(), 8, N, f) == N);
  fclose(f);
  std::vector<E> eq(2 * L);
  for (int k = 0; k < 2; k++) {
    auto t = eq.data() + k * L;
    t[0] = E::one();
    for (int j = 0; j < 11; j++) {
      E z = E::from(F{uint64_t(101 + 11 * k + j)}, F{uint64_t(29 + j)},
                    F{uint64_t(73 + k)});
      for (int i = 0; i < (1 << j); i++) {
        t[i + (1 << j)] = t[i] * z;
        t[i] -= t[i + (1 << j)];
      }
    }
  }
  E a = E::zero(), b = E::zero();
  for (int i = 0; i < N; i += 2) {
    auto x = eq[i % L] * eq[L + i / L], z = eq[i % L + 1] * eq[L + i / L];
    a += x * F{y[i]};
    b += (z - x) * (F{y[i + 1]} - F{y[i]});
  }
  Pair ref{project(a), project(b)}, got;
  uint64_t *d;
  E *t;
  Ext *c;
  Pair *p, *q;
  CK(cudaMalloc(&d, N * 8));
  CK(cudaMalloc(&t, eq.size() * sizeof(E)));
  CK(cudaMalloc(&c, N * sizeof(Ext)));
  CK(cudaMalloc(&p, G * sizeof(Pair)));
  CK(cudaMalloc(&q, sizeof(Pair)));
  CK(cudaMemcpy(d, y.data(), N * 8, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(t, eq.data(), eq.size() * sizeof(E), cudaMemcpyHostToDevice));
  cudaEvent_t start, end;
  CK(cudaEventCreate(&start));
  CK(cudaEventCreate(&end));
  Pair *next;
  CK(cudaMalloc(&next, (N / 2) * sizeof(Pair)));
  Ext r{53, 97};
  for (int with_fold = 0; with_fold < 2; with_fold++) {
    std::vector<float> samples[2];
    for (int j = 0; j < 34; j++)
      for (int k = 0; k < 2; k++) {
        int m = (j + k) % 2;
        CK(cudaEventRecord(start));
        if (m)
          first<true><<<G, B>>>(t, nullptr, d, p);
        else {
          materialize<<<N / B, B>>>(t, c);
          first<false><<<G, B>>>(t, c, d, p);
        }
        finish<<<1, B>>>(p, q);
        if (with_fold) {
          if (m)
            after<true><<<G, B>>>(t, nullptr, d, next, r);
          else
            after<false><<<G, B>>>(t, c, d, next, r);
        }
        CK(cudaEventRecord(end));
        CK(cudaEventSynchronize(end));
        float ms;
        CK(cudaEventElapsedTime(&ms, start, end));
        CK(cudaMemcpy(&got, q, sizeof(Pair), cudaMemcpyDeviceToHost));
        assert(got.a.c0 == ref.a.c0 && got.a.c1 == ref.a.c1 &&
               got.b.c0 == ref.b.c0 && got.b.c1 == ref.b.c1);
        if (with_fold && j == 1) {
          std::vector<Pair> folded(N / 2);
          CK(cudaMemcpy(folded.data(), next, (N / 2) * sizeof(Pair),
                        cudaMemcpyDeviceToHost));
          for (int i = 0; i < N; i += 2) {
            auto h = eq[L + i / L];
            auto a = project(eq[i % L] * h), b = project(eq[i % L + 1] * h);
            auto x = a + r * (b - a),
                 v = Ext{y[i], 0} + r * (Ext{y[i + 1], 0} - Ext{y[i], 0});
            auto u = folded[i / 2];
            assert(x.c0 == u.a.c0 && x.c1 == u.a.c1 && v.c0 == u.b.c0 &&
                   v.c1 == u.b.c1);
          }
        }
        if (j >= 3)
          samples[m].push_back(ms);
      }
    for (int m = 0; m < 2; m++) {
      auto &v = samples[m];
      std::sort(v.begin(), v.end());
      printf("with_fold=%d fused=%d warmups=3 n=31 min_ms=%.6f median_ms=%.6f "
             "max_ms=%.6f "
             "coefficient_scratch=%d checked=1\n",
             with_fold, m, v.front(), v[15], v.back(), m ? 0 : N * 16);
    }
  }
}
