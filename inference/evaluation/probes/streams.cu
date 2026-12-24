#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <type_traits>
#include <vector>

#define CK(x) do { cudaError_t e_ = (x); if (e_) { std::printf("CUDA %s @%d\n", cudaGetErrorString(e_), __LINE__); std::exit(1); } } while (0)

typedef unsigned u32;
typedef unsigned short u16;
typedef unsigned long long u64;

constexpr int S = 4, H = 2048, D = S * H, GROUPS = H / 8;
static_assert(GROUPS == 256);

__device__ __forceinline__ u32 bf(float v) {
    u16 r;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(r) : "f"(v));
    return r;
}

struct F32 {
    typedef float T;
    static constexpr const char* NAME = "f32";
    static __device__ __forceinline__ float keep(float v) { return v; }
    static __device__ __forceinline__ void load(const T* p, float (&v)[8]) {
        const float4 a = *reinterpret_cast<const float4*>(p), b = *reinterpret_cast<const float4*>(p + 4);
        v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w; v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w;
    }
    static __device__ __forceinline__ void store(T* p, const float (&v)[8]) {
        *reinterpret_cast<float4*>(p) = make_float4(v[0], v[1], v[2], v[3]);
        *reinterpret_cast<float4*>(p + 4) = make_float4(v[4], v[5], v[6], v[7]);
    }
};

struct BF16 {
    typedef u16 T;
    static constexpr const char* NAME = "bf16";
    static __device__ __forceinline__ float keep(float v) { return __uint_as_float(bf(v) << 16); }
    static __device__ __forceinline__ void load(const T* p, float (&v)[8]) {
        const uint4 a = *reinterpret_cast<const uint4*>(p);
        const u32 w[4] = {a.x, a.y, a.z, a.w};
#pragma unroll
        for (int i = 0; i < 4; ++i) { v[2 * i] = __uint_as_float(w[i] << 16); v[2 * i + 1] = __uint_as_float(w[i] & 0xffff0000u); }
    }
    static __device__ __forceinline__ void store(T* p, const float (&v)[8]) {
        u32 w[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) w[i] = bf(v[2 * i]) | bf(v[2 * i + 1]) << 16;
        *reinterpret_cast<uint4*>(p) = make_uint4(w[0], w[1], w[2], w[3]);
    }
};

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int x = 16; x; x >>= 1) v += __shfl_xor_sync(0xffffffffu, v, x);
    return v;
}

template <class E>
__global__ void join(const typename E::T* in, const u16* y, const float* inject, typename E::T* out) {
    const u64 m = blockIdx.x;
    for (int i = threadIdx.x; i < S * GROUPS; i += blockDim.x) {
        float v[8], add[8];
        E::load(in + m * D + i * 8, v);
        BF16::load(y + m * H + i % GROUPS * 8, add);
        const float by = inject[m * S + i / GROUPS];
#pragma unroll
        for (int e = 0; e < 8; ++e) v[e] = v[e] + add[e] * by;
        E::store(out + m * D + i * 8, v);
    }
}

template <class E>
__global__ void stage(const typename E::T* x, const float* norm, u16* staged, float* inverse) {
    __shared__ float sums[8];
    const u64 at = (u64) blockIdx.x * H + threadIdx.x * 8;
    const int stream = blockIdx.x % S;
    float v[8], sum = 0.0f;
    E::load(x + at, v);
#pragma unroll
    for (int e = 0; e < 8; ++e) sum = fmaf(v[e], v[e], sum);
    sum = warp_sum(sum);
    if (threadIdx.x % 32 == 0) sums[threadIdx.x / 32] = sum;
    __syncthreads();
    const float inv = rsqrtf(warp_sum(threadIdx.x % 32 < 8 ? sums[threadIdx.x % 32] : 0.0f) / H + 1e-6f);
    if (threadIdx.x == 0) inverse[blockIdx.x] = inv;
    float n[8];
    F32::load(norm + stream * H + threadIdx.x * 8, n);
#pragma unroll
    for (int e = 0; e < 8; ++e) v[e] = v[e] * inv * n[e];
    BF16::store(staged + at, v);
}

template <class E, bool INJECT>
__global__ void __launch_bounds__(S * GROUPS) fused(typename E::T* x, const u16* y, const float* inject, const float* norm,
                                                   const u16* weights, u16* staged, float* inverse, float* logits) {
    __shared__ float sums[S][8], dots[S][32];
    const u64 m = blockIdx.x;
    const int stream = threadIdx.x / GROUPS, group = threadIdx.x % GROUPS, lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int k = stream * H + group * 8;
    typename E::T* at = x + m * D + k;
    float v[8], add[8], n[8], sum = 0.0f;
    E::load(at, v);
    BF16::load(y + m * H + group * 8, add);
    F32::load(norm + k, n);
    const float by = inject[m * S + stream];
#pragma unroll
    for (int e = 0; e < 8; ++e) v[e] = E::keep(v[e] + add[e] * by);
    E::store(at, v);
#pragma unroll
    for (int e = 0; e < 8; ++e) sum = fmaf(v[e], v[e], sum);
    sum = warp_sum(sum);
    if (lane == 0) sums[stream][warp % 8] = sum;
    __syncthreads();
    const float inv = rsqrtf(warp_sum(lane < 8 ? sums[stream][lane] : 0.0f) / H + 1e-6f);
    if (group == 0) inverse[m * S + stream] = inv;
#pragma unroll
    for (int e = 0; e < 8; ++e) v[e] = v[e] * inv * n[e];
    BF16::store(staged + m * D + k, v);
    if (INJECT) {
#pragma unroll
        for (int j = 0; j < S; ++j) {
            float w[8], dot = 0.0f;
            BF16::load(weights + j * D + k, w);
#pragma unroll
            for (int e = 0; e < 8; ++e) dot = fmaf(v[e], w[e], dot);
            dot = warp_sum(dot);
            if (lane == 0) dots[j][warp] = dot;
        }
        __syncthreads();
        if (warp < S) {
            const float dot = warp_sum(dots[warp][lane]);
            if (lane == 0) logits[m * S + warp] = dot;
        }
    }
}

__global__ void drain(const uint4* staged, u32* out) {
    u32 sum = 0;
    const u64 n = D / 8;
    for (u64 i = threadIdx.x; i < n; i += blockDim.x) { const uint4 v = staged[blockIdx.x * n + i]; sum ^= v.x ^ v.y ^ v.z ^ v.w; }
    if (sum == 0x5a5a1234u) out[0] = sum;
}

template <class E>
__global__ void collapse(const typename E::T* x, const float* norm, const float* inverse, float* out) {
    const u64 m = blockIdx.x;
    float total[8] = {};
#pragma unroll
    for (int s = 0; s < S; ++s) {
        float v[8], n[8];
        E::load(x + m * D + s * H + threadIdx.x * 8, v);
        F32::load(norm + s * H + threadIdx.x * 8, n);
        const float inv = inverse[m * S + s];
#pragma unroll
        for (int e = 0; e < 8; ++e) total[e] += v[e] * inv * n[e] * 0.25f;
    }
    F32::store(out + m * H + threadIdx.x * 8, total);
}

template <class T> T* uploaded(const std::vector<T>& v) {
    T* p;
    CK(cudaMalloc(&p, v.size() * sizeof(T)));
    CK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    return p;
}

template <class T> T* zeroed(size_t n) { return uploaded(std::vector<T>(n)); }

u16 host_bf(float v) { u32 u; std::memcpy(&u, &v, 4); return (u16) (u >> 16); }

template <class F> double timed(F pass) {
    cudaEvent_t a, b;
    CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
    std::vector<double> took;
    for (int r = 0; r < 9; ++r) {
        CK(cudaEventRecord(a));
        for (int i = 0; i < 40; ++i) pass(i);
        CK(cudaEventRecord(b));
        CK(cudaEventSynchronize(b));
        float ms;
        CK(cudaEventElapsedTime(&ms, a, b));
        took.push_back(ms * 1000.0 / 40);
    }
    std::sort(took.begin(), took.end());
    return took[took.size() / 2];
}

struct Rows {
    int m;
    u16* y;
    float *inject, *norm;
    u16* weights;
    std::vector<float> x;
};

template <class E> typename E::T* streams(const Rows& r) {
    std::vector<typename E::T> v(r.x.size());
    for (size_t i = 0; i < v.size(); ++i) {
        const u16 h = host_bf(r.x[i]);
        if constexpr (sizeof(typename E::T) == 2) v[i] = h; else { const u32 u = (u32) h << 16; std::memcpy(&v[i], &u, 4); }
    }
    return uploaded(v);
}

template <class E> void measured(const Rows& r) {
    typedef typename E::T T;
    const size_t n = (size_t) r.m * D;
    T *a = streams<E>(r), *b = zeroed<T>(n), *c = streams<E>(r);
    u16 *staged = zeroed<u16>(n), *fused_staged = zeroed<u16>(n);
    float *inverse = zeroed<float>(r.m * S), *logits = zeroed<float>(r.m * S), *out = zeroed<float>((size_t) r.m * H);
    u32* sink = zeroed<u32>(1);
    join<E><<<r.m, 256>>>(a, r.y, r.inject, b);
    stage<E><<<r.m * S, GROUPS>>>(b, r.norm, staged, inverse);
    fused<E, false><<<r.m, S * GROUPS>>>(c, r.y, r.inject, r.norm, r.weights, fused_staged, inverse, logits);
    std::vector<u16> one(n), two(n);
    CK(cudaMemcpy(one.data(), staged, n * 2, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(two.data(), fused_staged, n * 2, cudaMemcpyDeviceToHost));
    size_t apart = 0;
    for (size_t i = 0; i < n; ++i) apart += one[i] != two[i];
    const auto up = [&](const T* x) { collapse<E><<<r.m, GROUPS>>>(x, r.norm, inverse, out); };
    const auto down = [&] { drain<<<r.m, 256>>>((const uint4*) staged, sink); };
    const auto joining = [&](int i) { join<E><<<r.m, 256>>>(i % 2 ? b : a, r.y, r.inject, i % 2 ? a : b); };
    const auto staging = [&](int i) { stage<E><<<r.m * S, GROUPS>>>(i % 2 ? a : b, r.norm, staged, inverse); };
    const auto fusing = [&](auto inject) { fused<E, decltype(inject)::value><<<r.m, S * GROUPS>>>(c, r.y, r.inject, r.norm, r.weights, staged, inverse, logits); };
    const double joins = timed(joining), stages = timed(staging), reads = timed([&](int i) { up(i % 2 ? a : b); }), drains = timed([&](int) { down(); });
    const double split = timed([&](int i) { joining(i); staging(i); down(); up(i % 2 ? a : b); });
    const double single = timed([&](int) { fusing(std::false_type{}); down(); up(c); });
    const double inject = timed([&](int) { fusing(std::true_type{}); down(); up(c); });
    std::printf("%5d rows %-4s join %6.1f stage %6.1f drain %6.1f up %6.1f | split %6.1f fused %6.1f fused+inject %6.1f us, %zu codes apart\n",
                r.m, E::NAME, joins, stages, drains, reads, split, single, inject, apart);
    for (void* p : {(void*) a, (void*) b, (void*) c, (void*) staged, (void*) fused_staged, (void*) inverse, (void*) logits, (void*) out, (void*) sink}) CK(cudaFree(p));
}

__global__ void flush(const uint4* cold, u32* out) {
    u32 sum = 0;
    for (u64 i = (u64) blockIdx.x * blockDim.x + threadIdx.x; i < (128ull << 20) / 16; i += (u64) gridDim.x * blockDim.x) {
        const uint4 v = cold[i];
        sum ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if (sum == 0x5a5a1234u) out[0] = sum;
}

template <class F> double after_flush(const uint4* cold, u32* sink, F pass) {
    cudaEvent_t a, b;
    CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
    std::vector<double> took;
    for (int r = 0; r < 60; ++r) {
        flush<<<4096, 256>>>(cold, sink);
        CK(cudaEventRecord(a));
        pass();
        CK(cudaEventRecord(b));
        CK(cudaEventSynchronize(b));
        float ms;
        CK(cudaEventElapsedTime(&ms, a, b));
        took.push_back(ms * 1000.0);
    }
    std::sort(took.begin(), took.end());
    return took[took.size() / 2];
}

template <class E> void striped(const Rows& r, bool in_place) {
    typedef typename E::T T;
    const size_t n = (size_t) r.m * D;
    T *a = streams<E>(r), *b = in_place ? a : zeroed<T>(n);
    u16* staged = zeroed<u16>(n);
    float *inverse = zeroed<float>(r.m * S), *logits = zeroed<float>(r.m * S), *out = zeroed<float>((size_t) r.m * H);
    u32* sink = zeroed<u32>(1);
    uint4* cold = zeroed<uint4>((128ull << 20) / 16);
    std::printf("%5d rows %-4s %s, cold:", r.m, E::NAME, in_place ? "in place" : "apart   ");
    for (int rows = r.m; rows >= 128; rows /= 2) {
        const auto pass = [&](bool fuse) {
            for (int at = 0; at < r.m; at += rows) {
                const T* old = a + (size_t) at * D;
                T* x = b + (size_t) at * D;
                const u16* y = r.y + (size_t) at * H;
                const float* by = r.inject + at * S;
                float* inv = inverse + at * S;
                if (fuse) {
                    fused<E, false><<<rows, S * GROUPS>>>(x, y, by, r.norm, r.weights, staged, inv, logits);
                } else {
                    join<E><<<rows, 256>>>(old, y, by, x);
                    stage<E><<<rows * S, GROUPS>>>(x, r.norm, staged, inv);
                }
                drain<<<rows, 256>>>((const uint4*) staged, sink);
                collapse<E><<<rows, GROUPS>>>(x, r.norm, inv, out + (size_t) at * H);
            }
        };
        std::printf(" %d: %6.1f", rows, after_flush(cold, sink, [&] { pass(false); }));
        if (in_place) std::printf(" fused %6.1f", after_flush(cold, sink, [&] { pass(true); }));
    }
    std::printf(" us\n");
    if (!in_place) CK(cudaFree(b));
    for (void* p : {(void*) a, (void*) staged, (void*) inverse, (void*) logits, (void*) out, (void*) sink, (void*) cold}) CK(cudaFree(p));
}

int main() {
    std::mt19937 rng(7);
    std::normal_distribution<float> normal(0.0f, 1.0f);
    for (int m : {512, 1024}) {
        std::vector<float> x((size_t) m * D), inject(m * S), norm(D);
        std::vector<u16> y((size_t) m * H), weights((size_t) S * D);
        for (auto& v : x) v = normal(rng);
        for (auto& v : inject) v = 1e-3f * normal(rng);
        for (auto& v : norm) v = 1.0f + 0.1f * normal(rng);
        for (auto& v : y) v = host_bf(normal(rng));
        for (auto& v : weights) v = host_bf(0.01f * normal(rng));
        const Rows r{m, uploaded(y), uploaded(inject), uploaded(norm), uploaded(weights), x};
        for (int pass = 0; pass < 2; ++pass) { measured<F32>(r); measured<BF16>(r); }
        if (m == 1024) for (bool in_place : {false, true}) { striped<F32>(r, in_place); striped<BF16>(r, in_place); }
    }
}
