#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#define CK(x) do { cudaError_t e_ = (x); if (e_) { std::printf("CUDA %s @%d\n", cudaGetErrorString(e_), __LINE__); std::exit(1); } } while (0)

typedef unsigned u32;

constexpr int H = 4, W = 128, KEYS = 32;

__device__ __forceinline__ u32 bf2(float lo, float hi) { u32 r; asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo)); return r; }
__device__ __forceinline__ u32 tf(float x) { u32 r; asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(r) : "f"(x)); return r; }
__device__ __forceinline__ void mma_bf16(float (&c)[4], const u32 (&a)[4], u32 b0, u32 b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma_tf32(float (&c)[4], const u32 (&a)[4], u32 b0, u32 b1) {
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

struct Args { const float* q; const float* k; float* out; int M, N, stride; };

template <int HALF = 16>
__device__ __forceinline__ float transposed_sums(float (&v)[32], int lane) {
    const bool upper = lane & HALF;
#pragma unroll
    for (int i = 0; i < HALF; ++i) v[i] = (upper ? v[i + HALF] : v[i]) + __shfl_xor_sync(~0u, upper ? v[i] : v[i + HALF], HALF);
    if constexpr (HALF == 1) return v[0]; else return transposed_sums<HALF / 2>(v, lane);
}

__global__ void engine_narrow(Args p) {
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, row0 = blockIdx.y * 8, first = blockIdx.x * 256 + warp * 32;
    float4 q[8][H];
#pragma unroll
    for (int r = 0; r < 8; ++r)
#pragma unroll
        for (int h = 0; h < H; ++h) q[r][h] = reinterpret_cast<const float4*>(p.q + (size_t) (min(row0 + r, p.M - 1) * H + h) * W)[lane];
    for (int j = 0; j < 32 && first + j < p.N; j += 4) {
        float4 k[4];
#pragma unroll
        for (int b = 0; b < 4; ++b) k[b] = reinterpret_cast<const float4*>(p.k + (size_t) min(first + j + b, p.N - 1) * W)[lane];
        float mine = 0;
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            float part[32];
#pragma unroll
            for (int s = 0; s < 32; ++s) { const float4 a = q[s / H][s % H]; part[s] = __fmaf_rn(a.w, k[b].w, __fmaf_rn(a.z, k[b].z, __fmaf_rn(a.y, k[b].y, a.x * k[b].x))); }
            float score = fmaxf(transposed_sums(part, lane), 0.f);
            score += __shfl_xor_sync(~0u, score, 1);
            score += __shfl_xor_sync(~0u, score, 2);
            if (lane % 4 == b) mine = score;
        }
        const int r = row0 + lane / 4, c = first + j + lane % 4;
        if (r < p.M && c < p.N) p.out[(size_t) r * p.N + c] = mine;
    }
}

enum Form { BF16_LANE_HEADS, BF16_HEAD_PRODUCTS, TF32_LANE_HEADS, BF16_PARTS };

constexpr int KSB = W + 8, KSF = W + 4;
struct PutBf { static __device__ __forceinline__ void put(uint16_t* b, int row, int c, float4 v) { *reinterpret_cast<uint2*>(b + row * KSB + c) = make_uint2(bf2(v.x, v.y), bf2(v.z, v.w)); } };
struct PutF { static __device__ __forceinline__ void put(float* b, int row, int c, float4 v) { *reinterpret_cast<float4*>(b + row * KSF + c) = v; } };

template <Form F>
struct Values { typedef uint16_t V; typedef PutBf Put; static constexpr int STRIDE = KSB; };
template <> struct Values<TF32_LANE_HEADS> { typedef float V; typedef PutF Put; static constexpr int STRIDE = KSF; };

__device__ __forceinline__ u32 left2(float lo, float hi, u32 held) { return bf2(lo - __uint_as_float(held << 16), hi - __uint_as_float(held & 0xffff0000u)); }
struct PutParts {
    static __device__ __forceinline__ void put(uint16_t* b, int row, int c, float4 v) {
        const uint2 high = make_uint2(bf2(v.x, v.y), bf2(v.z, v.w));
        *reinterpret_cast<uint2*>(b + row * 2 * KSB + c) = high;
        *reinterpret_cast<uint2*>(b + (row * 2 + 1) * KSB + c) = make_uint2(left2(v.x, v.y, high.x), left2(v.z, v.w, high.y));
    }
};
template <> struct Values<BF16_PARTS> { typedef uint16_t V; typedef PutParts Put; static constexpr int STRIDE = 2 * KSB; };

template <int T, class V, class Put>
struct KeyStage {
    static constexpr int PF = KEYS * W / 4 / T;
    float4 ahead[PF];
    __device__ __forceinline__ void load(const Args& p, int stage, int t) {
#pragma unroll
        for (int i = 0; i < PF; ++i) {
            const int e = i * T + t, row = stage * KEYS + e / (W / 4);
            ahead[i] = row < p.N ? __ldg(reinterpret_cast<const float4*>(p.k + (size_t) row * W) + e % (W / 4)) : make_float4(0, 0, 0, 0);
        }
    }
    __device__ __forceinline__ void store(V* buf, int t) const {
#pragma unroll
        for (int i = 0; i < PF; ++i) { const int e = i * T + t; Put::put(buf, e / (W / 4), e % (W / 4) * 4, ahead[i]); }
    }
};

template <Form F>
__global__ void __launch_bounds__(256) tensor(Args p) {
    typedef typename Values<F>::V V;
    constexpr int KS = Values<F>::STRIDE, STAGE = KEYS * KS;
    constexpr bool TF = F == TF32_LANE_HEADS, HEADS = F == BF16_HEAD_PRODUCTS, SPLIT = F == BF16_PARTS;
    extern __shared__ __align__(16) char smem[];
    V* keys = reinterpret_cast<V*>(smem);
    const int t = threadIdx.x, warp = t / 32, lane = t % 32, g = lane / 4, c = lane % 4, row0 = blockIdx.y * 32;
    const int stages = (p.N + KEYS - 1) / KEYS;
    if ((int) blockIdx.x >= stages) return;
    constexpr int KP = TF ? 8 : 16, PARTS = W / KP, PRODUCTS = HEADS ? H : 1, N8 = HEADS ? 1 : KEYS / 8;
    u32 a[PRODUCTS][PARTS][4], low[TF || SPLIT ? PRODUCTS : 1][TF || SPLIT ? PARTS : 1][4];
#pragma unroll
    for (int h = 0; h < PRODUCTS; ++h)
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int m = g + 8 * half, row = HEADS ? warp / 4 * 16 + m : warp * 4 + m / H, head = HEADS ? h : m % H;
            const float* q = p.q + (size_t) (min(row0 + row, p.M - 1) * H + head) * W;
#pragma unroll
            for (int k = 0; k < PARTS; ++k)
#pragma unroll
                for (int col = 0; col < 2; ++col) {
                    if constexpr (TF) {
                        const float x = q[k * 8 + c + 4 * col];
                        a[h][k][half + 2 * col] = tf(x);
                        low[h][k][half + 2 * col] = tf(x - __uint_as_float(tf(x)));
                    } else {
                        const float2 v = *reinterpret_cast<const float2*>(q + k * 16 + 2 * c + 8 * col);
                        a[h][k][half + 2 * col] = bf2(v.x, v.y);
                        if constexpr (SPLIT) low[h][k][half + 2 * col] = left2(v.x, v.y, a[h][k][half + 2 * col]);
                    }
                }
        }
    KeyStage<256, V, typename Values<F>::Put> next;
    next.load(p, blockIdx.x, t);
    next.store(keys, t);
    __syncthreads();
    int buf = 0;
    for (int stage = blockIdx.x; stage < stages; stage += p.stride) {
        const bool more = stage + p.stride < stages;
        if (more) next.load(p, stage + p.stride, t);
        float acc[PRODUCTS][N8][4];
#pragma unroll
        for (int h = 0; h < PRODUCTS; ++h)
#pragma unroll
            for (int n = 0; n < N8; ++n) acc[h][n][0] = acc[h][n][1] = acc[h][n][2] = acc[h][n][3] = 0;
        const V* held = keys + buf * STAGE;
#pragma unroll
        for (int k = 0; k < PARTS; ++k)
#pragma unroll
            for (int n = 0; n < N8; ++n) {
                const V* key = held + ((HEADS ? warp % 4 : n) * 8 + g) * KS;
                u32 b0, b1, l0 = 0, l1 = 0;
                if constexpr (TF) {
                    const float x0 = key[k * 8 + c], x1 = key[k * 8 + c + 4];
                    b0 = tf(x0); b1 = tf(x1);
                    l0 = tf(x0 - __uint_as_float(b0)); l1 = tf(x1 - __uint_as_float(b1));
                } else {
                    b0 = *reinterpret_cast<const u32*>(key + k * 16 + 2 * c);
                    b1 = *reinterpret_cast<const u32*>(key + k * 16 + 2 * c + 8);
                    if constexpr (SPLIT) {
                        l0 = *reinterpret_cast<const u32*>(key + KSB + k * 16 + 2 * c);
                        l1 = *reinterpret_cast<const u32*>(key + KSB + k * 16 + 2 * c + 8);
                    }
                }
#pragma unroll
                for (int h = 0; h < PRODUCTS; ++h) {
                    if constexpr (TF) {
                        mma_tf32(acc[h][n], low[h][k], b0, b1);
                        mma_tf32(acc[h][n], a[h][k], l0, l1);
                        mma_tf32(acc[h][n], a[h][k], b0, b1);
                    } else {
                        if constexpr (SPLIT) {
                            mma_bf16(acc[h][n], low[h][k], b0, b1);
                            mma_bf16(acc[h][n], a[h][k], l0, l1);
                        }
                        mma_bf16(acc[h][n], a[h][k], b0, b1);
                    }
                }
            }
        if (more) next.store(keys + (1 - buf) * STAGE, t);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int half = j / 2;
            float sum;
            int row, key;
            if constexpr (HEADS) {
                sum = 0;
#pragma unroll
                for (int h = 0; h < H; ++h) sum += fmaxf(acc[h][0][j], 0.f);
                row = warp / 4 * 16 + g + 8 * half;
                key = warp % 4 * 8 + 2 * c + j % 2;
            } else {
                const bool odd = g & 1, high = g & 2;
                float v[2];
#pragma unroll
                for (int pair = 0; pair < 2; ++pair) {
                    const float x = fmaxf(acc[0][2 * pair % N8][j], 0.f), y = fmaxf(acc[0][(2 * pair + 1) % N8][j], 0.f);
                    v[pair] = (odd ? y : x) + __shfl_xor_sync(~0u, odd ? x : y, 4);
                }
                sum = (high ? v[1] : v[0]) + __shfl_xor_sync(~0u, high ? v[0] : v[1], 8);
                row = warp * 4 + (g + 8 * half) / H;
                key = g % 4 * 8 + 2 * c + j % 2;
            }
            const int r = row0 + row, at = stage * KEYS + key;
            if (r < p.M && at < p.N) p.out[(size_t) r * p.N + at] = sum;
        }
        __syncthreads();
        buf ^= 1;
    }
}

template <int I, int J, int ROWS, int STAGE, int BUFS>
struct Chains {
    static constexpr int ROW_GROUPS = ROWS / I, KEY_GROUPS = STAGE / J, T = ROW_GROUPS * KEY_GROUPS;
    static constexpr int QS = H * W + 4, KEY_WORDS = STAGE * KSF, BYTES = (ROWS * QS + BUFS * KEY_WORDS) * 4;
    static constexpr int PF = STAGE * W / 4 / T;
    __device__ __forceinline__ static int row_slot(int row) { return row / I + row % I * ROW_GROUPS; }
    __device__ __forceinline__ static int key_slot(int key) { return key / J + key % J * KEY_GROUPS; }
    __device__ __forceinline__ static void load(const Args& p, int stage, int t, float4 (&ahead)[PF]) {
#pragma unroll
        for (int i = 0; i < PF; ++i) {
            const int e = i * T + t, row = stage * STAGE + e / (W / 4);
            ahead[i] = row < p.N ? __ldg(reinterpret_cast<const float4*>(p.k + (size_t) row * W) + e % (W / 4)) : make_float4(0, 0, 0, 0);
        }
    }
    __device__ __forceinline__ static void store(float* buf, int t, const float4 (&ahead)[PF]) {
#pragma unroll
        for (int i = 0; i < PF; ++i) { const int e = i * T + t; PutF::put(buf, key_slot(e / (W / 4)), e % (W / 4) * 4, ahead[i]); }
    }
};

template <int I, int J, int ROWS, int STAGE, int BUFS>
__global__ void __launch_bounds__(ROWS / I * (STAGE / J)) fma_chains(Args p) {
    typedef Chains<I, J, ROWS, STAGE, BUFS> C;
    extern __shared__ __align__(16) char smem[];
    float* q = reinterpret_cast<float*>(smem);
    float* keys = q + ROWS * C::QS;
    const int t = threadIdx.x, row0 = blockIdx.y * ROWS, stages = (p.N + STAGE - 1) / STAGE;
    if ((int) blockIdx.x >= stages) return;
    for (int e = t; e < ROWS * H * W / 4; e += C::T) {
        const int row = e / (H * W / 4), col = e % (H * W / 4);
        reinterpret_cast<float4*>(q + C::row_slot(row) * C::QS)[col] = reinterpret_cast<const float4*>(p.q + (size_t) min(row0 + row, p.M - 1) * H * W)[col];
    }
    float4 ahead[C::PF];
    C::load(p, blockIdx.x, t, ahead);
    C::store(keys, t, ahead);
    __syncthreads();
    const int rows = t % C::ROW_GROUPS, group = t / C::ROW_GROUPS;
    int buf = 0;
    for (int stage = blockIdx.x; stage < stages; stage += p.stride) {
        const bool more = stage + p.stride < stages;
        if (more) C::load(p, stage + p.stride, t, ahead);
        const float* held = keys + buf * C::KEY_WORDS;
        float dot[I * H][J];
#pragma unroll
        for (int i = 0; i < I * H; ++i)
#pragma unroll
            for (int j = 0; j < J; ++j) dot[i][j] = 0;
#pragma unroll 4
        for (int col = 0; col < W; col += 4) {
            float4 k[J];
#pragma unroll
            for (int j = 0; j < J; ++j) k[j] = *reinterpret_cast<const float4*>(held + (group + j * C::KEY_GROUPS) * KSF + col);
#pragma unroll
            for (int i = 0; i < I * H; ++i) {
                const float4 a = *reinterpret_cast<const float4*>(q + (rows + i / H * C::ROW_GROUPS) * C::QS + i % H * W + col);
#pragma unroll
                for (int j = 0; j < J; ++j) dot[i][j] = __fmaf_rn(a.w, k[j].w, __fmaf_rn(a.z, k[j].z, __fmaf_rn(a.y, k[j].y, __fmaf_rn(a.x, k[j].x, dot[i][j]))));
            }
        }
        if constexpr (BUFS == 1) __syncthreads();
        if (more) C::store(keys + (BUFS - 1 - buf) * C::KEY_WORDS, t, ahead);
#pragma unroll
        for (int i = 0; i < I; ++i)
#pragma unroll
            for (int j = 0; j < J; ++j) {
                float sum = 0;
#pragma unroll
                for (int h = 0; h < H; ++h) sum += fmaxf(dot[i * H + h][j], 0.f);
                const int r = row0 + rows * I + i, at = stage * STAGE + group * J + j;
                if (r < p.M && at < p.N) p.out[(size_t) r * p.N + at] = sum;
            }
        __syncthreads();
        buf = BUFS - 1 - buf;
    }
}

struct Case { Args p; int sms; const std::vector<double>* reference; const std::vector<double>* terms; };

std::vector<int> best(const auto* scores, int n, int count) {
    std::vector<int> order(n);
    for (int j = 0; j < n; ++j) order[j] = j;
    std::partial_sort(order.begin(), order.begin() + count, order.end(), [&](int x, int y) { return scores[x] > scores[y] || (scores[x] == scores[y] && x < y); });
    order.resize(count);
    std::sort(order.begin(), order.end());
    return order;
}

template <class Launch>
void timed(const char* name, Case at, Launch launch) {
    std::vector<float> spent;
    cudaEvent_t from, to;
    CK(cudaEventCreate(&from)); CK(cudaEventCreate(&to));
    for (int i = 0; i < 40; ++i) {
        CK(cudaEventRecord(from)); launch(at.p); CK(cudaGetLastError()); CK(cudaEventRecord(to)); CK(cudaEventSynchronize(to));
        float ms; CK(cudaEventElapsedTime(&ms, from, to)); spent.push_back(ms);
    }
    std::sort(spent.begin(), spent.end());
    std::vector<float> got((size_t) at.p.M * at.p.N);
    CK(cudaMemcpy(got.data(), at.p.out, got.size() * 4, cudaMemcpyDeviceToHost));
    constexpr int PICKS = 256;
    double worst = 0;
    long moved = 0, picks = 0;
    for (int r = 0; r < at.p.M; ++r) {
        const float* g = &got[(size_t) r * at.p.N]; const double* e = &(*at.reference)[(size_t) r * at.p.N]; const double* t = &(*at.terms)[(size_t) r * at.p.N];
        for (int j = 0; j < at.p.N; ++j) worst = std::max(worst, std::abs(g[j] - e[j]) / t[j]);
        if (at.p.N <= PICKS || (at.p.M > 64 && r % 16)) continue;
        const std::vector<int> a = best(g, at.p.N, PICKS), b = best(e, at.p.N, PICKS);
        std::vector<int> both;
        std::set_intersection(a.begin(), a.end(), b.begin(), b.end(), std::back_inserter(both));
        moved += PICKS - (long) both.size(); picks += PICKS;
    }
    std::printf("  %-40s %8.1f us median %8.1f us best  error %.1e of the terms, %ld of %ld picks moved\n", name, spent[20] * 1000, spent[0] * 1000, worst, moved, picks);
    std::fflush(stdout);
}

template <class Launch>
void striped(const char* name, Case at, int rows, int keys, Launch launch) {
    const int tiles = (at.p.M + rows - 1) / rows, stages = (at.p.N + keys - 1) / keys;
    int before = 0;
    for (const int blocks : {1, 2, 4, 16}) {
        at.p.stride = std::max(1, std::min((blocks * at.sms + tiles - 1) / tiles, stages / 4));
        if (at.p.stride == before) continue;
        before = at.p.stride;
        char label[80]; std::snprintf(label, sizeof label, "%s, %d stripes", name, at.p.stride);
        timed(label, at, [&](Args p) { launch(p, dim3(p.stride, tiles)); });
    }
}

template <Form F>
void tensored(const char* name, Case at) {
    const int bytes = 2 * KEYS * Values<F>::STRIDE * sizeof(typename Values<F>::V);
    CK(cudaFuncSetAttribute(tensor<F>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
    striped(name, at, 32, KEYS, [&](Args p, dim3 grid) { tensor<F><<<grid, 256, bytes>>>(p); });
}

template <int I, int J, int ROWS, int STAGE, int BUFS>
void chained(Case at) {
    typedef Chains<I, J, ROWS, STAGE, BUFS> C;
    CK(cudaFuncSetAttribute(fma_chains<I, J, ROWS, STAGE, BUFS>, cudaFuncAttributeMaxDynamicSharedMemorySize, C::BYTES));
    char name[48]; std::snprintf(name, sizeof name, "F32 %dx%d of %dx%d, %d stages", I, J, ROWS, STAGE, BUFS);
    striped(name, at, ROWS, STAGE, [&](Args p, dim3 grid) { fma_chains<I, J, ROWS, STAGE, BUFS><<<grid, C::T, C::BYTES>>>(p); });
}

int main() {
    int sms = 0; CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
    for (const auto& [M, N] : {std::pair<int, int>{1024, 512}, {1024, 1792}, {1024, 3584}, {8, 3584}, {1, 3584}}) {
        std::mt19937 rng(7);
        std::normal_distribution<float> normal;
        std::vector<float> q((size_t) M * H * W), k((size_t) N * W);
        for (auto& v : q) v = normal(rng);
        for (auto& v : k) v = normal(rng);
        std::vector<double> reference((size_t) M * N), terms(reference.size());
        for (int r = 0; r < M; ++r) for (int j = 0; j < N; ++j) {
            double s = 0, t = 0;
            for (int h = 0; h < H; ++h) {
                double d = 0;
                for (int i = 0; i < W; ++i) { const double x = (double) q[((size_t) r * H + h) * W + i] * k[(size_t) j * W + i]; d += x; t += std::abs(x); }
                s += std::max(d, 0.0);
            }
            reference[(size_t) r * N + j] = s; terms[(size_t) r * N + j] = t;
        }
        float *dq, *dk, *out;
        CK(cudaMalloc(&dq, q.size() * 4)); CK(cudaMalloc(&dk, k.size() * 4)); CK(cudaMalloc(&out, reference.size() * 4));
        CK(cudaMemcpy(dq, q.data(), q.size() * 4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(dk, k.data(), k.size() * 4, cudaMemcpyHostToDevice));
        Case at{{dq, dk, out, M, N, 1}, sms, &reference, &terms};
        std::printf("%d rows by %d keys, %d SMs\n", M, N, sms);
        timed("engine's narrow form", at, [&](Args p) { engine_narrow<<<dim3((p.N + 255) / 256, (p.M + 7) / 8), 256>>>(p); });
        tensored<BF16_LANE_HEADS>("BF16, heads over lanes", at);
        tensored<BF16_HEAD_PRODUCTS>("BF16, a product a head", at);
        tensored<BF16_PARTS>("three BF16, heads over lanes", at);
        tensored<TF32_LANE_HEADS>("three TF32, heads over lanes", at);
        chained<2, 2, 16, 32, 2>(at);
        chained<2, 4, 16, 64, 2>(at);
        chained<2, 4, 32, 32, 2>(at);
        chained<1, 8, 16, 64, 2>(at);
        chained<2, 8, 32, 64, 1>(at);
        chained<4, 4, 32, 64, 1>(at);
        CK(cudaFree(dq)); CK(cudaFree(dk)); CK(cudaFree(out));
    }
    return 0;
}
