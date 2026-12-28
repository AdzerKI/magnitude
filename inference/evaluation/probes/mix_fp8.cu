#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <type_traits>
#include <vector>

#define CK(x) do { cudaError_t e_ = (x); if (e_) { std::printf("CUDA %s @%d\n", cudaGetErrorString(e_), __LINE__); std::exit(1); } } while (0)

typedef unsigned u32;
typedef unsigned short u16;
typedef unsigned char u8;

constexpr int S = 4, H = 2048, D = S * H, LR = 256;
constexpr int TILE_M = 128, CHUNK = 64, STAGES = 3, REPEATS = 40;

struct Bf16 {
    static constexpr const char* NAME = "bf16";
    static constexpr int BYTES = 2;
    static constexpr float LEVELS = 1.0f;
    static constexpr bool SCALED = false;
    typedef float Acc;
};
struct Fp8 {
    static constexpr const char* NAME = "e4m3";
    static constexpr int BYTES = 1;
    static constexpr float LEVELS = 448.0f;
    static constexpr bool SCALED = true;
    typedef float Acc;
};
struct Int8 {
    static constexpr const char* NAME = "int8";
    static constexpr int BYTES = 1;
    static constexpr float LEVELS = 127.0f;
    static constexpr bool SCALED = true;
    typedef int Acc;
};

__device__ __forceinline__ u32 su(const void* p) { return (u32) __cvta_generic_to_shared(p); }
__device__ __forceinline__ void cp16(void* dst, const void* src, bool valid) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(su(dst)), "l"(src), "r"(valid ? 16 : 0) : "memory");
}
__device__ __forceinline__ void commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
__device__ __forceinline__ void ldsm4(u32 (&r)[4], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(su(p)));
}
template <class F>
__device__ __forceinline__ void mma(typename F::Acc (&d)[4], const u32 (&a)[4], u32 b0, u32 b1) {
    if constexpr (std::is_same_v<F, Bf16>)
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                     : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
    else if constexpr (std::is_same_v<F, Fp8>)
        asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                     : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
    else
        asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                     : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ int at(int row, int chunk) { return row * CHUNK + ((chunk ^ ((row >> 1) & 3)) << 4); }
__device__ __forceinline__ float sigmoid(float v) { return 1.0f / (1.0f + __expf(-v)); }
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int x = 16; x; x >>= 1) v += __shfl_xor_sync(0xffffffffu, v, x);
    return v;
}
__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int x = 16; x; x >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, x));
    return v;
}
__device__ __forceinline__ float4 f4(const float* p) { return *reinterpret_cast<const float4*>(p); }
__device__ __forceinline__ float inverse_of(float v) { return v > 0.0f ? 1.0f / v : 0.0f; }

template <class F>
__device__ __forceinline__ void put4(u8* row, int index, const float (&v)[4], float inv) {
    if constexpr (std::is_same_v<F, Bf16>) {
        const u32 lo = (u32) __bfloat16_as_ushort(__float2bfloat16(v[0])) | (u32) __bfloat16_as_ushort(__float2bfloat16(v[1])) << 16;
        const u32 hi = (u32) __bfloat16_as_ushort(__float2bfloat16(v[2])) | (u32) __bfloat16_as_ushort(__float2bfloat16(v[3])) << 16;
        *reinterpret_cast<uint2*>(row + index * 2) = make_uint2(lo, hi);
    } else if constexpr (std::is_same_v<F, Fp8>) {
        const u32 lo = __nv_cvt_float2_to_fp8x2(make_float2(v[0] * inv, v[1] * inv), __NV_SATFINITE, __NV_E4M3);
        const u32 hi = __nv_cvt_float2_to_fp8x2(make_float2(v[2] * inv, v[3] * inv), __NV_SATFINITE, __NV_E4M3);
        *reinterpret_cast<u32*>(row + index) = lo | hi << 16;
    } else {
        u32 w = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) w |= ((u32) __float2int_rn(v[i] * inv) & 0xffu) << (8 * i);
        *reinterpret_cast<u32*>(row + index) = w;
    }
}

template <class F>
__global__ void __launch_bounds__(256 * S) stage(const float* __restrict__ x, const float* __restrict__ norm, const u16* __restrict__ inject,
                                                 u8* __restrict__ codes, float* __restrict__ scale, float* __restrict__ inverse, float* __restrict__ injected) {
    __shared__ float squares[32], peaks[32], sums[S][32];
    const int row = blockIdx.x, s = threadIdx.x >> 8, t = threadIdx.x & 255, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const float* source = x + ((size_t) row * S + s) * H + t * 8;
    const float4 p = f4(source), q = f4(source + 4);
    float v[8] = {p.x, p.y, p.z, p.w, q.x, q.y, q.z, q.w}, sum = 0.0f, dot[S] = {}, peak = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) sum += v[i] * v[i];
    sum = warp_sum(sum);
    if (lane == 0) squares[warp] = sum;
    __syncthreads();
    const float inv_rms = rsqrtf(warp_sum(lane < 8 ? squares[s * 8 + lane] : 0.0f) / H + 1e-6f);
    if (t == 0) inverse[row * S + s] = inv_rms;
    const int k = s * H + t * 8;
    const float4 n0 = f4(norm + k), n1 = f4(norm + k + 4);
    const float n[8] = {n0.x, n0.y, n0.z, n0.w, n1.x, n1.y, n1.z, n1.w};
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        v[i] *= inv_rms * n[i];
        peak = fmaxf(peak, fabsf(v[i]));
    }
#pragma unroll
    for (int j = 0; j < S; ++j) {
        const uint4 w = *reinterpret_cast<const uint4*>(inject + (size_t) j * D + k);
        const u32 b[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
        for (int i = 0; i < 4; ++i) dot[j] += v[2 * i] * __uint_as_float(b[i] << 16) + v[2 * i + 1] * __uint_as_float(b[i] & 0xffff0000u);
    }
    peak = warp_max(peak);
    if (lane == 0) peaks[warp] = peak;
#pragma unroll
    for (int j = 0; j < S; ++j) {
        const float d = warp_sum(dot[j]);
        if (lane == 0) sums[j][warp] = d;
    }
    __syncthreads();
    if (warp < S) {
        const float d = warp_sum(sums[warp][lane]);
        if (lane == 0) injected[row * S + warp] = 2.0f * sigmoid(d / S);
    }
    const float unit = warp_max(peaks[lane]) / F::LEVELS, inv = inverse_of(unit);
    if (threadIdx.x == 0) scale[row] = unit;
    const float lo[4] = {v[0], v[1], v[2], v[3]}, hi[4] = {v[4], v[5], v[6], v[7]};
    u8* out = codes + (size_t) row * D * F::BYTES;
    put4<F>(out, k, lo, inv);
    put4<F>(out, k + 4, hi, inv);
}

template <class F>
__global__ void __launch_bounds__(256, 2) down(const u8* __restrict__ codes, const u8* __restrict__ weight, float* __restrict__ partial, int rows) {
    extern __shared__ __align__(16) u8 smem[];
    constexpr int N = 128, STEPS = H * F::BYTES / CHUNK, STRIDE = D * F::BYTES;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, wm = warp & 3, wn = warp >> 2;
    const int n0 = blockIdx.x * N, m0 = blockIdx.y * TILE_M, part = blockIdx.z;
    u8 *as = smem, *bs = smem + STAGES * TILE_M * CHUNK;
    auto load = [&](int stage, int step) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int id = tid + i * 256, row = id >> 2, chunk = id & 3, offset = part * H * F::BYTES + step * CHUNK + chunk * 16;
            const bool valid = m0 + row < rows;
            cp16(as + stage * TILE_M * CHUNK + at(row, chunk), codes + (size_t) (valid ? m0 + row : 0) * STRIDE + offset, valid);
            cp16(bs + stage * N * CHUNK + at(row, chunk), weight + (size_t) (n0 + row) * STRIDE + offset, true);
        }
        commit();
    };
    typename F::Acc acc[2][4][2][4] = {};
#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) load(s, s);
#pragma unroll 1
    for (int step = 0; step < STEPS; ++step) {
        asm volatile("cp.async.wait_group %0;" ::"n"(STAGES - 2) : "memory");
        __syncthreads();
        if (step + STAGES - 1 < STEPS) load((step + STAGES - 1) % STAGES, step + STAGES - 1);
        else commit();
        const u8 *a_at = as + (step % STAGES) * TILE_M * CHUNK, *b_at = bs + (step % STAGES) * N * CHUNK;
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            u32 a[2][4], b[4][4];
#pragma unroll
            for (int m = 0; m < 2; ++m) ldsm4(a[m], a_at + at(wm * 32 + m * 16 + (lane & 15), k * 2 + (lane >> 4)));
#pragma unroll
            for (int c = 0; c < 4; ++c) ldsm4(b[c], b_at + at(wn * 64 + c * 16 + (lane & 7) + ((lane >> 4) << 3), k * 2 + ((lane >> 3) & 1)));
#pragma unroll
            for (int m = 0; m < 2; ++m)
#pragma unroll
                for (int c = 0; c < 4; ++c)
#pragma unroll
                    for (int d = 0; d < 2; ++d) mma<F>(acc[m][c][d], a[m], b[c][d * 2], b[c][d * 2 + 1]);
        }
    }
    const int g = lane >> 2, q = lane & 3;
#pragma unroll
    for (int m = 0; m < 2; ++m)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int row = m0 + wm * 32 + m * 16 + h * 8 + g;
            if (row >= rows) continue;
#pragma unroll
            for (int c = 0; c < 4; ++c)
#pragma unroll
                for (int d = 0; d < 2; ++d)
                    *reinterpret_cast<float2*>(partial + ((size_t) row * S + part) * LR + n0 + wn * 64 + c * 16 + d * 8 + 2 * q) =
                        make_float2((float) acc[m][c][d][h * 2], (float) acc[m][c][d][h * 2 + 1]);
        }
}

template <class F>
__global__ void collect(const float* __restrict__ partial, const float* __restrict__ scale, const float* __restrict__ weight_scale,
                        u8* __restrict__ low, float* __restrict__ low_scale, int rows) {
    const int row = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (row >= rows) return;
    float v[8] = {}, peak = 0.0f;
#pragma unroll
    for (int s = 0; s < S; ++s) {
        const float* p = partial + ((size_t) row * S + s) * LR + lane * 8;
        const float4 a = f4(p), b = f4(p + 4);
        const float w[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
        for (int i = 0; i < 8; ++i) v[i] += w[i];
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float x = (F::SCALED ? v[i] * scale[row] * weight_scale[lane * 8 + i] : v[i]) / S;
        v[i] = x * sigmoid(x);
        peak = fmaxf(peak, fabsf(v[i]));
    }
    const float unit = warp_max(peak) / F::LEVELS, inv = inverse_of(unit);
    if (lane == 0) low_scale[row] = unit;
    const float lo[4] = {v[0], v[1], v[2], v[3]}, hi[4] = {v[4], v[5], v[6], v[7]};
    u8* out = low + (size_t) row * LR * F::BYTES;
    put4<F>(out, lane * 8, lo, inv);
    put4<F>(out, lane * 8 + 4, hi, inv);
}

__device__ __forceinline__ int column(int g) {
    const int s = g & 15, tile = s >> 3, c = s & 7;
    return (g & 16) + 4 * (c >> 1) + 2 * tile + (c & 1);
}

template <class F>
__global__ void __launch_bounds__(256, 2) up(const u8* __restrict__ low, const float* __restrict__ low_scale, const u8* __restrict__ weight,
                                             const float* __restrict__ weight_scale, const float* __restrict__ x, const float* __restrict__ inverse,
                                             const float* __restrict__ norm, float* __restrict__ mixed, int rows) {
    extern __shared__ __align__(16) u8 smem[];
    constexpr int COLUMNS = 32, N = S * COLUMNS, STRIDE = LR * F::BYTES, STEPS = STRIDE / CHUNK;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, wm = warp & 3, wn = warp >> 2;
    const int d0 = blockIdx.x * COLUMNS, m0 = blockIdx.y * TILE_M;
    u8 *as = smem, *bs = smem + STAGES * TILE_M * CHUNK;
    auto load = [&](int stage, int step) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int id = tid + i * 256, row = id >> 2, chunk = id & 3;
            const bool valid = m0 + row < rows;
            const size_t from = (size_t) (row / COLUMNS) * H + d0 + column(row % COLUMNS);
            cp16(as + stage * TILE_M * CHUNK + at(row, chunk), low + (size_t) (valid ? m0 + row : 0) * STRIDE + step * CHUNK + chunk * 16, valid);
            cp16(bs + stage * N * CHUNK + at(row, chunk), weight + from * STRIDE + step * CHUNK + chunk * 16, true);
        }
        commit();
    };
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int id = tid + i * 256, row = m0 + (id >> 3);
        if (row < rows) asm volatile("prefetch.global.L2 [%0];" ::"l"(x + ((size_t) row * S + ((id >> 1) & 3)) * H + d0 + (id & 1) * 16));
    }
    typename F::Acc acc[2][S][2][4] = {};
#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) load(s, s);
#pragma unroll 1
    for (int step = 0; step < STEPS; ++step) {
        asm volatile("cp.async.wait_group %0;" ::"n"(STAGES - 2) : "memory");
        __syncthreads();
        if (step + STAGES - 1 < STEPS) load((step + STAGES - 1) % STAGES, step + STAGES - 1);
        else commit();
        const u8 *a_at = as + (step % STAGES) * TILE_M * CHUNK, *b_at = bs + (step % STAGES) * N * CHUNK;
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            u32 a[2][4], b[S][4];
#pragma unroll
            for (int m = 0; m < 2; ++m) ldsm4(a[m], a_at + at(wm * 32 + m * 16 + (lane & 15), k * 2 + (lane >> 4)));
#pragma unroll
            for (int c = 0; c < S; ++c) ldsm4(b[c], b_at + at(c * COLUMNS + wn * 16 + (lane & 7) + ((lane >> 4) << 3), k * 2 + ((lane >> 3) & 1)));
#pragma unroll
            for (int m = 0; m < 2; ++m)
#pragma unroll
                for (int c = 0; c < S; ++c)
#pragma unroll
                    for (int d = 0; d < 2; ++d) mma<F>(acc[m][c][d], a[m], b[c][d * 2], b[c][d * 2 + 1]);
        }
    }
    const int g = lane >> 2, q = lane & 3, d = d0 + wn * 16 + 4 * q;
#pragma unroll
    for (int m = 0; m < 2; ++m)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int row = m0 + wm * 32 + m * 16 + h * 8 + g;
            if (row >= rows) continue;
            const float unit = F::SCALED ? low_scale[row] : 1.0f;
            const float4 rs = f4(inverse + row * S);
            const float inv[S] = {rs.x, rs.y, rs.z, rs.w};
            float out[4] = {};
#pragma unroll
            for (int c = 0; c < S; ++c) {
                const float4 xv = f4(x + ((size_t) row * S + c) * H + d), nv = f4(norm + c * H + d);
                const float4 wv = F::SCALED ? f4(weight_scale + c * H + d) : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
                const float xs[4] = {xv.x, xv.y, xv.z, xv.w}, ns[4] = {nv.x, nv.y, nv.z, nv.w}, ws[4] = {wv.x, wv.y, wv.z, wv.w};
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    out[j] += xs[j] * inv[c] * ns[j] * sigmoid((float) acc[m][c][j >> 1][h * 2 + (j & 1)] * unit * ws[j]);
            }
            *reinterpret_cast<float4*>(mixed + (size_t) row * H + d) = make_float4(out[0] / S, out[1] / S, out[2] / S, out[3] / S);
        }
}

template <class T>
T* uploaded(const std::vector<T>& v) {
    T* p;
    CK(cudaMalloc(&p, v.size() * sizeof(T)));
    CK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    return p;
}
template <class T>
T* room(size_t count) {
    T* p;
    CK(cudaMalloc(&p, count * sizeof(T)));
    return p;
}

template <class F>
void packed(const std::vector<float>& w, int rows, int columns, std::vector<u8>& codes, std::vector<float>& scales) {
    codes.resize((size_t) rows * columns * F::BYTES);
    scales.assign(rows, 1.0f);
    for (int r = 0; r < rows; ++r) {
        const float* v = w.data() + (size_t) r * columns;
        float peak = 0.0f;
        for (int c = 0; c < columns; ++c) peak = std::max(peak, std::fabs(v[c]));
        if (F::SCALED) scales[r] = peak / F::LEVELS;
        for (int c = 0; c < columns; ++c) {
            const size_t i = (size_t) r * columns + c;
            if constexpr (std::is_same_v<F, Bf16>) reinterpret_cast<u16*>(codes.data())[i] = __bfloat16_as_ushort(__float2bfloat16(v[c]));
            else if constexpr (std::is_same_v<F, Fp8>) codes[i] = __nv_cvt_float_to_fp8(v[c] / scales[r], __NV_SATFINITE, __NV_E4M3);
            else codes[i] = (u8) (int8_t) std::lrintf(v[c] / scales[r]);
        }
    }
}

template <class Launch>
double micros(Launch&& launch) {
    std::vector<double> times;
    for (int i = 0; i < REPEATS; ++i) {
        cudaEvent_t from, to;
        CK(cudaEventCreate(&from));
        CK(cudaEventCreate(&to));
        CK(cudaEventRecord(from));
        launch();
        CK(cudaEventRecord(to));
        CK(cudaEventSynchronize(to));
        float ms;
        CK(cudaEventElapsedTime(&ms, from, to));
        times.push_back(ms * 1e3);
        CK(cudaEventDestroy(from));
        CK(cudaEventDestroy(to));
    }
    CK(cudaGetLastError());
    std::nth_element(times.begin(), times.begin() + REPEATS / 2, times.end());
    return times[REPEATS / 2];
}

struct Model {
    int rows;
    std::vector<float> x, norm, down, up;
    std::vector<u16> inject;
};

std::vector<float> reference(const Model& m, int rows) {
    std::vector<float> out((size_t) rows * H), z(D), low(LR);
    for (int r = 0; r < rows; ++r) {
        const float* x = m.x.data() + (size_t) r * D;
        for (int s = 0; s < S; ++s) {
            double sum = 0;
            for (int i = 0; i < H; ++i) sum += (double) x[s * H + i] * x[s * H + i];
            const double inverse = 1.0 / std::sqrt(sum / H + 1e-6);
            for (int i = 0; i < H; ++i) z[s * H + i] = x[s * H + i] * inverse * m.norm[s * H + i];
        }
        for (int n = 0; n < LR; ++n) {
            double v = 0;
            for (int k = 0; k < D; ++k) v += (double) m.down[(size_t) n * D + k] * z[k];
            v /= S;
            low[n] = v / (1.0 + std::exp(-v));
        }
        for (int i = 0; i < H; ++i) {
            double total = 0;
            for (int s = 0; s < S; ++s) {
                double v = 0;
                for (int n = 0; n < LR; ++n) v += (double) m.up[(size_t) (s * H + i) * LR + n] * low[n];
                total += z[s * H + i] / (1.0 + std::exp(-v)) / S;
            }
            out[(size_t) r * H + i] = total;
        }
    }
    return out;
}

template <class F>
void measured(const Model& m, const std::vector<float>& expected, int checked) {
    std::vector<u8> down_codes, up_codes;
    std::vector<float> down_scales, up_scales;
    packed<F>(m.down, LR, D, down_codes, down_scales);
    packed<F>(m.up, D, LR, up_codes, up_scales);
    const int rows = m.rows, blocks = (rows + TILE_M - 1) / TILE_M;
    float *x = uploaded(m.x), *norm = uploaded(m.norm), *dw = uploaded(down_scales), *uw = uploaded(up_scales);
    u16* inject = uploaded(m.inject);
    u8 *down_w = uploaded(down_codes), *up_w = uploaded(up_codes);
    u8 *codes = room<u8>((size_t) rows * D * F::BYTES), *low = room<u8>((size_t) rows * LR * F::BYTES);
    float *scale = room<float>(rows), *low_scale = room<float>(rows), *inverse = room<float>(rows * S), *injected = room<float>(rows * S);
    float *partial = room<float>((size_t) rows * S * LR), *mixed = room<float>((size_t) rows * H);
    const size_t shared = STAGES * (TILE_M + 128) * CHUNK;
    const double staged = micros([&] { stage<F><<<rows, 256 * S>>>(x, norm, inject, codes, scale, inverse, injected); });
    const double lowered = micros([&] { down<F><<<dim3(LR / 128, blocks, S), 256, shared>>>(codes, down_w, partial, rows); });
    const double collected = micros([&] { collect<F><<<(rows + 7) / 8, 256>>>(partial, scale, dw, low, low_scale, rows); });
    const double raised = micros([&] { up<F><<<dim3(H / 32, blocks), 256, shared>>>(low, low_scale, up_w, uw, x, inverse, norm, mixed, rows); });
    std::vector<float> got((size_t) checked * H);
    CK(cudaMemcpy(got.data(), mixed, got.size() * sizeof(float), cudaMemcpyDeviceToHost));
    double error = 0, power = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        error += std::pow((double) got[i] - expected[i], 2);
        power += std::pow((double) expected[i], 2);
    }
    std::printf("%-4s rows %4d: stage %6.1f + down %6.1f + collect %5.1f = %6.1f us, up %6.1f us, error %.2e\n", F::NAME, rows, staged, lowered,
                collected, staged + lowered + collected, raised, std::sqrt(error / power));
    for (void* p : {(void*) x, (void*) norm, (void*) dw, (void*) uw, (void*) inject, (void*) down_w, (void*) up_w, (void*) codes, (void*) low,
                    (void*) scale, (void*) low_scale, (void*) inverse, (void*) injected, (void*) partial, (void*) mixed})
        CK(cudaFree(p));
}

int main() {
    std::mt19937 rng(7);
    std::normal_distribution<float> normal(0.0f, 1.0f);
    for (int rows : {128, 512, 1024}) {
        Model m{rows, std::vector<float>((size_t) rows * D), std::vector<float>(D), std::vector<float>((size_t) LR * D),
                std::vector<float>((size_t) D * LR), std::vector<u16>((size_t) S * D)};
        for (auto& v : m.x) v = normal(rng);
        for (auto& v : m.norm) v = 1.0f + 0.1f * normal(rng);
        for (auto& v : m.down) v = 0.03f * normal(rng);
        for (auto& v : m.up) v = 0.05f * normal(rng);
        for (auto& v : m.inject) v = __bfloat16_as_ushort(__float2bfloat16(0.01f * normal(rng)));
        const int checked = 2;
        const std::vector<float> expected = reference(m, checked);
        for (int pass = 0; pass < 2; ++pass) {
            measured<Bf16>(m, expected, checked);
            measured<Fp8>(m, expected, checked);
            measured<Int8>(m, expected, checked);
        }
    }
}
