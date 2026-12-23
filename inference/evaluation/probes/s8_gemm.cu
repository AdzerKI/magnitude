#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#define CK(x) do { cudaError_t e_ = (x); if (e_) { std::printf("CUDA %s @%d\n", cudaGetErrorString(e_), __LINE__); std::exit(1); } } while (0)

typedef unsigned u32;
typedef unsigned long long u64;
typedef unsigned char u8;

__device__ __forceinline__ u32 su(const void* p) { return (u32) __cvta_generic_to_shared(p); }
__device__ __forceinline__ u32 prmt(u32 a, u32 b, u32 s) { u32 v; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(v) : "r"(a), "r"(b), "r"(s)); return v; }
__device__ __forceinline__ float fma_rn(float a, float b, float c) { float r; asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(r) : "f"(a), "f"(b), "f"(c)); return r; }
__device__ __forceinline__ float f16f(unsigned short v) { float r; asm("cvt.f32.f16 %0, %1;" : "=f"(r) : "h"(v)); return r; }
__device__ __forceinline__ void mma_s8(int (&c)[4], const uint4& a, u32 b0, u32 b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3]) : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mb_init(u64* b, u32 n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(su(b)), "r"(n) : "memory"); }
__device__ __forceinline__ void mb_wait(u64* b, u32 phase) {
    asm volatile("{\n.reg .pred d;\nw_%=:\nmbarrier.try_wait.parity.shared::cta.b64 d, [%0], %1, %2;\n@d bra e_%=;\nbra w_%=;\ne_%=:\n}\n"
                 ::"r"(su(b)), "r"(phase), "r"(0x989680u) : "memory");
}
__device__ __forceinline__ void mb_arrive(u64* b) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(su(b)) : "memory"); }
__device__ __forceinline__ void mb_expect(u64* b, u32 bytes) { asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(su(b)), "r"(bytes) : "memory"); }
__device__ __forceinline__ void bulk(void* dst, const void* src, u32 bytes, u64* bar) {
    asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                 ::"r"(su(dst)), "l"(src), "r"(bytes), "r"(su(bar)) : "memory");
}
__device__ __forceinline__ void cp4(void* dst, const void* src) { asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" ::"r"(su(dst)), "l"(src) : "memory"); }
__device__ __forceinline__ void quad_transpose(u32 (&w)[4], int q) {
#pragma unroll
    for (int x = 2; x >= 1; x >>= 1)
#pragma unroll
        for (int a = 0; a < 4; ++a) {
            if (a & x) continue;
            const bool hi = (q & x) != 0;
            const u32 got = __shfl_xor_sync(0xffffffffu, hi ? w[a] : w[a | x], x);
            if (hi) w[a] = got; else w[a | x] = got;
        }
}

constexpr int BIAS = 0x4B400000;
__device__ __forceinline__ float product(int biased) { return __int_as_float(biased) - 12582912.0f; }

#ifndef PROBE_ROWS
#define PROBE_ROWS 256
#endif
constexpr int BM = 128, BN = PROBE_ROWS, WM = 2, WN = 4, WARPS = WM * WN, NT = WARPS * 32;
constexpr int MI = BM / WM / 16, NJ = BN / WN / 16;
constexpr int ACT = BM * 64 + BM * 8, WGT = BN * 64, SCALE = WARPS * NJ * 16 * 4;

__host__ __device__ constexpr u32 factor_place(u32 r) { return 2 * (r % 8) + r / 8; }
__host__ __device__ constexpr u64 tile_codes(u64 tile, u64 kblock, u64 stride) { return tile * 16 * stride + kblock * 1024; }
__host__ __device__ constexpr u64 tile_factors(u64 tile, u64 K, u64 super, u64 stride) { return tile * 16 * stride + 16 * K + super * 256; }

struct Args {
    const u8* act;       // [M / 128][K / 64][ACT]
    const u8* wc;
    const u8* w;         // rows of `stride`: codes K, then f16 scales K / 32
    u64 stride;
    unsigned short* out; // [M][N]
    int M, K, N, bands, columns, tiles, copies;
};

// FOLD: 32 or 64 codes an FP32 fold
template <int ST, int FOLD, int LAG>
__global__ void __launch_bounds__(NT, 1) proto(const __grid_constant__ Args p) {
    constexpr int STAGE = ACT + WGT + (FOLD > 3000 ? 0 : SCALE);
    constexpr bool COPIES = FOLD == 1010 || FOLD > 4000;
    constexpr bool LANES = !COPIES && (FOLD == 1009 || FOLD > 3000);
    extern __shared__ __align__(1024) u8 raw[];
    u64* full = reinterpret_cast<u64*>(raw + ST * STAGE);
    u64* empty = full + ST;
    u64* landed = empty + ST;
    u8* supers = raw + ST * STAGE + (2 * ST + 2) * 8;
    const int kblocks = p.K / 64;
    if (threadIdx.x == 0) {
#pragma unroll
        for (int s = 0; s < ST; ++s) { mb_init(full + s, COPIES ? NT + 1 : 1); mb_init(empty + s, WARPS); }
        mb_init(landed, NT); mb_init(landed + 1, NT);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();
    // stage n of the block's run of tiles, issued by one thread
    auto issue = [&](int n) {
        const int tile = blockIdx.x + n / kblocks * gridDim.x, kb = n % kblocks;
        if (tile >= p.tiles) return;
        const int column = tile / p.bands, band = tile % p.bands, st = n % ST;
        u8* base = raw + st * STAGE;
        if (n >= ST) mb_wait(empty + st, 1u ^ ((n / ST) & 1u));
        if constexpr (COPIES) {
            const u8* from = p.w + tile_codes((u64) column * (BN / 16), kb, p.stride);
#pragma unroll
            for (int i = 0; i < WGT / 16 / NT; ++i) {
                const int c = threadIdx.x + i * NT;
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(su(base + ACT + c * 16)), "l"(from + (u64) (c / 64) * 16 * p.stride + (c % 64) * 16) : "memory");
            }
            asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" ::"r"(su(full + st)) : "memory");
            if (threadIdx.x == 0) { mb_expect(full + st, ACT); bulk(base, p.act + ((u64) band * kblocks + kb) * ACT, ACT, full + st); }
            return;
        }
        if constexpr (LANES) {
            const u32 l = threadIdx.x;
            if (l == 16) { mb_expect(full + st, ACT + WGT); }
            __syncwarp();
            if (l < 16) bulk(base + ACT + l * 1024, p.w + tile_codes((u64) column * (BN / 16) + l, kb, p.stride), 1024, full + st);
            if (l == 16) bulk(base, p.act + ((u64) band * kblocks + kb) * ACT, ACT, full + st);
            return;
        }
        mb_expect(full + st, ACT + WGT + (FOLD > 2000 && FOLD < 3000 ? BN * 4 : 0));
        bulk(base, p.act + ((u64) band * kblocks + kb) * ACT, ACT, full + st);
        const u8* from = p.w + tile_codes((u64) column * (BN / 16), kb, p.stride);
        if (FOLD > 2000 && FOLD < 3000) bulk(base + ACT, p.wc + ((u64) column * kblocks + kb) * (WGT + BN * 4), WGT + BN * 4, full + st);
        else if (FOLD == 1008) for (int t = 0; t < BN / 16; ++t) bulk(base + ACT + t * 1024, p.w + ((u64) column * kblocks + kb) * WGT + t * 1024, 1024, full + st);
        else if (FOLD == 1005 || FOLD == 1007) bulk(base + ACT, p.w + ((u64) column * kblocks + kb) * WGT, WGT, full + st);
        else for (int t = 0; t < BN / 16; ++t) bulk(base + ACT + t * 1024, from + (u64) t * 16 * p.stride, 1024, full + st);
    };
    if (threadIdx.x < (COPIES ? NT : LANES ? 32 : 1))
        for (int s = 0; s < ST - LAG; ++s) issue(s);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, wm = warp / WN, wn = warp % WN;
    const int g = lane >> 2, t = lane & 3;
    int n = 0, sb = 0;
    for (int tile = blockIdx.x; tile < p.tiles; tile += gridDim.x) {
        const int column = tile / p.bands, band = tile % p.bands;
        const int row0 = column * BN + wn * NJ * 16;
        // this warp's NJ * 16 rows' scale pairs of a k-block, two copies a lane
        auto load_scales = [&](int kb, int slot) {
            u8* dst = raw + slot * STAGE + ACT + WGT + warp * (NJ * 16 * 4);
#pragma unroll
            for (int i = 0; i < NJ * 16 / 32; ++i) {
                const int r = lane + 32 * i;
                if (FOLD < 1004 && kb < kblocks) cp4(dst + r * 4, p.w + tile_factors((row0 + r) / 16, p.K, kb / 4, p.stride) + factor_place((row0 + r) % 16) * 16 + kb % 4 * 4);
            }
            asm volatile("cp.async.commit_group;" ::: "memory");
        };
#pragma unroll
        for (int s = 0; s < ST - 1; ++s) load_scales(s, (n + s) % ST);
        const int slot = tid % 16, super_row = tid / 16 * 16 + slot / 2 + 8 * (slot % 2);
        auto load_supers = [&](int super) {
            if (super * 4 < kblocks && tid < BN)
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(su(supers + (sb & 1) * 4096 + super_row * 16)), "l"(p.w + tile_factors((u64) column * (BN / 16) + tid / 16, p.K, super, p.stride) + slot * 16) : "memory");
            asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" ::"r"(su(landed + (sb & 1))) : "memory");
            ++sb;
        };
        if constexpr (FOLD > 3000) if (n == 0) load_supers(0);
        float acc[MI][NJ][2][4] = {};
        int iacc[MI][NJ][2][4] = {};
        for (int kb = 0; kb < kblocks; ++kb, ++n) {
            const int st = n % ST;
            const u8* base = raw + st * STAGE;
            asm volatile("cp.async.wait_group %0;" ::"n"(ST - 2) : "memory");
            mb_wait(full + st, (n / ST) & 1u);
            __syncwarp();
            if constexpr (FOLD > 3000) if (kb % 4 == 0) { const int b = n / 4; mb_wait(landed + (b & 1), (b >> 1) & 1u); }
            const u8* as = base + wm * (MI * 16 * 64);
            const float2* xs = reinterpret_cast<const float2*>(base + BM * 64) + wm * MI * 16;
            const u8* ws = base + ACT + wn * NJ * 1024;
            const u32* ks = reinterpret_cast<const u32*>(base + ACT + WGT + (FOLD > 2000 ? wn : warp) * (NJ * 16 * 4));
            uint2 kraw[NJ][2];
#pragma unroll
            for (int j = 0; j < NJ; ++j)
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    if constexpr (FOLD > 3000) {
                        const u32* sp = reinterpret_cast<const u32*>(supers + (n / 4 & 1) * 4096 + (wn * NJ * 16 + j * 16 + h * 8 + 2 * t) * 16) + kb % 4;
                        kraw[j][h] = make_uint2(sp[0], sp[4]);
                    } else kraw[j][h] = *reinterpret_cast<const uint2*>(ks + j * 16 + h * 8 + 2 * t);
                }
            if constexpr (FOLD == 1005 || FOLD == 1008 || FOLD == 1009 || FOLD == 1010) {
            } else if constexpr (FOLD == 1007) {
#pragma unroll
                for (int half = 0; half < 2; ++half) {
                    u32 r[NJ][4];
#pragma unroll
                    for (int j = 0; j < NJ; ++j) {
                        const uint4 q = *reinterpret_cast<const uint4*>(ws + j * 1024 + lane * 32 + half * 16);
                        r[j][0] = prmt(q.x, q.y, 0x6240u); r[j][1] = prmt(q.x, q.y, 0x7351u);
                        r[j][2] = prmt(q.z, q.w, 0x6240u); r[j][3] = prmt(q.z, q.w, 0x7351u);
                    }
#pragma unroll
                    for (int mi = 0; mi < MI; ++mi) {
                        const uint4 a = *reinterpret_cast<const uint4*>(as + mi * 1024 + lane * 32 + half * 16);
#pragma unroll
                        for (int j = 0; j < NJ; ++j)
#pragma unroll
                            for (int h = 0; h < 2; ++h) mma_s8(*reinterpret_cast<int (*)[4]>(&iacc[mi][j][h]), a, r[j][h], r[j][h + 2]);
                    }
                }
            } else if constexpr (FOLD % 1000 == 32) {
#pragma unroll
                for (int half = 0; half < 2; ++half) {
                    u32 r[NJ][4];
                    float k[NJ][2][2];
#pragma unroll
                    for (int j = 0; j < NJ; ++j) {
                        const uint4 q = *reinterpret_cast<const uint4*>(ws + j * 1024 + lane * 32 + half * 16);
                        r[j][0] = prmt(q.x, q.y, 0x6240u); r[j][1] = prmt(q.x, q.y, 0x7351u);
                        r[j][2] = prmt(q.z, q.w, 0x6240u); r[j][3] = prmt(q.z, q.w, 0x7351u);
#pragma unroll
                        for (int h = 0; h < 2; ++h) {
                            k[j][h][0] = f16f((unsigned short) (half ? kraw[j][h].x >> 16 : kraw[j][h].x));
                            k[j][h][1] = f16f((unsigned short) (half ? kraw[j][h].y >> 16 : kraw[j][h].y));
                        }
                    }
#pragma unroll
                    for (int mi = 0; mi < MI; ++mi) {
                        const uint4 a = *reinterpret_cast<const uint4*>(as + mi * 1024 + lane * 32 + half * 16);
                        const float x[2] = {reinterpret_cast<const float*>(xs + mi * 16 + g)[half], reinterpret_cast<const float*>(xs + mi * 16 + g + 8)[half]};
                        int c[NJ][2][4];
#pragma unroll
                        for (int j = 0; j < NJ; ++j)
#pragma unroll
                            for (int h = 0; h < 2; ++h) { c[j][h][0] = c[j][h][1] = c[j][h][2] = c[j][h][3] = BIAS; mma_s8(c[j][h], a, r[j][h], r[j][h + 2]); }
#pragma unroll
                        for (int j = 0; j < NJ; ++j)
#pragma unroll
                            for (int h = 0; h < 2; ++h)
#pragma unroll
                                for (int e = 0; e < 4; ++e)
                                    acc[mi][j][h][e] = fma_rn(k[j][h][e & 1], x[e >> 1] * product(c[j][h][e]), acc[mi][j][h][e]);
                    }
                }
            } else {
                u32 r[NJ][2][4];
                float k[NJ][2][2];
#pragma unroll
                for (int j = 0; j < NJ; ++j) {
#pragma unroll
                    for (int half = 0; half < 2; ++half) {
                        const uint4 q = *reinterpret_cast<const uint4*>(ws + j * 1024 + lane * 32 + half * 16);
                        r[j][half][0] = prmt(q.x, q.y, 0x6240u); r[j][half][1] = prmt(q.x, q.y, 0x7351u);
                        r[j][half][2] = prmt(q.z, q.w, 0x6240u); r[j][half][3] = prmt(q.z, q.w, 0x7351u);
                    }
#pragma unroll
                    for (int h = 0; h < 2; ++h) { k[j][h][0] = f16f((unsigned short) kraw[j][h].x); k[j][h][1] = f16f((unsigned short) kraw[j][h].y); }
                }
#pragma unroll
                for (int mi = 0; mi < MI; ++mi) {
                    const uint4 a0 = *reinterpret_cast<const uint4*>(as + mi * 1024 + lane * 32);
                    const uint4 a1 = *reinterpret_cast<const uint4*>(as + mi * 1024 + lane * 32 + 16);
                    const float x[2] = {xs[mi * 16 + g].x, xs[mi * 16 + g + 8].x};
                    int c[NJ][2][4];
#pragma unroll
                    for (int j = 0; j < NJ; ++j)
#pragma unroll
                        for (int h = 0; h < 2; ++h) { c[j][h][0] = c[j][h][1] = c[j][h][2] = c[j][h][3] = BIAS; mma_s8(c[j][h], a0, r[j][0][h], r[j][0][h + 2]); }
#pragma unroll
                    for (int j = 0; j < NJ; ++j)
#pragma unroll
                        for (int h = 0; h < 2; ++h) mma_s8(c[j][h], a1, r[j][1][h], r[j][1][h + 2]);
#pragma unroll
                    for (int j = 0; j < NJ; ++j)
#pragma unroll
                        for (int h = 0; h < 2; ++h)
#pragma unroll
                            for (int e = 0; e < 4; ++e)
                                acc[mi][j][h][e] = fma_rn(k[j][h][e & 1], x[e >> 1] * product(c[j][h][e]), acc[mi][j][h][e]);
                }
            }
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            __syncwarp();
            if (lane == 0) mb_arrive(empty + st);
            if (tid < (COPIES ? NT : LANES ? 32 : 1)) issue(n + ST - LAG);
            if constexpr (FOLD > 3000) {
                if (kb % 4 == 3) {
                    if (kb + 1 < kblocks) load_supers(kb / 4 + 1);
                    else {
                        const int next = tile + gridDim.x;
                        if (next < p.tiles && tid < BN) asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(su(supers + (sb & 1) * 4096 + super_row * 16)), "l"(p.w + tile_factors((u64) (next / p.bands) * (BN / 16) + tid / 16, p.K, 0, p.stride) + slot * 16) : "memory");
                        asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" ::"r"(su(landed + (sb & 1))) : "memory");
                        ++sb;
                    }
                }
            }
            load_scales(kb + ST - 1, (n + ST - 1) % ST);
        }
        asm volatile("cp.async.wait_all;" ::: "memory");
        if constexpr (FOLD == 1007)
#pragma unroll
            for (int mi = 0; mi < MI; ++mi)
#pragma unroll
                for (int j = 0; j < NJ; ++j)
#pragma unroll
                    for (int h = 0; h < 2; ++h)
#pragma unroll
                        for (int e = 0; e < 4; ++e) acc[mi][j][h][e] = (float) iacc[mi][j][h][e];
#pragma unroll
        for (int mi = 0; mi < MI; ++mi)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int m = band * BM + (wm * MI + mi) * 16 + h * 8 + g;
#pragma unroll
                for (int j = 0; j < NJ; j += 2) {
                    u32 v[4];
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const __nv_bfloat162 b = __floats2bfloat162_rn(acc[mi][j + i / 2][i & 1][2 * h], acc[mi][j + i / 2][i & 1][2 * h + 1]);
                        v[i] = *reinterpret_cast<const u32*>(&b);
                    }
                    quad_transpose(v, t);
                    const int r = row0 + j * 16 + t * 8;
                    if (m < p.M && r < p.N) *reinterpret_cast<uint4*>(p.out + (u64) m * p.N + r) = make_uint4(v[0], v[1], v[2], v[3]);
                }
            }
    }
}

struct RowArgs {
    const u8* codes;
    const float* scales;
    const u8* w;
    const u8* wc;
    u64 stride;
    unsigned short* out;
    int K, N;
};

template <int GROUP_WARPS, int TILES, bool BLOCKS>
__global__ void row(const __grid_constant__ RowArgs p) {
    extern __shared__ __align__(16) u8 raw[];
    u32* codes = reinterpret_cast<u32*>(raw);
    float* xs = reinterpret_cast<float*>(raw + p.K);
    for (int i = threadIdx.x; i < p.K / 4; i += GROUP_WARPS * 32) codes[i] = reinterpret_cast<const u32*>(p.codes)[i];
    for (int i = threadIdx.x; i < p.K / 32; i += GROUP_WARPS * 32) xs[i] = p.scales[i];
    __syncthreads();
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3, kblocks = p.K / 64;
    const int tile0 = (blockIdx.x * GROUP_WARPS + warp) * TILES;
    if (tile0 * 16 >= p.N) return;
    auto chunk = [&](int j, int kb) -> const u8* {
        const int tile = tile0 + j;
        if constexpr (BLOCKS) return p.wc + ((u64) (tile / (BN / 16)) * kblocks + kb) * (WGT + BN * 4) + tile % (BN / 16) * 1024;
        return p.w + tile_codes(tile, kb, p.stride);
    };
    uint4 next[TILES][2], super[TILES][2];
    u32 pair[TILES][2];
    auto fetch = [&](int kb) {
#pragma unroll
        for (int j = 0; j < TILES; ++j) {
            const u8* from = chunk(j, kb);
            next[j][0] = reinterpret_cast<const uint4*>(from)[2 * lane];
            next[j][1] = reinterpret_cast<const uint4*>(from)[2 * lane + 1];
            if (t) continue;
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int tile = tile0 + j, r = g + 8 * h;
                if constexpr (BLOCKS) pair[j][h] = reinterpret_cast<const u32*>(from + (BN / 16 - tile % (BN / 16)) * 1024)[tile % (BN / 16) * 16 + r];
                else {
                    if (kb % 4 == 0) super[j][h] = *reinterpret_cast<const uint4*>(p.w + tile_factors(tile, p.K, kb / 4, p.stride) + factor_place(r) * 16);
                    pair[j][h] = reinterpret_cast<const u32*>(&super[j][h])[kb % 4];
                }
            }
        }
    };
    float acc[TILES][2] = {};
    fetch(0);
    for (int kb = 0; kb < kblocks; ++kb) {
        uint4 q[TILES][2];
        u32 k[TILES][2];
#pragma unroll
        for (int j = 0; j < TILES; ++j)
#pragma unroll
            for (int h = 0; h < 2; ++h) { q[j][h] = next[j][h]; k[j][h] = pair[j][h]; }
        if (kb + 1 < kblocks) fetch(kb + 1);
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const u32 b0 = g ? 0 : codes[kb * 16 + half * 8 + t], b1 = g ? 0 : codes[kb * 16 + half * 8 + 4 + t];
            const float x = xs[kb * 2 + half];
#pragma unroll
            for (int j = 0; j < TILES; ++j) {
                const uint4 v = q[j][half];
                const uint4 a = make_uint4(prmt(v.x, v.y, 0x6240u), prmt(v.x, v.y, 0x7351u), prmt(v.z, v.w, 0x6240u), prmt(v.z, v.w, 0x7351u));
                int c[4] = {BIAS, BIAS, BIAS, BIAS};
                mma_s8(c, a, b0, b1);
                if (t) continue;
#pragma unroll
                for (int h = 0; h < 2; ++h)
                    acc[j][h] = fma_rn(f16f((unsigned short) (half ? k[j][h] >> 16 : k[j][h])), x * product(c[2 * h]), acc[j][h]);
            }
        }
    }
    if (t) return;
#pragma unroll
    for (int j = 0; j < TILES; ++j)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const __nv_bfloat16 b = __float2bfloat16_rn(acc[j][h]);
            p.out[(tile0 + j) * 16 + g + 8 * h] = *reinterpret_cast<const unsigned short*>(&b);
        }
}

static const char* mode_name(int fold) {
    switch (fold) {
    case 1005: return "256-row blocks, load only";
    case 1007: return "256-row blocks, int32 sum";
    case 2032: return "256-row blocks, fold 32";
    case 2064: return "256-row blocks, fold 64";
    case 1010: return "mma16, cp.async, load only";
    case 4032: return "mma16, cp.async, fold 32";
    case 4064: return "mma16, cp.async, fold 64";
    default: return "other";
    }
}

struct Times { double cached, streamed; };

template <class Call> Times timed(const Call& call, int copies, int repeats) {
    cudaEvent_t s, e; CK(cudaEventCreate(&s)); CK(cudaEventCreate(&e));
    double best[2] = {1e30, 1e30};
    for (int rotated = 0; rotated < 2; ++rotated) {
        for (int c = 0; c < copies; ++c) call(rotated ? c : 0);
        CK(cudaDeviceSynchronize());
        for (int set = 0; set < 5; ++set) {
            CK(cudaEventRecord(s)); for (int r = 0; r < repeats; ++r) call(rotated ? r % copies : 0); CK(cudaEventRecord(e)); CK(cudaEventSynchronize(e));
            float ms; CK(cudaEventElapsedTime(&ms, s, e)); best[rotated] = std::min(best[rotated], 1e3 * ms / repeats);
        }
    }
    CK(cudaEventDestroy(s)); CK(cudaEventDestroy(e));
    return {best[0], best[1]};
}

static float bf(unsigned short v) { u32 u = (u32) v << 16; float f; std::memcpy(&f, &u, 4); return f; }

template <int ST, int FOLD, int LAG> void run(const char* name, const Args& p, const std::vector<int8_t>& a, const std::vector<float>& x, const std::vector<int8_t>& w, const std::vector<unsigned short>& k, const std::vector<float>& kf, int sms) {
    constexpr int SMEM = ST * (ACT + WGT + (FOLD > 3000 ? 0 : SCALE)) + (2 * ST + 2) * 8 + (FOLD > 3000 ? 8192 : 0);
    CK(cudaFuncSetAttribute(proto<ST, FOLD, LAG>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM));
    int regs, spill;
    cudaFuncAttributes at; CK(cudaFuncGetAttributes(&at, proto<ST, FOLD, LAG>)); regs = at.numRegs; spill = (int) at.localSizeBytes;
    const int grid = std::min(p.tiles, sms);
    cudaEvent_t s, e; CK(cudaEventCreate(&s)); CK(cudaEventCreate(&e));
    auto call = [&](int copy) {
        Args at = p;
        at.w += (u64) copy * p.N * p.stride;
        at.wc += (u64) copy * p.N * p.stride;
        proto<ST, FOLD, LAG><<<grid, NT, SMEM>>>(at);
        CK(cudaGetLastError());
    };
    const Times best = timed(call, p.copies, 20);
    std::vector<unsigned short> out((size_t) p.M * p.N);
    CK(cudaMemcpy(out.data(), p.out, out.size() * 2, cudaMemcpyDeviceToHost));
    std::mt19937 rng(3); double worst = 0;
    for (int i = 0; i < 400; ++i) {
        const int m = rng() % p.M, n = rng() % p.N;
        double ref = 0, mag = 0;
        const int G = FOLD > 2000 ? FOLD % 1000 : FOLD > 1000 ? 32 : FOLD;
        for (int b = 0; b < p.K / G; ++b) {
            int sum = 0;
            for (int c = 0; c < G; ++c) sum += (int) a[(size_t) m * p.K + b * G + c] * w[(size_t) n * p.K + b * G + c];
            const double v = (double) sum * x[(size_t) m * (p.K / 32) + b * (G / 32)] * kf[(size_t) n * (p.K / 32) + b * (G / 32)];
            ref += v; mag += std::fabs(v);
        }
        worst = std::max(worst, std::fabs(bf(out[(size_t) m * p.N + n]) - ref) / mag);
    }
    std::printf("| %s | GEMM 512 rows | %s | stages %d-%d | %d regs, stack %d | cached %.1f us | streamed %.1f us | error %.1e |\n", name, mode_name(FOLD), ST, LAG, regs, spill, best.cached, best.streamed, worst);
}

template <int GROUP_WARPS, int TILES, bool BLOCKS> void run_row(const char* name, const RowArgs& p, int copies, const std::vector<int8_t>& a, const std::vector<float>& x, const std::vector<int8_t>& w, const std::vector<float>& kf) {
    const int smem = p.K + p.K / 8, grid = p.N / (GROUP_WARPS * TILES * 16);
    CK(cudaFuncSetAttribute(row<GROUP_WARPS, TILES, BLOCKS>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    auto call = [&](int copy) {
        RowArgs at = p;
        at.w += (u64) copy * p.N * p.stride;
        at.wc += (u64) copy * p.N * p.stride;
        row<GROUP_WARPS, TILES, BLOCKS><<<grid, GROUP_WARPS * 32, smem>>>(at);
        CK(cudaGetLastError());
    };
    const Times best = timed(call, copies, 60);
    std::vector<unsigned short> out(p.N);
    CK(cudaMemcpy(out.data(), p.out, out.size() * 2, cudaMemcpyDeviceToHost));
    double worst = 0;
    for (int n = 0; n < p.N; n += 7) {
        double ref = 0, mag = 0;
        for (int b = 0; b < p.K / 32; ++b) {
            int sum = 0;
            for (int c = 0; c < 32; ++c) sum += (int) a[b * 32 + c] * w[(size_t) n * p.K + b * 32 + c];
            const double v = (double) sum * x[b] * kf[(size_t) n * (p.K / 32) + b];
            ref += v; mag += std::fabs(v);
        }
        worst = std::max(worst, std::fabs(bf(out[n]) - ref) / mag);
    }
    std::printf("| %s | GEMV 1 row | %s | %d warps x %d tiles | cached %.1f us | streamed %.1f us | error %.1e |\n", name, BLOCKS ? "256-row blocks" : "mma16", GROUP_WARPS, TILES, best.cached, best.streamed, worst);
}

int main() {
    int sms = 0; CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
    int smem = 0; CK(cudaDeviceGetAttribute(&smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, 0));
    std::printf("%d SMs, %d B of shared memory a block\n", sms, smem);
    const int M = 512;
    for (const auto& [K, N, name] : {std::tuple<int, int, const char*>{2048, 12288, "gated_delta"}, {4096, 2048, "output"}}) {
        std::mt19937 rng(7);
        std::vector<int8_t> a((size_t) M * K), w((size_t) N * K);
        for (auto* v : {&a, &w}) for (size_t i = 0; i < v->size(); i += 4) { u32 r = rng(); for (int b = 0; b < 4; ++b) { int8_t c = (int8_t) (r >> 8 * b); (*v)[i + b] = c == -128 ? -127 : c; } }
        std::vector<float> x((size_t) M * K / 32), kf((size_t) N * K / 32); std::vector<unsigned short> k(kf.size());
        for (auto& v : x) v = 0.01f + 0.001f * (rng() % 100);
        // powers of two times small mantissas: exact in f16
        for (size_t i = 0; i < k.size(); ++i) { const int m = rng() % 1024, ex = 5 + rng() % 2; k[i] = (unsigned short) (ex << 10 | m); kf[i] = std::ldexp(1.0f + m / 1024.0f, ex - 15); }
        const u64 stride = K + K / 16;
        std::vector<u8> wi((size_t) N * stride), ai((size_t) M / 128 * (K / 64) * ACT);
        for (int row = 0; row < N; row += 16)
            for (int kb = 0; kb < K / 64; ++kb) {
                u8* chunk = &wi[tile_codes(row / 16, kb, stride)];
                for (int l = 0; l < 32; ++l) for (int s = 0; s < 4; ++s) {
                    const int g = l / 4, t = l % 4; u8* d = chunk + l * 32 + s * 8;
                    // virtual k of the four codes of rows g and g + 8: half s / 2, k 4t + 16 (s % 2) ..
                    const int k0 = kb * 64 + (s / 2) * 32 + (s % 2) * 16 + 4 * t;
                    const int8_t* rg = &w[(size_t) (row + g) * K + k0]; const int8_t* rh = &w[(size_t) (row + g + 8) * K + k0];
                    d[0] = rg[0]; d[4] = rg[1]; d[2] = rg[2]; d[6] = rg[3]; d[1] = rh[0]; d[5] = rh[1]; d[3] = rh[2]; d[7] = rh[3];
                }
            }
        for (int row = 0; row < N; ++row)
            for (int super = 0; super < K / 256; ++super)
                std::memcpy(&wi[tile_factors(row / 16, K, super, stride) + factor_place(row % 16) * 16], &k[(size_t) row * (K / 32) + super * 8], 16);
        for (int band = 0; band < M / 128; ++band) for (int kb = 0; kb < K / 64; ++kb) {
            u8* block = &ai[((size_t) band * (K / 64) + kb) * ACT];
            for (int mt = 0; mt < 8; ++mt) for (int l = 0; l < 32; ++l) for (int h = 0; h < 2; ++h) {
                const int g = l / 4, t = l % 4; u8* d = block + mt * 1024 + l * 32 + h * 16;
                for (int i = 0; i < 4; ++i) std::memcpy(d + i * 4, &a[(size_t) (band * 128 + mt * 16 + g + 8 * (i % 2)) * K + kb * 64 + h * 32 + (i / 2) * 16 + 4 * t], 4);
            }
            for (int r = 0; r < 128; ++r) std::memcpy(block + 8192 + r * 8, &x[(size_t) (band * 128 + r) * (K / 32) + kb * 2], 8);
        }
        std::vector<u8> wc((size_t) N * (K / 64) * 68);
        for (int c = 0; c < N / BN; ++c) for (int kb = 0; kb < K / 64; ++kb) {
            u8* block = &wc[((size_t) c * (K / 64) + kb) * (WGT + BN * 4)];
            for (int j = 0; j < BN / 16; ++j) std::memcpy(block + j * 1024, &wi[tile_codes((u64) c * (BN / 16) + j, kb, stride)], 1024);
            for (int r = 0; r < BN; ++r) std::memcpy(block + WGT + r * 4, &k[(size_t) (c * BN + r) * (K / 32) + kb * 2], 4);
        }
        Args p{}; void *da, *dw, *o, *dc;
        p.copies = (int) (((size_t) 96 << 20) / wi.size()) + 1;
        CK(cudaMalloc(&dc, wc.size() * p.copies)); p.wc = (const u8*) dc;
        CK(cudaMalloc(&da, ai.size())); CK(cudaMalloc(&dw, wi.size() * p.copies)); CK(cudaMalloc(&o, (size_t) M * N * 2));
        CK(cudaMemcpy(da, ai.data(), ai.size(), cudaMemcpyHostToDevice));
        for (int c = 0; c < p.copies; ++c) {
            CK(cudaMemcpy((u8*) dc + c * wc.size(), wc.data(), wc.size(), cudaMemcpyHostToDevice));
            CK(cudaMemcpy((u8*) dw + c * wi.size(), wi.data(), wi.size(), cudaMemcpyHostToDevice));
        }
        p.act = (const u8*) da; p.w = (const u8*) dw; p.stride = stride; p.out = (unsigned short*) o; p.M = M; p.K = K; p.N = N;
        p.bands = (M + BM - 1) / BM; p.columns = (N + BN - 1) / BN; p.tiles = p.bands * p.columns;
        void *dr, *dx;
        CK(cudaMalloc(&dr, K)); CK(cudaMemcpy(dr, a.data(), K, cudaMemcpyHostToDevice));
        CK(cudaMalloc(&dx, K / 8)); CK(cudaMemcpy(dx, x.data(), K / 8, cudaMemcpyHostToDevice));
        const RowArgs r{(const u8*) dr, (const float*) dx, p.w, p.wc, stride, p.out, K, N};
        for (int pass = 0; pass < 2; ++pass) {
            run_row<8, 1, false>(name, r, p.copies, a, x, w, kf); run_row<8, 1, true>(name, r, p.copies, a, x, w, kf);
            run_row<4, 2, false>(name, r, p.copies, a, x, w, kf); run_row<4, 2, true>(name, r, p.copies, a, x, w, kf);
            run_row<8, 2, false>(name, r, p.copies, a, x, w, kf); run_row<8, 2, true>(name, r, p.copies, a, x, w, kf);
        }
        CK(cudaFree(dr)); CK(cudaFree(dx));
        run<3, 1005, 0>(name, p, a, x, w, k, kf, sms);
        run<3, 1007, 0>(name, p, a, x, w, k, kf, sms);
        run<3, 2032, 0>(name, p, a, x, w, k, kf, sms);
        run<3, 2064, 0>(name, p, a, x, w, k, kf, sms);
#if PROBE_ROWS == 256
        run<3, 1010, 0>(name, p, a, x, w, k, kf, sms);
        run<3, 1010, 1>(name, p, a, x, w, k, kf, sms);
        run<2, 1010, 0>(name, p, a, x, w, k, kf, sms);
        run<3, 4032, 0>(name, p, a, x, w, k, kf, sms);
        run<3, 4032, 1>(name, p, a, x, w, k, kf, sms);
        run<3, 4064, 1>(name, p, a, x, w, k, kf, sms);
#else
        run<2, 4032, 0>(name, p, a, x, w, k, kf, sms);
        run<3, 4032, 0>(name, p, a, x, w, k, kf, sms);
        run<4, 4032, 0>(name, p, a, x, w, k, kf, sms);
        run<4, 4064, 0>(name, p, a, x, w, k, kf, sms);
        run<2, 2032, 0>(name, p, a, x, w, k, kf, sms);
        run<4, 1005, 0>(name, p, a, x, w, k, kf, sms);
        run<4, 2032, 0>(name, p, a, x, w, k, kf, sms);
        run<4, 2064, 0>(name, p, a, x, w, k, kf, sms);
#endif
        CK(cudaFree(dc)); CK(cudaFree(da)); CK(cudaFree(dw)); CK(cudaFree(o));
    }
    return 0;
}
