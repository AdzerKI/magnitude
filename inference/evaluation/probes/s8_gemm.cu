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
__device__ __forceinline__ uint4 ldmatrix(const void* p) {
    uint4 v;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(su(p)));
    return v;
}
__device__ __forceinline__ void mb_init(u64* b, u32 n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(su(b)), "r"(n) : "memory"); }
__device__ __forceinline__ void mb_wait(u64* b, u32 phase) {
    asm volatile("{\n.reg .pred d;\nw_%=:\nmbarrier.try_wait.parity.shared::cta.b64 d, [%0], %1, %2;\n@d bra e_%=;\nbra w_%=;\ne_%=:\n}\n"
                 ::"r"(su(b)), "r"(phase), "r"(0x989680u) : "memory");
}
__device__ __forceinline__ void mb_arrive(u64* b) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(su(b)) : "memory"); }
__device__ __forceinline__ void mb_expect(u64* b, u32 bytes) { asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(su(b)), "r"(bytes) : "memory"); }
__device__ __forceinline__ void mb_copied(u64* b) { asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" ::"r"(su(b)) : "memory"); }
__device__ __forceinline__ void bulk(void* dst, const void* src, u32 bytes, u64* bar) {
    asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                 ::"r"(su(dst)), "l"(src), "r"(bytes), "r"(su(bar)) : "memory");
}
__device__ __forceinline__ void cp8(void* dst, const void* src) { asm volatile("cp.async.ca.shared.global [%0], [%1], 8;" ::"r"(su(dst)), "l"(src) : "memory"); }
__device__ __forceinline__ void cp16(void* dst, const void* src) { asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(su(dst)), "l"(src) : "memory"); }
__device__ __forceinline__ void cp4_zfill(void* dst, const void* src, u32 bytes) { asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;" ::"r"(su(dst)), "l"(src), "r"(bytes) : "memory"); }
__device__ __forceinline__ void cp8_zfill(void* dst, const void* src, u32 bytes) { asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;" ::"r"(su(dst)), "l"(src), "r"(bytes) : "memory"); }
__device__ __forceinline__ void cp16_zfill(void* dst, const void* src, u32 bytes) { asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(su(dst)), "l"(src), "r"(bytes) : "memory"); }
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
#ifdef PROBE_FUSED
__device__ __forceinline__ float scaled(float x, int biased) { return fma_rn(x, __int_as_float(biased), x * -12582912.0f); }
#else
__device__ __forceinline__ float scaled(float x, int biased) { return x * product(biased); }
#endif

#ifndef PROBE_ROWS
#define PROBE_ROWS 128
#endif
#ifndef PROBE_WM
#define PROBE_WM 2
#endif
#ifndef PROBE_PITCH
#define PROBE_PITCH 64
#endif
#ifndef PROBE_AREA
#define PROBE_AREA 0
#endif
#ifndef PROBE_WORDS
#define PROBE_WORDS 0
#endif
#ifndef PROBE_CHECKED
#define PROBE_CHECKED 0
#endif
#ifndef PROBE_STAGED_OUT
#define PROBE_STAGED_OUT 0
#endif
constexpr int BM = 128, BN = PROBE_ROWS, WM = PROBE_WM, WN = 8 / WM, WARPS = WM * WN, NT = WARPS * 32, PITCH = PROBE_PITCH;
constexpr int MI = BM / WM / 16, NJ = BN / WN / 16;
constexpr bool AREA = PROBE_AREA, WORDS = PROBE_WORDS, CHECKED = PROBE_CHECKED, STAGED_OUT = PROBE_STAGED_OUT;
static_assert(NJ % 2 == 0 || STAGED_OUT, "a warp of one weight tile publishes through shared memory");
constexpr int ACT = BM * 64 + BM * 8, WGT = BN * 64, PACK = WGT + BN * 4, SUPERS = NT * 16;

enum Weights { GROUPED, MMA16 };
enum Acts { BULK, BLOCK, ROWS };
enum Sync { BARRIERS, GROUPS };
enum Fold { LOAD = 0, ROWSUM = 1, FOLD32 = 32, FOLD64 = 64, FOLD128 = 128, FOLD256 = 256 };

__host__ __device__ constexpr int act_bytes(Acts a) { return a == ROWS ? BM * PITCH + BM * 8 : ACT; }
__host__ __device__ constexpr int stage_bytes(Weights w, Acts a) { return act_bytes(a) + (w == MMA16 ? WGT : PACK); }
constexpr int shared_bytes(int stages, Weights w, Acts a) {
    return stages * stage_bytes(w, a) + (2 * stages + 2) * 8 + (w == MMA16 ? 2 * SUPERS : 0) + (AREA ? BN * 8 : 0);
}

__host__ __device__ constexpr u32 factor_place(u32 r) { return 2 * (r % 8) + r / 8; }
__host__ __device__ constexpr u64 tile_codes(u64 tile, u64 kblock, u64 stride) { return tile * 16 * stride + kblock * 1024; }
__host__ __device__ constexpr u64 tile_factors(u64 tile, u64 K, u64 super, u64 stride) { return tile * 16 * stride + 16 * K + super * 256; }

struct Args {
    const u8* act;       // [M / 128][K / 64][ACT]
    const u8* codes;     // [M][K]
    const float* scales; // [M][K / 32]
    const u8* wc;        // [N / BN][K / 64][PACK]
    const u8* w;         // rows of `stride`: codes K, then f16 scales K / 32
    u64 stride;
    unsigned short* out; // [M][N]
    int M, K, N, bands, columns, tiles, copies;
};

template <int ST, Weights W, Acts A, Sync S, Fold F, int RESIDENTS>
__global__ void __launch_bounds__(NT, RESIDENTS) gemm(const __grid_constant__ Args p) {
    constexpr int STAGE = stage_bytes(W, A), ACTS = act_bytes(A);
    constexpr bool RECORDS = WORDS && W == MMA16;
    static_assert(!RECORDS || S == GROUPS, "the records' words land with their stage's copy group");
    constexpr bool COPIES = W == MMA16 || A != BULK, BULKS = W == GROUPED || A == BULK;
    static_assert(S == BARRIERS || !BULKS);
    extern __shared__ __align__(1024) u8 raw[];
    u64* full = reinterpret_cast<u64*>(raw + ST * STAGE);
    u64* empty = full + ST;
    u64* landed = empty + ST;
    u8* supers = raw + ST * STAGE + (2 * ST + 2) * 8;
    float* area = reinterpret_cast<float*>(supers + (W == MMA16 ? 2 * SUPERS : 0));
    const int kblocks = p.K / 64;
    if (threadIdx.x == 0) {
#pragma unroll
        for (int s = 0; s < ST; ++s) { mb_init(full + s, (COPIES ? NT : 0) + (BULKS ? 1 : 0)); mb_init(empty + s, WARPS); }
        mb_init(landed, NT); mb_init(landed + 1, NT);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, wm = warp / WN, wn = warp % WN;
    const int g = lane >> 2, t = lane & 3;
    // stage n of the block's run of tiles
    auto issue = [&](int n) {
        const int tile = blockIdx.x + n / kblocks * gridDim.x, kb = n % kblocks;
        if (tile >= p.tiles) return;
        const int column = tile / p.bands, band = tile % p.bands, st = n % ST;
        u8* base = raw + st * STAGE;
        if (S == BARRIERS && n >= ST) mb_wait(empty + st, 1u ^ ((n / ST) & 1u));
        const u8* act = p.act + ((u64) band * kblocks + kb) * ACT;
        if constexpr (A == BLOCK) {
#pragma unroll
            for (int c = 0; c < ACT / 16; c += NT)
                if (tid + c < ACT / 16) cp16(base + (tid + c) * 16, act + (tid + c) * 16);
        }
        if constexpr (A == ROWS) {
#pragma unroll
            for (int i = 0; i < BM * 4; i += NT) {
                const int c = tid + i, row = band * BM + c / 4;
                u8* dst = base + c / 4 * PITCH + c % 4 * 16;
                if constexpr (CHECKED) {
                    if (row < ((p.M + 15) & ~15)) cp16_zfill(dst, p.codes + (u64) (row < p.M ? row : 0) * p.K + kb * 64 + c % 4 * 16, row < p.M ? 16 : 0);
                } else cp16(dst, p.codes + (u64) row * p.K + kb * 64 + c % 4 * 16);
            }
            if (tid < BM) {
                const int row = band * BM + tid;
                if constexpr (CHECKED) {
                    if (row < ((p.M + 15) & ~15)) cp8_zfill(base + BM * PITCH + tid * 8, p.scales + (u64) (row < p.M ? row : 0) * (p.K / 32) + kb * 2, row < p.M ? 8 : 0);
                } else cp8(base + BM * PITCH + tid * 8, p.scales + (u64) row * (p.K / 32) + kb * 2);
            }
        }
        if constexpr (W == MMA16) {
            const u8* from = p.w + tile_codes((u64) column * (BN / 16), kb, p.stride);
#pragma unroll
            for (int i = 0; i < WGT / 16; i += NT) {
                const int c = tid + i;
                if constexpr (CHECKED) {
                    const bool valid = column * (BN / 16) + c / 64 < (p.N + 15) / 16;
                    cp16_zfill(base + ACTS + c * 16, (valid ? from + (u64) (c / 64) * 16 * p.stride : p.w) + c % 64 * 16, valid ? 16 : 0);
                } else cp16(base + ACTS + c * 16, from + (u64) (c / 64) * 16 * p.stride + c % 64 * 16);
            }
        }
        if constexpr (RECORDS)
            if (kb % 4 == 0)
#pragma unroll
                for (int i = 0; i < BN * 4; i += NT) {
                    const int c = tid + i, row = c / 4, tile_of = column * (BN / 16) + row / 16;
                    const bool valid = !CHECKED || tile_of < (p.N + 15) / 16;
                    cp4_zfill(supers + (n / 4 & 1) * SUPERS + c * 4, p.w + tile_factors(valid ? tile_of : 0, p.K, kb / 4, p.stride) + factor_place(row % 16) * 16 + c % 4 * 4, valid ? 4 : 0);
                }
        if constexpr (COPIES && S == BARRIERS) mb_copied(full + st);
        if constexpr (BULKS)
            if (tid == 0) {
                mb_expect(full + st, (A == BULK ? ACT : 0) + (W == GROUPED ? PACK : 0));
                if constexpr (A == BULK) bulk(base, act, ACT, full + st);
                if constexpr (W == GROUPED) bulk(base + ACTS, p.wc + ((u64) column * kblocks + kb) * PACK, PACK, full + st);
            }
    };
    if (COPIES || tid == 0)
        for (int s = 0; s < (S == GROUPS ? ST - 1 : ST); ++s) {
            issue(s);
            if (S == GROUPS) asm volatile("cp.async.commit_group;" ::: "memory");
        }
    int n = 0, sb = 0;
    for (int tile = blockIdx.x; tile < p.tiles; tile += gridDim.x) {
        const int column = tile / p.bands, band = tile % p.bands;
        const int row0 = column * BN + wn * NJ * 16;
        const int slot = tid % 16, super_row = tid / 16 * 16 + slot / 2 + 8 * (slot % 2);
        auto load_supers = [&](int at, int super) {
            if (at < p.tiles && tid < BN)
                cp16(supers + (sb & 1) * SUPERS + super_row * 16, p.w + tile_factors((u64) (at / p.bands) * (BN / 16) + tid / 16, p.K, super, p.stride) + slot * 16);
            mb_copied(landed + (sb & 1));
            ++sb;
        };
        if constexpr (W == MMA16 && !RECORDS) if (n == 0) load_supers(tile, 0);
        const int live = CHECKED ? (min(p.M - (band * BM + wm * MI * 16), MI * 16) + 15) / 16 : MI;
        float acc[MI][NJ][2][4] = {};
        constexpr bool SPANS = F >= FOLD128;
        constexpr int SPAN = SPANS ? F / 64 : 1;
        int sum[MI][NJ][2][4];
        auto cleared = [&] {
#pragma unroll
            for (int i = 0; i < MI * NJ * 8; ++i) sum[i / (NJ * 8)][i / 8 % NJ][i / 4 % 2][i % 4] = SPANS ? BIAS : 0;
        };
        cleared();
        for (int kb = 0; kb < kblocks; ++kb, ++n) {
            const int st = n % ST;
            const u8* base = raw + st * STAGE;
            if constexpr (S == GROUPS) {
                asm volatile("cp.async.wait_group %0;" ::"n"(ST - 2) : "memory");
                __syncthreads();
                issue(n + ST - 1);
                asm volatile("cp.async.commit_group;" ::: "memory");
            } else {
                mb_wait(full + st, (n / ST) & 1u);
                __syncwarp();
            }
            if constexpr (W == MMA16 && !RECORDS) if (kb % 4 == 0) { const int b = n / 4; mb_wait(landed + (b & 1), (b >> 1) & 1u); }
            auto activations = [&](int mi, int half) -> uint4 {
                if constexpr (A == ROWS) return ldmatrix(base + ((wm * MI + mi) * 16 + lane % 16) * PITCH + half * 32 + lane / 16 * 16);
                else return *reinterpret_cast<const uint4*>(base + (wm * MI + mi) * 1024 + lane * 32 + half * 16);
            };
            const float2* xs = reinterpret_cast<const float2*>(base + ACTS - BM * 8) + wm * MI * 16;
            const u8* ws = base + ACTS + wn * NJ * 1024;
            if constexpr (AREA) {
#pragma unroll
                for (int item = 0; item < NJ * 32; item += 32) {
                    const int at = item + lane, r = wn * NJ * 16 + at / 2;
                    const u8* record = W == MMA16 ? supers + (n / 4 & 1) * SUPERS + r * 16 + kb % 4 * 4 : base + ACTS + WGT + r * 4;
                    area[wn * NJ * 32 + at] = f16f(reinterpret_cast<const unsigned short*>(record)[at % 2]);
                }
                __syncwarp();
            }
            uint2 kraw[NJ][2];
#pragma unroll
            for (int j = 0; j < NJ; ++j)
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int r = wn * NJ * 16 + j * 16 + h * 8 + 2 * t;
                    if constexpr (W == MMA16) {
                        const u32* sp = reinterpret_cast<const u32*>(supers + (n / 4 & 1) * SUPERS + r * 16) + kb % 4;
                        kraw[j][h] = make_uint2(sp[0], sp[4]);
                    } else kraw[j][h] = *reinterpret_cast<const uint2*>(base + ACTS + WGT + r * 4);
                }
            auto factor = [&](int j, int h, int c, int half) -> float {
                if constexpr (AREA) return area[(wn * NJ * 16 + j * 16 + h * 8 + 2 * t + c) * 2 + half];
                const u32 pair = c ? kraw[j][h].y : kraw[j][h].x;
                return f16f((unsigned short) (half ? pair >> 16 : pair));
            };
            auto codes = [&](u32 (&r)[4], int j, int half) {
                const uint4 q = *reinterpret_cast<const uint4*>(ws + j * 1024 + lane * 32 + half * 16);
                r[0] = prmt(q.x, q.y, 0x6240u); r[1] = prmt(q.x, q.y, 0x7351u);
                r[2] = prmt(q.z, q.w, 0x6240u); r[3] = prmt(q.z, q.w, 0x7351u);
            };
            if constexpr (F == FOLD32) {
#pragma unroll
                for (int half = 0; half < 2; ++half) {
                    u32 r[NJ][4];
                    float k[NJ][2][2];
#pragma unroll
                    for (int j = 0; j < NJ; ++j) {
                        codes(r[j], j, half);
#pragma unroll
                        for (int h = 0; h < 2; ++h) { k[j][h][0] = factor(j, h, 0, half); k[j][h][1] = factor(j, h, 1, half); }
                    }
#pragma unroll
                    for (int mi = 0; mi < MI; ++mi) {
                        if (CHECKED && mi > 0 && mi >= live) continue;
                        const uint4 a = activations(mi, half);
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
                                    acc[mi][j][h][e] = fma_rn(k[j][h][e & 1], scaled(x[e >> 1], c[j][h][e]), acc[mi][j][h][e]);
                    }
                }
            }
            if constexpr (F == FOLD64) {
                u32 r[NJ][2][4];
                float k[NJ][2][2];
#pragma unroll
                for (int j = 0; j < NJ; ++j) {
                    codes(r[j][0], j, 0);
                    codes(r[j][1], j, 1);
#pragma unroll
                    for (int h = 0; h < 2; ++h) { k[j][h][0] = factor(j, h, 0, 0); k[j][h][1] = factor(j, h, 1, 0); }
                }
#pragma unroll
                for (int mi = 0; mi < MI; ++mi) {
                    const uint4 a0 = activations(mi, 0), a1 = activations(mi, 1);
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
                                acc[mi][j][h][e] = fma_rn(k[j][h][e & 1], scaled(x[e >> 1], c[j][h][e]), acc[mi][j][h][e]);
                }
            }
            if constexpr (F == ROWSUM || SPANS) {
#pragma unroll
                for (int half = 0; half < 2; ++half) {
                    u32 r[NJ][4];
#pragma unroll
                    for (int j = 0; j < NJ; ++j) codes(r[j], j, half);
#pragma unroll
                    for (int mi = 0; mi < MI; ++mi) {
                        const uint4 a = activations(mi, half);
#pragma unroll
                        for (int j = 0; j < NJ; ++j)
#pragma unroll
                            for (int h = 0; h < 2; ++h) mma_s8(sum[mi][j][h], a, r[j][h], r[j][h + 2]);
                    }
                }
            }
            if constexpr (SPANS)
                if (kb % SPAN == SPAN - 1) {
#pragma unroll
                    for (int mi = 0; mi < MI; ++mi) {
                        const float x[2] = {xs[mi * 16 + g].x, xs[mi * 16 + g + 8].x};
#pragma unroll
                        for (int j = 0; j < NJ; ++j)
#pragma unroll
                            for (int h = 0; h < 2; ++h)
#pragma unroll
                                for (int e = 0; e < 4; ++e)
                                    acc[mi][j][h][e] = fma_rn(factor(j, h, e & 1, 0), scaled(x[e >> 1], sum[mi][j][h][e]), acc[mi][j][h][e]);
                    }
                    cleared();
                }
            if constexpr (S == BARRIERS) {
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                __syncwarp();
                if (lane == 0) mb_arrive(empty + st);
                if (COPIES || tid == 0) issue(n + ST);
            }
            if constexpr (W == MMA16 && !RECORDS)
                if (kb % 4 == 3) {
                    if (kb + 1 < kblocks) load_supers(tile, kb / 4 + 1);
                    else load_supers(tile + gridDim.x, 0);
                }
        }
        if constexpr (F == ROWSUM) {
            float x[MI][2];
#pragma unroll
            for (int mi = 0; mi < MI; ++mi)
#pragma unroll
                for (int e = 0; e < 2; ++e) x[mi][e] = p.scales[(u64) (band * BM + (wm * MI + mi) * 16 + g + 8 * e) * (p.K / 32)];
#pragma unroll
            for (int j = 0; j < NJ; ++j)
#pragma unroll
                for (int h = 0; h < 2; ++h)
#pragma unroll
                    for (int c = 0; c < 2; ++c) {
                        const int row = h * 8 + 2 * t + c;
                        const float k = f16f(*reinterpret_cast<const unsigned short*>(p.w + tile_factors((u64) column * (BN / 16) + wn * NJ + j, p.K, 0, p.stride) + factor_place(row) * 16));
#pragma unroll
                        for (int mi = 0; mi < MI; ++mi)
#pragma unroll
                            for (int e = 0; e < 2; ++e) acc[mi][j][h][2 * e + c] = (float) sum[mi][j][h][2 * e + c] * x[mi][e] * k;
                    }
        }
        if constexpr (STAGED_OUT) {
            asm volatile("cp.async.wait_all;" ::: "memory");
            __syncthreads();
#pragma unroll
            for (int mi = 0; mi < MI; ++mi)
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int m = (wm * MI + mi) * 16 + h * 8 + g;
#pragma unroll
                    for (int j = 0; j < NJ; ++j)
#pragma unroll
                        for (int i = 0; i < 2; ++i) {
                            const __nv_bfloat162 b = __floats2bfloat162_rn(acc[mi][j][i][2 * h], acc[mi][j][i][2 * h + 1]);
                            const int chunk = (wn * NJ + j) * 2 + i;
                            *reinterpret_cast<u32*>(raw + m * BN * 2 + (chunk ^ (m & 7)) * 16 + t * 4) = *reinterpret_cast<const u32*>(&b);
                        }
                }
            __syncthreads();
            constexpr int CHUNKS = BN / 8;
#pragma unroll 1
            for (int at = tid; at < BM * CHUNKS; at += NT) {
                const int m = at / CHUNKS, chunk = at % CHUNKS;
                if (band * BM + m < p.M && column * BN + chunk * 8 < p.N)
                    *reinterpret_cast<uint4*>(p.out + (u64) (band * BM + m) * p.N + column * BN + chunk * 8) = *reinterpret_cast<const uint4*>(raw + m * BN * 2 + (chunk ^ (m & 7)) * 16);
            }
            return;
        }
#pragma unroll
        for (int mi = 0; mi < MI; ++mi)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int m = band * BM + (wm * MI + mi) * 16 + h * 8 + g;
#pragma unroll
                for (int j = 0; j + 1 < NJ; j += 2) {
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

template <int GROUP_WARPS, int TILES, Weights W>
__global__ void row(const __grid_constant__ RowArgs p) {
    extern __shared__ __align__(1024) u8 raw[];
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
        if constexpr (W == GROUPED) return p.wc + ((u64) (tile / (BN / 16)) * kblocks + kb) * PACK + tile % (BN / 16) * 1024;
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
                if constexpr (W == GROUPED) pair[j][h] = reinterpret_cast<const u32*>(from + (BN / 16 - tile % (BN / 16)) * 1024)[tile % (BN / 16) * 16 + r];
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

struct Case {
    const char* name;
    Args args;
    std::vector<int8_t> a, w;
    std::vector<float> x, k;
    int sms;
};

enum Grid { RESIDENT, TILED };

template <int ST, Weights W, Acts A, Sync S, Fold F, int RESIDENTS> void run(const Case& at, Grid grid) {
    static const char* const weights[] = {"grouped bulk", "mma16 copies"};
    static const char* const acts[] = {"block bulk", "block copies", "row copies"};
    static const char* const syncs[] = {"barriers", "copy groups"};
    const Args& p = at.args;
    const auto kernel = gemm<ST, W, A, S, F, RESIDENTS>;
    const int smem = shared_bytes(ST, W, A), blocks = grid == TILED ? p.tiles : std::min(p.tiles, at.sms * RESIDENTS);
    CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    cudaFuncAttributes built; CK(cudaFuncGetAttributes(&built, kernel));
    const Times best = timed([&](int copy) {
        Args moved = p;
        moved.w += (u64) copy * p.N * p.stride;
        moved.wc += (u64) copy * p.N * p.stride;
        gemm<ST, W, A, S, F, RESIDENTS><<<blocks, NT, smem>>>(moved);
        CK(cudaGetLastError());
    }, p.copies, 20);
    double worst = 0;
    if constexpr (F != LOAD) {
        std::vector<unsigned short> out((size_t) p.M * p.N);
        CK(cudaMemcpy(out.data(), p.out, out.size() * 2, cudaMemcpyDeviceToHost));
        std::mt19937 rng(3);
        for (int i = 0; i < 400; ++i) {
            const int m = rng() % p.M, n = rng() % p.N, G = F == ROWSUM ? p.K : F, last = F >= FOLD128 ? (F / 64 - 1) * 2 : 0;
            double ref = 0, mag = 0;
            for (int b = 0; b < p.K / G; ++b) {
                int sum = 0;
                for (int c = 0; c < G; ++c) sum += (int) at.a[(size_t) m * p.K + b * G + c] * at.w[(size_t) n * p.K + b * G + c];
                const double v = (double) sum * at.x[(size_t) m * (p.K / 32) + b * (G / 32) + last] * at.k[(size_t) n * (p.K / 32) + b * (G / 32) + last];
                ref += v; mag += std::fabs(v);
            }
            worst = std::max(worst, std::fabs(bf(out[(size_t) m * p.N + n]) - ref) / mag);
        }
    }
    std::printf("| %s | %s | %s | %s | %s | fold %d | %d stages | %d x %s | %d regs, stack %d | %.1f us | %.1f us | %.1e |\n", at.name, weights[W], acts[A], syncs[S], W == MMA16 ? "supers" : "inline",
                (int) F, ST, RESIDENTS, grid == TILED ? "tile blocks" : "resident blocks", built.numRegs, (int) built.localSizeBytes, best.cached, best.streamed, worst);
    std::fflush(stdout);
}

template <int GROUP_WARPS, int TILES, Weights W> void run_row(const Case& at, const RowArgs& p) {
    const int smem = p.K + p.K / 8, grid = p.N / (GROUP_WARPS * TILES * 16);
    CK(cudaFuncSetAttribute(row<GROUP_WARPS, TILES, W>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    const Times best = timed([&](int copy) {
        RowArgs moved = p;
        moved.w += (u64) copy * p.N * p.stride;
        moved.wc += (u64) copy * p.N * p.stride;
        row<GROUP_WARPS, TILES, W><<<grid, GROUP_WARPS * 32, smem>>>(moved);
        CK(cudaGetLastError());
    }, at.args.copies, 60);
    std::vector<unsigned short> out(p.N);
    CK(cudaMemcpy(out.data(), p.out, out.size() * 2, cudaMemcpyDeviceToHost));
    double worst = 0;
    for (int n = 0; n < p.N; n += 7) {
        double ref = 0, mag = 0;
        for (int b = 0; b < p.K / 32; ++b) {
            int sum = 0;
            for (int c = 0; c < 32; ++c) sum += (int) at.a[b * 32 + c] * at.w[(size_t) n * p.K + b * 32 + c];
            const double v = (double) sum * at.x[b] * at.k[(size_t) n * (p.K / 32) + b];
            ref += v; mag += std::fabs(v);
        }
        worst = std::max(worst, std::fabs(bf(out[n]) - ref) / mag);
    }
    std::printf("| %s | 1 row | %s | %d warps x %d tiles | %.1f us | %.1f us | %.1e |\n", at.name, W == GROUPED ? "grouped" : "mma16", GROUP_WARPS, TILES, best.cached, best.streamed, worst);
}

template <class T> T* uploaded(const std::vector<T>& from, int copies = 1) {
    void* at;
    CK(cudaMalloc(&at, from.size() * sizeof(T) * copies));
    for (int c = 0; c < copies; ++c) CK(cudaMemcpy((T*) at + c * from.size(), from.data(), from.size() * sizeof(T), cudaMemcpyHostToDevice));
    return (T*) at;
}

int main() {
    int sms = 0; CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
    int smem = 0; CK(cudaDeviceGetAttribute(&smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, 0));
    std::printf("%d SMs, %d B of shared memory a block, %d weight rows a block\n", sms, smem, BN);
    const int M = 512;
    for (const auto& [K, N, name] : {std::tuple<int, int, const char*>{2048, 12288, "gated_delta"}, {4096, 2048, "output"}}) {
        std::mt19937 rng(7);
        Case at{name, {}, std::vector<int8_t>((size_t) M * K), std::vector<int8_t>((size_t) N * K), std::vector<float>((size_t) M * K / 32), std::vector<float>((size_t) N * K / 32), sms};
        auto& [label, p, a, w, x, kf, count] = at;
        for (auto* v : {&a, &w}) for (size_t i = 0; i < v->size(); i += 4) { u32 r = rng(); for (int b = 0; b < 4; ++b) { int8_t c = (int8_t) (r >> 8 * b); (*v)[i + b] = c == -128 ? -127 : c; } }
        std::vector<unsigned short> k(kf.size());
        for (auto& v : x) { v = 0.01f + 0.001f * (rng() % 100); u32 u; std::memcpy(&u, &v, 4); u &= ~3u; std::memcpy(&v, &u, 4); }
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
            u8* block = &wc[((size_t) c * (K / 64) + kb) * PACK];
            for (int j = 0; j < BN / 16; ++j) std::memcpy(block + j * 1024, &wi[tile_codes((u64) c * (BN / 16) + j, kb, stride)], 1024);
            for (int r = 0; r < BN; ++r) std::memcpy(block + WGT + r * 4, &k[(size_t) (c * BN + r) * (K / 32) + kb * 2], 4);
        }
        const int copies = (int) (((size_t) 96 << 20) / wi.size()) + 1, bands = (M + BM - 1) / BM, columns = (N + BN - 1) / BN;
        p = {uploaded(ai), (const u8*) uploaded(a), uploaded(x), uploaded(wc, copies), uploaded(wi, copies), stride, uploaded(std::vector<unsigned short>((size_t) M * N)), M, K, N, bands, columns, bands * columns, copies};
        const RowArgs r{p.codes, p.scales, p.w, p.wc, stride, p.out, K, N};
#ifdef PROBE_ENGINE
        for (int pass = 0; pass < 3; ++pass) {
            run<2, MMA16, ROWS, GROUPS, FOLD32, 2>(at, TILED);
            run<2, MMA16, ROWS, GROUPS, FOLD32, 1>(at, TILED);
        }
#elif defined(PROBE_ROWSUM)
        for (int pass = 0; pass < 2; ++pass) {
            run<2, MMA16, ROWS, GROUPS, FOLD32, 2>(at, TILED);
            run<2, MMA16, ROWS, GROUPS, ROWSUM, 2>(at, TILED);
            run<2, MMA16, ROWS, GROUPS, ROWSUM, 1>(at, TILED);
            run<2, MMA16, ROWS, GROUPS, FOLD128, 2>(at, TILED);
            run<2, MMA16, ROWS, GROUPS, FOLD128, 1>(at, TILED);
            run<2, MMA16, ROWS, GROUPS, FOLD256, 1>(at, TILED);
            run<2, GROUPED, BULK, BARRIERS, FOLD32, 2>(at, RESIDENT);
            run<2, GROUPED, BULK, BARRIERS, ROWSUM, 2>(at, RESIDENT);
            run<2, GROUPED, BULK, BARRIERS, ROWSUM, 1>(at, RESIDENT);
            run<2, GROUPED, BULK, BARRIERS, FOLD128, 2>(at, RESIDENT);
            run<2, GROUPED, BULK, BARRIERS, FOLD128, 1>(at, RESIDENT);
            run<2, GROUPED, BULK, BARRIERS, FOLD256, 1>(at, RESIDENT);
        }
#else
        for (int pass = 0; pass < 2; ++pass) {
            run_row<8, 1, MMA16>(at, r); run_row<8, 1, GROUPED>(at, r);
            run_row<4, 2, MMA16>(at, r); run_row<4, 2, GROUPED>(at, r);
        }
        run<2, MMA16, ROWS, GROUPS, FOLD32, 2>(at, TILED);
        run<2, MMA16, ROWS, GROUPS, FOLD32, 1>(at, TILED);
        run<3, MMA16, ROWS, GROUPS, FOLD32, 1>(at, TILED);
        run<2, MMA16, ROWS, GROUPS, FOLD32, 2>(at, RESIDENT);
        run<2, MMA16, ROWS, GROUPS, FOLD32, 1>(at, RESIDENT);
        run<2, MMA16, ROWS, BARRIERS, FOLD32, 1>(at, RESIDENT);
        run<3, MMA16, ROWS, BARRIERS, FOLD32, 1>(at, RESIDENT);
        run<2, MMA16, ROWS, BARRIERS, FOLD32, 2>(at, RESIDENT);
        run<2, MMA16, BLOCK, BARRIERS, FOLD32, 1>(at, RESIDENT);
        run<2, MMA16, BULK, BARRIERS, FOLD32, 1>(at, RESIDENT);
        run<3, MMA16, BULK, BARRIERS, FOLD32, 1>(at, RESIDENT);
        run<2, MMA16, BULK, BARRIERS, FOLD32, 2>(at, RESIDENT);
        run<2, MMA16, BULK, BARRIERS, FOLD32, 2>(at, TILED);
        run<2, GROUPED, ROWS, BARRIERS, FOLD32, 1>(at, RESIDENT);
        run<2, GROUPED, BULK, BARRIERS, FOLD32, 1>(at, RESIDENT);
        run<3, GROUPED, BULK, BARRIERS, FOLD32, 1>(at, RESIDENT);
        run<2, GROUPED, BULK, BARRIERS, FOLD32, 2>(at, RESIDENT);
        run<2, GROUPED, BULK, BARRIERS, FOLD32, 2>(at, TILED);
        run<2, GROUPED, BULK, BARRIERS, FOLD64, 2>(at, RESIDENT);
        run<2, MMA16, ROWS, GROUPS, LOAD, 2>(at, RESIDENT);
        run<2, MMA16, BULK, BARRIERS, LOAD, 2>(at, RESIDENT);
        run<2, GROUPED, BULK, BARRIERS, LOAD, 2>(at, RESIDENT);
#endif
        for (const void* held : std::initializer_list<const void*>{p.act, p.codes, p.scales, p.wc, p.w, p.out}) CK(cudaFree(const_cast<void*>(held)));
    }
    return 0;
}
