#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

constexpr int D = 2048, S = 4, MAX_ROWS = 1024, BT = 128, BR = 128, WM = 2, WN = 4, MI = 4, NJ = 2, PASS = 32, PITCH = 132;

static void ck(cudaError_t e, const char *what) {
    if (e != cudaSuccess) {
        std::printf("ОТКАЗ %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

struct Args {
    const float *residual;
    const float *inject;
    const float *seed;
    float *out;
};

__device__ __forceinline__ void accumulated(const Args &p, float (&acc)[NJ][MI][2][4], int m0, int n0) {
    const int g = (threadIdx.x & 31) >> 2, t = threadIdx.x & 3;
    const float k = p.seed[0];
#pragma unroll
    for (int j = 0; j < NJ; ++j)
#pragma unroll
        for (int mi = 0; mi < MI; ++mi)
#pragma unroll
            for (int h = 0; h < 2; ++h)
#pragma unroll
                for (int e = 0; e < 4; ++e)
                    acc[j][mi][h][e] = k * (float)((m0 + mi * 16 + g + 8 * (e >> 1)) * 3 + n0 + j * 16 + h * 8 + 2 * t + (e & 1));
}

template <bool FIRST> __device__ __forceinline__ void pair(const Args &p, int m, int n, float a, float b) {
    const int64_t at = (int64_t)m * S * D + n;
    const float *own = p.inject + m * S;
    float inj[S];
#pragma unroll
    for (int s = 0; s < S; ++s)
        inj[s] = own[s];
    if constexpr (FIRST) {
        float2 base[S];
#pragma unroll
        for (int s = 0; s < S; ++s)
            base[s] = *reinterpret_cast<const float2 *>(p.residual + at + s * D);
#pragma unroll
        for (int s = 0; s < S; ++s)
            *reinterpret_cast<float2 *>(p.out + at + s * D) = make_float2(base[s].x + a * inj[s], base[s].y + b * inj[s]);
    } else {
#pragma unroll
        for (int s = 0; s < S; ++s) {
            const float2 base = *reinterpret_cast<const float2 *>(p.residual + at + s * D);
            *reinterpret_cast<float2 *>(p.out + at + s * D) = make_float2(base.x + a * inj[s], base.y + b * inj[s]);
        }
    }
}

enum Form { PAIR, PAIR_FIRST, ROWS_QUAD, ROWS_FIRST, ROWS_PASS };

template <Form FORM> __global__ void __launch_bounds__(256, 1) scatter(const __grid_constant__ Args p, int rows) {
    extern __shared__ __align__(16) float staged[];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, wm = warp % WM, wn = warp / WM;
    const int m0 = blockIdx.y * BT, n0 = blockIdx.x * BR;
    float acc[NJ][MI][2][4];
    accumulated(p, acc, m0 + wm * MI * 16, n0 + wn * NJ * 16);
    const int g = lane >> 2, t = lane & 3;
    if constexpr (FORM == PAIR || FORM == PAIR_FIRST) {
#pragma unroll
        for (int mi = 0; mi < MI; ++mi)
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                const int m = m0 + wm * MI * 16 + mi * 16 + g + 8 * r;
                if (m >= rows)
                    continue;
#pragma unroll
                for (int j = 0; j < NJ; ++j)
#pragma unroll
                    for (int h = 0; h < 2; ++h)
                        pair<FORM == PAIR_FIRST>(p, m, n0 + (wn * NJ + j) * 16 + h * 8 + 2 * t, acc[j][mi][h][2 * r],
                                                 acc[j][mi][h][2 * r + 1]);
            }
    } else {
        for (int off = 0; off < BT; off += PASS) {
#pragma unroll
            for (int mi = 0; mi < MI; ++mi) {
                const int tile = wm * MI * 16 + mi * 16;
                if (tile < off || tile >= off + PASS)
                    continue;
#pragma unroll
                for (int r = 0; r < 2; ++r)
#pragma unroll
                    for (int j = 0; j < NJ; ++j)
#pragma unroll
                        for (int h = 0; h < 2; ++h)
#pragma unroll
                            for (int c = 0; c < 2; ++c)
                                staged[(tile + g + 8 * r - off) * PITCH + (wn * NJ + j) * 16 + h * 8 + 2 * t + c] =
                                    acc[j][mi][h][2 * r + c];
            }
            __syncthreads();
            constexpr int HELD = FORM == ROWS_PASS ? PASS / 8 : 1;
            for (int row = warp; row < PASS; row += 8 * HELD) {
                float4 value[HELD], base[HELD][S];
                float inj[HELD][S];
#pragma unroll
                for (int i = 0; i < HELD; ++i) {
                    const int m = m0 + off + row + 8 * i;
                    const int64_t at = (int64_t)m * S * D + n0 + lane * 4;
                    value[i] = *reinterpret_cast<const float4 *>(staged + (row + 8 * i) * PITCH + lane * 4);
#pragma unroll
                    for (int s = 0; s < S; ++s) {
                        inj[i][s] = p.inject[m * S + s];
                        if constexpr (FORM != ROWS_QUAD)
                            base[i][s] = *reinterpret_cast<const float4 *>(p.residual + at + s * D);
                    }
                }
#pragma unroll
                for (int i = 0; i < HELD; ++i) {
                    const int64_t at = (int64_t)(m0 + off + row + 8 * i) * S * D + n0 + lane * 4;
#pragma unroll
                    for (int s = 0; s < S; ++s) {
                        if constexpr (FORM == ROWS_QUAD)
                            base[i][s] = *reinterpret_cast<const float4 *>(p.residual + at + s * D);
                        *reinterpret_cast<float4 *>(p.out + at + s * D) =
                            make_float4(base[i][s].x + value[i].x * inj[i][s], base[i][s].y + value[i].y * inj[i][s],
                                        base[i][s].z + value[i].z * inj[i][s], base[i][s].w + value[i].w * inj[i][s]);
                    }
                }
            }
            __syncthreads();
        }
    }
}

int main() {
    cudaDeviceProp card;
    ck(cudaGetDeviceProperties(&card, 0), "карта");
    std::printf("%s, блоков %d\n", card.name, card.multiProcessorCount);
    const size_t values = (size_t)MAX_ROWS * S * D;
    std::vector<float> residual(values), inject((size_t)MAX_ROWS * S), got(values);
    for (size_t i = 0; i < values; ++i)
        residual[i] = (float)(i % 1021) * 0.25f;
    for (size_t i = 0; i < inject.size(); ++i)
        inject[i] = 0.5f + (float)(i % 7) * 0.125f;
    const float seed = 0.0009765625f;
    float *from, *own, *at, *out;
    ck(cudaMalloc(&from, values * 4), "память");
    ck(cudaMalloc(&out, values * 4), "память");
    ck(cudaMalloc(&own, inject.size() * 4), "память");
    ck(cudaMalloc(&at, 4), "память");
    ck(cudaMemcpy(from, residual.data(), values * 4, cudaMemcpyHostToDevice), "остаток");
    ck(cudaMemcpy(own, inject.data(), inject.size() * 4, cudaMemcpyHostToDevice), "веса потоков");
    ck(cudaMemcpy(at, &seed, 4, cudaMemcpyHostToDevice), "множитель");
    const Args args{from, own, at, out};
    auto measured = [&](const char *name, auto kernel, int shared) {
        cudaFuncAttributes facts;
        ck(cudaFuncGetAttributes(&facts, kernel), "свойства ядра");
        ck(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, shared), "общая память");
        for (int rows : {128, 256, 512, 1024}) {
            ck(cudaMemset(out, 0, values * 4), "сброс");
            const dim3 grid(D / BR, rows / BT);
            auto launch = [&] { kernel<<<grid, 256, shared>>>(args, rows); };
            cudaEvent_t begin, end;
            ck(cudaEventCreate(&begin), "событие");
            ck(cudaEventCreate(&end), "событие");
            for (int i = 0; i < 200; ++i)
                launch();
            ck(cudaEventRecord(begin), "начало");
            for (int i = 0; i < 500; ++i)
                launch();
            ck(cudaEventRecord(end), "конец");
            ck(cudaEventSynchronize(end), "ожидание");
            float ms = 0;
            ck(cudaEventElapsedTime(&ms, begin, end), "время");
            ck(cudaMemcpy(got.data(), out, values * 4, cudaMemcpyDeviceToHost), "исход");
            size_t wrong = 0;
            for (int m = 0; m < rows; ++m)
                for (int s = 0; s < S; ++s)
                    for (int n = 0; n < D; ++n) {
                        const size_t i = ((size_t)m * S + s) * D + n;
                        wrong += got[i] != residual[i] + seed * (float)(m * 3 + n) * inject[(size_t)m * S + s];
                    }
            std::printf("%4d %-34s %7.1f мкс  регистров %3d  расхождений %zu\n", rows, name, ms * 1000.0 / 500, facts.numRegs, wrong);
        }
    };
    const int shared = PASS * PITCH * 4;
    measured("пары, чтение и запись по потоку", scatter<PAIR>, 0);
    measured("пары, чтения вперёд", scatter<PAIR_FIRST>, 0);
    measured("строки четвёрками, по потоку", scatter<ROWS_QUAD>, shared);
    measured("строки четвёрками, чтения вперёд", scatter<ROWS_FIRST>, shared);
    measured("строки прохода, чтения вперёд", scatter<ROWS_PASS>, shared);
}
