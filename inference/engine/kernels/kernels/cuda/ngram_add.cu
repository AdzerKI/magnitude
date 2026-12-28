// ngram_add (contract and portable body in ngram.seismic): each stream's
// gated value row added into its streams. A thread owns 4 contiguous columns
// across all S streams so `value` is read once per row; the y grid visits the
// rows with a stride (it is capped at 65535).

#include "lib/core/residual.cuh"

extern "C" __global__ void ngram_add(SEISMIC_KERNEL_PARAMS) {
    using element::u64;
    using Hidden = residual_rows::Element<SEISMIC_DIM_S>;
    const Hidden::storage *hidden = residual_rows::over<Hidden>(SEISMIC_PTR(SEISMIC_BUFFER_HIDDEN));
    const float *scales = reinterpret_cast<const float *>(SEISMIC_PTR(SEISMIC_BUFFER_SCALES));
    const float *value = reinterpret_cast<const float *>(SEISMIC_PTR(SEISMIC_BUFFER_VALUE));
    const auto result = SEISMIC_RESULT_0_OUT.as<Hidden>();
    const u64 col0 = (static_cast<u64>(blockIdx.x) * blockDim.x + threadIdx.x) * 4;
    if (col0 >= SEISMIC_DIM_H)
        return;
    const bool full4 = (SEISMIC_DIM_H % 4 == 0) || (col0 + 4 <= SEISMIC_DIM_H);
    for (u64 row = blockIdx.y; row < SEISMIC_DIM_M; row += gridDim.y) {
        const u64 scale_row = row * SEISMIC_SCALES_STRIDE_0;
        const u64 hidden_row = row * residual_rows::pitch<Hidden>(SEISMIC_HIDDEN_STRIDE_0);
        const u64 result_row = row * residual_rows::pitch<Hidden>(SEISMIC_RESULT_0_STRIDE_0);
        const float *value_base = value + row * SEISMIC_VALUE_STRIDE_0 + col0 * SEISMIC_VALUE_STRIDE_1;
        if (full4) {
            float v[4];
            residual_rows::load4<element::F32>(value_base, SEISMIC_VALUE_STRIDE_1, v);
            for (u64 stream = 0; stream < SEISMIC_DIM_S; ++stream) {
                const float gate = scales[scale_row + stream * SEISMIC_SCALES_STRIDE_1];
                const u64 chan0 = stream * SEISMIC_DIM_H + col0;
                float h[4];
                residual_rows::load4<Hidden>(hidden + hidden_row + chan0 * SEISMIC_HIDDEN_STRIDE_1,
                                             SEISMIC_HIDDEN_STRIDE_1, h);
                float out[4];
#pragma unroll
                for (int i = 0; i < 4; ++i)
                    out[i] = __fadd_rn(h[i], __fmul_rn(gate, v[i]));
                residual_rows::store4(result, result_row + chan0 * SEISMIC_RESULT_0_STRIDE_1,
                                      SEISMIC_RESULT_0_STRIDE_1, out);
            }
        } else {
            const u64 count = SEISMIC_DIM_H - col0;
            float v[3];
            for (u64 i = 0; i < count; ++i)
                v[i] = value_base[i * SEISMIC_VALUE_STRIDE_1];
            for (u64 stream = 0; stream < SEISMIC_DIM_S; ++stream) {
                const float gate = scales[scale_row + stream * SEISMIC_SCALES_STRIDE_1];
                const u64 chan0 = stream * SEISMIC_DIM_H + col0;
                for (u64 i = 0; i < count; ++i) {
                    const u64 chan = chan0 + i;
                    const float gated = __fmul_rn(gate, v[i]);
                    result.put(result_row + chan * SEISMIC_RESULT_0_STRIDE_1,
                               __fadd_rn(Hidden::load(hidden[hidden_row + chan * SEISMIC_HIDDEN_STRIDE_1]), gated));
                }
            }
        }
    }
}
