// The output joins of the projection family: an output entry's epilogue onto
// the F32 residual (`Residual`) or the hyper-connection streams (`Scatter`,
// with the comb), the routed sublayer's join, and the row maps they read the
// residual through. Apart from the projection family so an entry with no
// activation element (`stream_join`) joins through the same epilogues.
#pragma once

#include <seismic/element.cuh>

namespace projection {

using element::u32;
using element::u64;

// ---------------------------------------------------------------------------
// Row maps: which input row feeds projected row m.

struct AllRows {
    __device__ __forceinline__ u64 operator()(u32 m) const { return m; }
};
struct SelectedRows {
    const int *rows;
    __device__ __forceinline__ u64 operator()(u32 m) const { return (u64)rows[m]; }
};

// ---------------------------------------------------------------------------
// Joins: called once per (m, n) with the F32 projection, as epilogues.


// Rounding policies for `Residual` and `Scatter`: `StaticRound<A>` always
// rounds to A (zero overhead); `ConditionalRound<A>` skips `A::round` when
// `unrounded` is true (sharded `ExactF32` partials).
template <class A> struct StaticRound {
    __device__ __forceinline__ float operator()(float value) const { return A::round(value); }
};
template <class A> struct ConditionalRound {
    bool unrounded;
    __device__ __forceinline__ float operator()(float value) const { return unrounded ? value : A::round(value); }
};

template <int THREADS, class Epi>
__device__ __forceinline__ void join_staged_rows(const Epi &epi, const float *staged, u32 pitch, u64 m0, u64 n0,
                                                 u32 rows, u32 columns) {
    const u32 column = (threadIdx.x & 31u) * 4u;
    for (u32 row = threadIdx.x >> 5u; row < rows; row += THREADS >> 5u) {
        const float *values = staged + row * pitch + column;
        const u32 m = static_cast<u32>(m0 + row);
        if (column + 4u <= columns) {
            epi.quad(m, n0 + column, *reinterpret_cast<const float4 *>(values));
        } else {
            for (u32 j = 0u; column + j < columns; ++j)
                epi(m, n0 + column + j, values[j], 0.0f);
        }
    }
}

// out[m, n] = residual[rows(m), n] + round(projection), `Round` defaulting to
// `StaticRound<A>` (F32: unrounded).
template <class A, class Rows, class Round = StaticRound<A>> struct Residual {
    const float *residual;
    u64 residual_stride;
    Rows rows;
    element::Out<element::F32> out;
    u64 stride;
    Round round{};
    template <class OtherRound>
    __device__ __forceinline__ Residual<A, Rows, OtherRound> with_round(OtherRound other) const {
        return Residual<A, Rows, OtherRound>{residual, residual_stride, rows, out, stride, other};
    }
    __device__ __forceinline__ void operator()(u32 m, u64 n, float value, float) const {
        out.put(m * stride + n, residual[rows(m) * residual_stride + n] + round(value));
    }
    __device__ __forceinline__ void pair(u32 m, u64 n, float first, float second, float, float) const {
        const u64 source = rows(m) * residual_stride + n;
        const u64 target = m * stride + n;
        if (source % 2 != 0 || target % 2 != 0) {
            (*this)(m, n, first, 0.0f);
            (*this)(m, n + 1, second, 0.0f);
            return;
        }
        const float2 base = reinterpret_cast<const float2 *>(residual)[source / 2];
        out.put2(target, base.x + round(first), base.y + round(second));
    }
    __device__ __forceinline__ void quad(u32 m, u64 n, float4 values) const {
        const float y0 = round(values.x);
        const float y1 = round(values.y);
        const float y2 = round(values.z);
        const float y3 = round(values.w);
        const u64 source = rows(m) * residual_stride + n;
        const u64 target = m * stride + n;
        const float *from = residual + source;
        const bool aligned = ((reinterpret_cast<u64>(from) | reinterpret_cast<u64>(out.stored(target))) & 15u) == 0;
        const float4 base = aligned ? *reinterpret_cast<const float4 *>(from)
                                    : make_float4(from[0], from[1], from[2], from[3]);
        const float result[4] = {base.x + y0, base.y + y1, base.z + y2, base.w + y3};
        if (aligned) {
            out.put_span<4>(target, result);
        } else {
            out.put(target, result[0]);
            out.put(target + 1, result[1]);
            out.put(target + 2, result[2]);
            out.put(target + 3, result[3]);
        }
    }
    using CoalescedF32Stage = void;
    template <int THREADS>
    __device__ __forceinline__ void drain_f32_coalesced(const float *staged, u32 pitch, u64 m0, u64 n0, u32 pass_rows,
                                                        u32 live_cols) const {
        join_staged_rows<THREADS>(*this, staged, pitch, m0, n0, pass_rows, live_cols);
    }
};

// `scatter`: each of the STREAMS hyper-connection streams of the residual
// plus the projection times the stream's inject value,
//   out[m, s * width + n] = residual[rows(m), s * width + n] + round(projection) * inject[m, s],
// or (COMBED) the streams mixed by the comb that follows the inject values,
//   out[m, d * width + n] = sum_s comb[m, s, d] residual[rows(m), s * width + n] + round(projection) * inject[m, d].
template <class A, class Rows, u32 STREAMS, bool COMBED, class Round = StaticRound<A>> struct Scatter {
    const float *residual;
    u64 residual_stride;
    Rows rows;
    element::Out<element::F32> out;
    u64 stride;
    const float *inject;
    u64 inject_stride;
    u64 width;
    Round round{};
    template <class OtherRound>
    __device__ __forceinline__ Scatter<A, Rows, STREAMS, COMBED, OtherRound> with_round(OtherRound other) const {
        return Scatter<A, Rows, STREAMS, COMBED, OtherRound>{
            residual, residual_stride, rows, out, stride, inject, inject_stride, width, other};
    }
    __device__ __forceinline__ void operator()(u32 m, u64 n, float value, float) const {
        const float y = round(value);
        const float *from = residual + rows(m) * residual_stride + n;
        const float *own = inject + m * inject_stride;
        const element::Out<element::F32> to = out.offset(m * stride + n);
        float streams[STREAMS];
#pragma unroll
        for (u32 s = 0; s < STREAMS; ++s)
            streams[s] = from[s * width];
        if constexpr (!COMBED) {
            float inj[STREAMS];
#pragma unroll
            for (u32 s = 0; s < STREAMS; ++s)
                inj[s] = own[s];
#pragma unroll
            for (u32 s = 0; s < STREAMS; ++s)
                to.put(s * width, streams[s] + y * inj[s]);
        } else {
            const float *comb = own + STREAMS;
#pragma unroll
            for (u32 d = 0; d < STREAMS; ++d) {
                float mixed = 0.0f;
#pragma unroll
                for (u32 s = 0; s < STREAMS; ++s)
                    mixed = mixed + comb[s * STREAMS + d] * streams[s];
                to.put(d * width, mixed + y * own[d]);
            }
        }
    }
    __device__ __forceinline__ void pair(u32 m, u64 n, float first, float second, float, float) const {
        const float y0 = round(first);
        const float y1 = round(second);
        const u64 source = rows(m) * residual_stride + n;
        const u64 target = m * stride + n;
        const float *own = inject + m * inject_stride;
        float inj[STREAMS];
#pragma unroll
        for (u32 s = 0; s < STREAMS; ++s)
            inj[s] = own[s];
        const bool aligned =
            ((reinterpret_cast<u64>(residual + source) | reinterpret_cast<u64>(out.stored(target))) & 7u) == 0 &&
            ((source | target) & 1u) == 0 && (STREAMS == 1 || (width & 1u) == 0);
        float2 streams[STREAMS];
        if (aligned) {
#pragma unroll
            for (u32 s = 0; s < STREAMS; ++s)
                streams[s] = *reinterpret_cast<const float2 *>(residual + source + s * width);
        } else {
            const float *from = residual + source;
#pragma unroll
            for (u32 s = 0; s < STREAMS; ++s) {
                const u64 offset = s * width;
                streams[s] = make_float2(from[offset], from[offset + 1]);
            }
        }
        if constexpr (!COMBED) {
#pragma unroll
            for (u32 s = 0; s < STREAMS; ++s) {
                const float out0 = streams[s].x + y0 * inj[s];
                const float out1 = streams[s].y + y1 * inj[s];
                const u64 offset = s * width;
                if (aligned) {
                    out.put2(target + offset, out0, out1);
                } else {
                    out.put(target + offset, out0);
                    out.put(target + offset + 1, out1);
                }
            }
        } else {
            const float *comb_ptr = own + STREAMS;
            float comb[STREAMS * STREAMS];
#pragma unroll
            for (u32 i = 0; i < STREAMS * STREAMS; ++i)
                comb[i] = comb_ptr[i];
#pragma unroll
            for (u32 d = 0; d < STREAMS; ++d) {
                float mixed0 = 0.0f;
                float mixed1 = 0.0f;
#pragma unroll
                for (u32 s = 0; s < STREAMS; ++s) {
                    const float c = comb[s * STREAMS + d];
                    mixed0 = mixed0 + c * streams[s].x;
                    mixed1 = mixed1 + c * streams[s].y;
                }
                const float out0 = mixed0 + y0 * inj[d];
                const float out1 = mixed1 + y1 * inj[d];
                const u64 offset = d * width;
                if (aligned) {
                    out.put2(target + offset, out0, out1);
                } else {
                    out.put(target + offset, out0);
                    out.put(target + offset + 1, out1);
                }
            }
        }
    }
    __device__ __forceinline__ void quad(u32 m, u64 n, float4 values) const {
        const float y0 = round(values.x);
        const float y1 = round(values.y);
        const float y2 = round(values.z);
        const float y3 = round(values.w);
        const u64 source = rows(m) * residual_stride + n;
        const u64 target = m * stride + n;
        const float *own = inject + m * inject_stride;
        float inj[STREAMS];
#pragma unroll
        for (u32 s = 0; s < STREAMS; ++s)
            inj[s] = own[s];
        const bool aligned =
            ((reinterpret_cast<u64>(residual + source) | reinterpret_cast<u64>(out.stored(target))) & 15u) == 0 &&
            (STREAMS == 1 || (width & 3u) == 0);
        float4 streams[STREAMS];
        if (aligned) {
#pragma unroll
            for (u32 s = 0; s < STREAMS; ++s)
                streams[s] = *reinterpret_cast<const float4 *>(residual + source + s * width);
        } else {
            const float *from = residual + source;
#pragma unroll
            for (u32 s = 0; s < STREAMS; ++s) {
                const u64 offset = s * width;
                streams[s] = make_float4(from[offset], from[offset + 1], from[offset + 2], from[offset + 3]);
            }
        }
        if constexpr (!COMBED) {
#pragma unroll
            for (u32 s = 0; s < STREAMS; ++s) {
                const float result[4] = {streams[s].x + y0 * inj[s], streams[s].y + y1 * inj[s],
                                         streams[s].z + y2 * inj[s], streams[s].w + y3 * inj[s]};
                const u64 offset = s * width;
                if (aligned) {
                    out.put_span<4>(target + offset, result);
                } else {
                    out.put(target + offset, result[0]);
                    out.put(target + offset + 1, result[1]);
                    out.put(target + offset + 2, result[2]);
                    out.put(target + offset + 3, result[3]);
                }
            }
        } else {
            const float *comb_ptr = own + STREAMS;
            float comb[STREAMS * STREAMS];
#pragma unroll
            for (u32 i = 0; i < STREAMS * STREAMS; ++i)
                comb[i] = comb_ptr[i];
#pragma unroll
            for (u32 d = 0; d < STREAMS; ++d) {
                float mixed0 = 0.0f;
                float mixed1 = 0.0f;
                float mixed2 = 0.0f;
                float mixed3 = 0.0f;
#pragma unroll
                for (u32 s = 0; s < STREAMS; ++s) {
                    const float c = comb[s * STREAMS + d];
                    mixed0 = mixed0 + c * streams[s].x;
                    mixed1 = mixed1 + c * streams[s].y;
                    mixed2 = mixed2 + c * streams[s].z;
                    mixed3 = mixed3 + c * streams[s].w;
                }
                const float result[4] = {mixed0 + y0 * inj[d], mixed1 + y1 * inj[d], mixed2 + y2 * inj[d],
                                         mixed3 + y3 * inj[d]};
                const u64 offset = d * width;
                if (aligned) {
                    out.put_span<4>(target + offset, result);
                } else {
                    out.put(target + offset, result[0]);
                    out.put(target + offset + 1, result[1]);
                    out.put(target + offset + 2, result[2]);
                    out.put(target + offset + 3, result[3]);
                }
            }
        }
    }
    using CoalescedF32Stage = void;
    template <int THREADS>
    __device__ __forceinline__ void drain_f32_coalesced(const float *staged, u32 pitch, u64 m0, u64 n0, u32 pass_rows,
                                                        u32 live_cols) const {
        join_staged_rows<THREADS>(*this, staged, pitch, m0, n0, pass_rows, live_cols);
    }
};

// A routed sublayer's column n joining its row's residual (`routed_output`,
// `routed_combine`): residual + selected + shared, in that order, or (INJECTED)
// for each of the STREAMS streams residual[s] + (selected + shared) * inject[s].
// `out` and `residual` point at the row, `inject` at its inject values.
template <u32 STREAMS, bool INJECTED>
__device__ __forceinline__ void routed_join(element::Out<element::F32> out, const float *residual, const float *inject, u64 width, u64 n,
                                            float selected, float shared) {
    if constexpr (!INJECTED) {
        out.put(n, residual[n] + selected + shared);
    } else {
        const float total = selected + shared;
        float base[STREAMS], gain[STREAMS];
#pragma unroll
        for (u32 s = 0; s < STREAMS; ++s) {
            base[s] = residual[s * width + n];
            gain[s] = inject[s];
        }
#pragma unroll
        for (u32 s = 0; s < STREAMS; ++s)
            out.put(s * width + n, base[s] + total * gain[s]);
    }
}

// Adjacent columns n and n + 1 joining their row's residual (`routed_combine`
// epilogue pair): `float2` residual loads and `out.put2` stores when 8-byte
// aligned, hoisting `inject[s]` once per pair.
template <u32 STREAMS, bool INJECTED>
__device__ __forceinline__ void routed_join_pair(element::Out<element::F32> out, const float *residual,
                                                 const float *inject, u64 width, u64 n, float selected0,
                                                 float selected1, float shared0, float shared1) {
    if constexpr (!INJECTED) {
        const float2 base = ((reinterpret_cast<u64>(residual + n) & 7u) == 0u)
                                ? *reinterpret_cast<const float2 *>(residual + n)
                                : make_float2(residual[n], residual[n + 1]);
        const float y0 = base.x + selected0 + shared0;
        const float y1 = base.y + selected1 + shared1;
        if ((reinterpret_cast<u64>(out.stored(n)) & 7u) == 0u) {
            out.put2(n, y0, y1);
        } else {
            out.put(n, y0);
            out.put(n + 1, y1);
        }
    } else {
        const float total0 = selected0 + shared0;
        const float total1 = selected1 + shared1;
        float2 base[STREAMS];
        float gain[STREAMS];
#pragma unroll
        for (u32 s = 0; s < STREAMS; ++s) {
            const u64 at = s * width + n;
            gain[s] = inject[s];
            base[s] = ((reinterpret_cast<u64>(residual + at) & 7u) == 0u)
                          ? *reinterpret_cast<const float2 *>(residual + at)
                          : make_float2(residual[at], residual[at + 1]);
        }
#pragma unroll
        for (u32 s = 0; s < STREAMS; ++s) {
            const u64 at = s * width + n;
            const float y0 = base[s].x + total0 * gain[s];
            const float y1 = base[s].y + total1 * gain[s];
            if ((reinterpret_cast<u64>(out.stored(at)) & 7u) == 0u) {
                out.put2(at, y0, y1);
            } else {
                out.put(at, y0);
                out.put(at + 1, y1);
            }
        }
    }
}

// Four adjacent columns n .. n + 3 joining their row's residual: `float4`
// residual loads and `out.put_span<4>` stores when 16-byte aligned, hoisting
// `inject[s]` once per quad.
template <u32 STREAMS, bool INJECTED>
__device__ __forceinline__ void routed_join_quad(element::Out<element::F32> out, const float *residual,
                                                 const float *inject, u64 width, u64 n, float4 selected,
                                                 float4 shared) {
    if constexpr (!INJECTED) {
        const float4 base = ((reinterpret_cast<u64>(residual + n) & 15u) == 0u)
                                ? *reinterpret_cast<const float4 *>(residual + n)
                                : make_float4(residual[n], residual[n + 1], residual[n + 2], residual[n + 3]);
        const float result[4] = {base.x + selected.x + shared.x, base.y + selected.y + shared.y,
                                 base.z + selected.z + shared.z, base.w + selected.w + shared.w};
        if ((reinterpret_cast<u64>(out.stored(n)) & 15u) == 0u) {
            out.put_span<4>(n, result);
        } else {
            out.put(n, result[0]);
            out.put(n + 1, result[1]);
            out.put(n + 2, result[2]);
            out.put(n + 3, result[3]);
        }
    } else {
        const float total0 = selected.x + shared.x;
        const float total1 = selected.y + shared.y;
        const float total2 = selected.z + shared.z;
        const float total3 = selected.w + shared.w;
        float4 base[STREAMS];
        float gain[STREAMS];
#pragma unroll
        for (u32 s = 0; s < STREAMS; ++s) {
            const u64 at = s * width + n;
            gain[s] = inject[s];
            base[s] = ((reinterpret_cast<u64>(residual + at) & 15u) == 0u)
                          ? *reinterpret_cast<const float4 *>(residual + at)
                          : make_float4(residual[at], residual[at + 1], residual[at + 2], residual[at + 3]);
        }
#pragma unroll
        for (u32 s = 0; s < STREAMS; ++s) {
            const u64 at = s * width + n;
            const float result[4] = {base[s].x + total0 * gain[s], base[s].y + total1 * gain[s],
                                     base[s].z + total2 * gain[s], base[s].w + total3 * gain[s]};
            if ((reinterpret_cast<u64>(out.stored(at)) & 15u) == 0u) {
                out.put_span<4>(at, result);
            } else {
                out.put(at, result[0]);
                out.put(at + 1, result[1]);
                out.put(at + 2, result[2]);
                out.put(at + 3, result[3]);
            }
        }
    }
}

// An output entry's epilogue: `Residual`, or `Scatter` over STREAMS streams
// when the entry takes inject values (COMBED: and a comb after them). `make`
// forms either from every field (`Residual` reads the leading ones).
template <class A, class Rows, u32 STREAMS, bool INJECTED, bool COMBED, class Round = StaticRound<A>> struct OutputOf {
    using type = Scatter<A, Rows, STREAMS, COMBED, Round>;
    __device__ static __forceinline__ type make(const float *residual, u64 residual_stride, Rows rows, element::Out<element::F32> out,
                                                u64 stride, const float *inject, u64 inject_stride, u64 width,
                                                Round round = {}) {
        return type{residual, residual_stride, rows, out, stride, inject, inject_stride, width, round};
    }
};
template <class A, class Rows, class Round> struct OutputOf<A, Rows, 1, false, false, Round> {
    using type = Residual<A, Rows, Round>;
    __device__ static __forceinline__ type make(const float *residual, u64 residual_stride, Rows rows, element::Out<element::F32> out,
                                                u64 stride, const float *, u64, u64, Round round = {}) {
        return type{residual, residual_stride, rows, out, stride, round};
    }
};


// Epilogue rounding specialization: lets store loops branch once outside on
// `ConditionalRound<A>` and emit through `StaticRound<A>` or unrounded `F32`.
template <class Epi> struct EpilogueRound {
    static constexpr bool CONDITIONAL = false;
};
template <class A, class Rows> struct EpilogueRound<Residual<A, Rows, ConditionalRound<A>>> {
    using Epi = Residual<A, Rows, ConditionalRound<A>>;
    static constexpr bool CONDITIONAL = true;
    __device__ static __forceinline__ bool is_unrounded(const Epi &epi) { return epi.round.unrounded; }
    __device__ static __forceinline__ auto static_rounded(const Epi &epi) {
        return epi.with_round(StaticRound<A>{});
    }
    __device__ static __forceinline__ auto unrounded(const Epi &epi) {
        return epi.with_round(StaticRound<element::F32>{});
    }
};
template <class A, class Rows, u32 STREAMS, bool COMBED>
struct EpilogueRound<Scatter<A, Rows, STREAMS, COMBED, ConditionalRound<A>>> {
    using Epi = Scatter<A, Rows, STREAMS, COMBED, ConditionalRound<A>>;
    static constexpr bool CONDITIONAL = true;
    __device__ static __forceinline__ bool is_unrounded(const Epi &epi) { return epi.round.unrounded; }
    __device__ static __forceinline__ auto static_rounded(const Epi &epi) {
        return epi.with_round(StaticRound<A>{});
    }
    __device__ static __forceinline__ auto unrounded(const Epi &epi) {
        return epi.with_round(StaticRound<element::F32>{});
    }
};

} // namespace projection
