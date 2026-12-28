#pragma once

#include <seismic/element.cuh>

namespace residual_rows {

using element::u32;
using element::u64;
using element::u8;

template <u64 STREAMS>
using Element = typename element::Select<(STREAMS > 1), element::Bf16, element::F32>::type;

template <class E> __device__ __forceinline__ const typename E::storage *over(const u8 *base) {
    return reinterpret_cast<const typename E::storage *>(base);
}

template <class E> __host__ __device__ constexpr u64 pitch(u64 f32_stride) { return f32_stride * (4u / E::bytes); }

template <class E, u32 N> __device__ __forceinline__ bool aligned(const void *address) {
    return (reinterpret_cast<u64>(address) & (N * E::bytes - 1u)) == 0u;
}

template <class E> __device__ __forceinline__ float2 read2(const typename E::storage *from) {
    if constexpr (E::bytes == 4)
        return *reinterpret_cast<const float2 *>(from);
    else
        return E::unpack2(*reinterpret_cast<const u32 *>(from));
}

template <class E> __device__ __forceinline__ float4 read4(const typename E::storage *from) {
    if constexpr (E::bytes == 4) {
        return *reinterpret_cast<const float4 *>(from);
    } else {
        const uint2 bits = *reinterpret_cast<const uint2 *>(from);
        const float2 low = E::unpack2(bits.x);
        const float2 high = E::unpack2(bits.y);
        return make_float4(low.x, low.y, high.x, high.y);
    }
}

template <class E> __device__ __forceinline__ float2 load2(const typename E::storage *from) {
    return aligned<E, 2>(from) ? read2<E>(from) : make_float2(E::load(from[0]), E::load(from[1]));
}

template <class E> __device__ __forceinline__ float4 load4(const typename E::storage *from) {
    return aligned<E, 4>(from)
               ? read4<E>(from)
               : make_float4(E::load(from[0]), E::load(from[1]), E::load(from[2]), E::load(from[3]));
}

template <class E>
__device__ __forceinline__ void load4(const typename E::storage *from, u64 stride, float (&values)[4]) {
    if (stride == 1) {
        const float4 quad = load4<E>(from);
        values[0] = quad.x;
        values[1] = quad.y;
        values[2] = quad.z;
        values[3] = quad.w;
    } else {
#pragma unroll
        for (int i = 0; i < 4; ++i)
            values[i] = E::load(from[static_cast<u64>(i) * stride]);
    }
}

template <class E>
__device__ __forceinline__ void store4(const element::Out<E> &out, u64 index, u64 stride, const float (&values)[4]) {
    if (stride == 1 && aligned<E, 4>(out.stored(index))) {
        out.template put_span<4>(index, values);
    } else {
#pragma unroll
        for (int i = 0; i < 4; ++i)
            out.put(index + static_cast<u64>(i) * stride, values[i]);
    }
}

}
