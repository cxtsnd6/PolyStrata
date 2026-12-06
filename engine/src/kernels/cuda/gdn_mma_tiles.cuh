// src/kernels/cuda/gdn_mma_tiles.cuh - the part of llama.cpp's ggml-cuda/mma.cuh that gdn_mma.cu uses:
// register tiles and BF16 -> FP32 products for NVIDIA mma.sync m16n8k16 (CUDA) and AMD Wave32 WMMA 16x16x16
// on RDNA3 (gfx11*) / RDNA4 (gfx1200/1201) via strata/kernels/hip_unsloth_wmma.hpp (HIP).
// Written from mma.cuh at llama.cpp 7182ef71e6d5dd0c8ea76486fac134fcd25025d4 (MIT; see third_party/ggml/LICENSE)
// so that the GDN kernel builds without a llama.cpp checkout.
#pragma once

#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include "strata/kernels/hip_unsloth_wmma.hpp"
#else
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#endif

#include <cstdint>

#if defined(__HIPCC__)
using nv_bfloat16 = __bf16;
struct __align__(4) nv_bfloat162 {
    __bf16 x, y;
};
static __device__ __forceinline__ float __bfloat162float(__bf16 v) { return static_cast<float>(v); }
static __device__ __forceinline__ __bf16 __float2bfloat16(float v) { return static_cast<__bf16>(v); }
static __device__ __forceinline__ nv_bfloat162 __float22bfloat162_rn(float2 v) {
    return nv_bfloat162{static_cast<__bf16>(v.x), static_cast<__bf16>(v.y)};
}
static __device__ __forceinline__ float2 __bfloat1622float2(nv_bfloat162 v) {
    return make_float2(static_cast<float>(v.x), static_cast<float>(v.y));
}
#if STRATA_HIP_UNSLOTH_HAS_WMMA && !defined(AMD_WMMA_AVAILABLE)
#define AMD_WMMA_AVAILABLE
#endif
#if STRATA_HIP_UNSLOTH_WMMA_GFX11 && !defined(RDNA3)
#define RDNA3
#endif
#if STRATA_HIP_UNSLOTH_WMMA_GFX12 && !defined(RDNA4)
#define RDNA4
#endif
#else
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
#define TURING_MMA_AVAILABLE
#endif
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#define AMPERE_MMA_AVAILABLE
#endif
// Volta arm of gdn_mma.cu (STRATA_EXPERIMENTAL_SM60 builds only; the host gate is gdn_mma_policy.hpp)
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
#define VOLTA_MMA_AVAILABLE
#endif
#endif

#define GGML_CUDA_MAX_DEVICES 16

template <typename... T>
static __host__ __device__ __forceinline__ void ggml_unused_vars(const T&...) {}
#define GGML_UNUSED_VARS(...) ggml_unused_vars(__VA_ARGS__)

#if defined(__HIP_DEVICE_COMPILE__)
#define NO_DEVICE_CODE __builtin_trap()
#elif defined(__CUDA_ARCH__)
#define NO_DEVICE_CODE __trap()
#else
#define NO_DEVICE_CODE
#endif

static constexpr __host__ __device__ int ggml_cuda_get_physical_warp_size() { return 32; }

namespace ggml_cuda_mma {

enum data_layout {
    DATA_LAYOUT_I_MAJOR,
    DATA_LAYOUT_J_MAJOR,
    DATA_LAYOUT_I_MAJOR_MIRRORED,
    DATA_LAYOUT_J_MAJOR_MIRRORED,
};

// A warp's I x J tile, ne values a thread.  Float tiles are the m16n8 accumulators: a thread holds rows lane / 4 and
// lane / 4 + 8, columns 2 (lane % 4) and the one after.
template <int I_, int J_, typename T, data_layout dl_ = DATA_LAYOUT_I_MAJOR>
struct tile {
    static constexpr int I = I_;
    static constexpr int J = J_;
    static constexpr data_layout dl = dl_;
    static constexpr int ne = I * J / 32;
    T x[ne] = {};

    static __device__ __forceinline__ int get_i(const int l) {
        static_assert(I == 16 && J == 8, "the float tiles here are the m16n8 accumulators");
        return (l / 2) * 8 + int(threadIdx.x) / 4;
    }
    static __device__ __forceinline__ int get_j(const int l) { return 2 * (int(threadIdx.x) % 4) + l % 2; }
};

// Pairs of 16-bit values (half2, nv_bfloat162), J counted in pairs: the A operand of m16n8k16 is a 16 x 8 tile of pairs
// (a thread: rows lane / 4 and + 8, pairs lane % 4 and + 4), the B operand an 8 x 8 one (row lane / 4, pairs lane % 4
// and + 4).
template <int I_, int J_, data_layout dl_>
struct tile<I_, J_, half2, dl_> {
    static constexpr int I = I_;
    static constexpr int J = J_;
    static constexpr data_layout dl = dl_;
    static constexpr int ne = I * J / 32;
    half2 x[ne] = {};

    static __device__ __forceinline__ int get_i(const int l) {
        if constexpr (I == 8) return int(threadIdx.x) / 4;
        else return (l % 2) * 8 + int(threadIdx.x) / 4;
    }
    static __device__ __forceinline__ int get_j(const int l) {
        if constexpr (I == 8) return l * 4 + int(threadIdx.x) % 4;
        else return (l / 2) * 4 + int(threadIdx.x) % 4;
    }
};

template <int I_, int J_, data_layout dl_>
struct tile<I_, J_, nv_bfloat162, dl_> {
    static constexpr int I = I_;
    static constexpr int J = J_;
    static constexpr data_layout dl = dl_;
    static constexpr int ne = I * J / 32;
    nv_bfloat162 x[ne] = {};

    static __device__ __forceinline__ int get_i(const int l) {
        if constexpr (I == 8) return int(threadIdx.x) / 4;
        else return (l % 2) * 8 + int(threadIdx.x) / 4;
    }
    static __device__ __forceinline__ int get_j(const int l) {
        if constexpr (I == 8) return l * 4 + int(threadIdx.x) % 4;
        else return (l / 2) * 4 + int(threadIdx.x) % 4;
    }
};

#if defined(__HIPCC__)
// AMD Wave32 WMMA 16x16x16 accumulator tile (J-major: lane & 15 selects column, wmma_d_row selects row).
template <>
struct tile<16, 16, float, DATA_LAYOUT_J_MAJOR> {
    static constexpr int I = 16;
    static constexpr int J = 16;
    static constexpr data_layout dl = DATA_LAYOUT_J_MAJOR;
    static constexpr int ne = 8;
    float x[ne] = {};

    static __device__ __forceinline__ int get_i(const int l) {
        return strata::kernels::hip_unsloth::wmma_d_row(l, int(threadIdx.x) >> 4);
    }
    static __device__ __forceinline__ int get_j(const int l) {
        GGML_UNUSED_VARS(l);
        return int(threadIdx.x) & 15;
    }
};

// RDNA3 (gfx11*): mirrored 16-element BF16 operand fragment (8 nv_bfloat162 pairs per lane, lanes 16..31 duplicate 0..15).
template <>
struct tile<16, 8, nv_bfloat162, DATA_LAYOUT_I_MAJOR_MIRRORED> {
    static constexpr int I = 16;
    static constexpr int J = 8;
    static constexpr data_layout dl = DATA_LAYOUT_I_MAJOR_MIRRORED;
    static constexpr int ne = 8;
    nv_bfloat162 x[ne] = {};

    static __device__ __forceinline__ int get_i(const int l) {
        GGML_UNUSED_VARS(l);
        return int(threadIdx.x) & 15;
    }
    static __device__ __forceinline__ int get_j(const int l) { return l; }
};

// RDNA4 (gfx1200/1201): non-duplicated 8-element BF16 operand fragment (4 nv_bfloat162 pairs per lane;
// lane half hi = lane >> 4 supplies k = 8*hi .. 8*hi + 7).
template <>
struct tile<16, 8, nv_bfloat162, DATA_LAYOUT_I_MAJOR> {
    static constexpr int I = 16;
    static constexpr int J = 8;
    static constexpr data_layout dl = DATA_LAYOUT_I_MAJOR;
    static constexpr int ne = 4;
    nv_bfloat162 x[ne] = {};

    static __device__ __forceinline__ int get_i(const int l) {
        GGML_UNUSED_VARS(l);
        return int(threadIdx.x) & 15;
    }
    static __device__ __forceinline__ int get_j(const int l) { return 4 * (int(threadIdx.x) >> 4) + l; }
};

// D += A * B^T on AMD Wave32 WMMA: A 16x16 BF16, B 16x16 BF16 (passed as transpose), D 16x16 FP32.
template <data_layout dl_ab>
static __device__ __forceinline__ void mma(tile<16, 16, float, DATA_LAYOUT_J_MAJOR>& D,
                                           const tile<16, 8, nv_bfloat162, dl_ab>& A,
                                           const tile<16, 8, nv_bfloat162, dl_ab>& B) {
#if STRATA_HIP_UNSLOTH_HAS_WMMA
    using Traits = strata::kernels::hip_unsloth::WmmaWave32<__bf16>;
    static_assert(sizeof(A.x) == sizeof(typename Traits::frag_t), "A fragment size mismatch");
    static_assert(sizeof(B.x) == sizeof(typename Traits::frag_t), "B fragment size mismatch");
    static_assert(sizeof(D.x) == sizeof(strata::kernels::hip_unsloth::f32x8_t), "D fragment size mismatch");
    const auto a_frag = __builtin_bit_cast(typename Traits::frag_t, A.x);
    const auto b_frag = __builtin_bit_cast(typename Traits::frag_t, B.x);
    auto d_frag = __builtin_bit_cast(strata::kernels::hip_unsloth::f32x8_t, D.x);
    d_frag = Traits::mma(a_frag, b_frag, d_frag);
#pragma unroll
    for (int i = 0; i < 8; ++i) D.x[i] = d_frag[i];
#else
    GGML_UNUSED_VARS(D, A, B);
    NO_DEVICE_CODE;
#endif
}
#endif  // defined(__HIPCC__)

// D += A B on the tensor cores: A 16 x 16 BF16 (row), B 16 x 8 BF16 given as its transpose (col), D FP32.
static __device__ __forceinline__ void mma(tile<16, 8, float>& D, const tile<16, 8, nv_bfloat162>& A,
                                           const tile<8, 8, nv_bfloat162>& B) {
#if defined(AMPERE_MMA_AVAILABLE)
    const int* a = reinterpret_cast<const int*>(A.x);
    const int* b = reinterpret_cast<const int*>(B.x);
    int* d = reinterpret_cast<int*>(D.x);
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
        "{%0, %1, %2, %3};"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#else
    GGML_UNUSED_VARS(D, A, B);
    NO_DEVICE_CODE;
#endif
}

}  // namespace ggml_cuda_mma
