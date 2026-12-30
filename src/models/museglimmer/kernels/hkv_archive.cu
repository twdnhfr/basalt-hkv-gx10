// Archive codecs:
// - INT8 per-64-group peak-scaled (36 KiB/page)
// - HKV v0.9.0 Mean-Centered Walsh-Hadamard 4-bit Lloyd-Max (20 KiB/page, 5 x 4 KiB sectors)
#include "basalt/models/museglimmer/kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <stdexcept>

namespace basalt::models::museglimmer {
namespace {

constexpr int values = kHkvCellBytes / 2;
constexpr int lanes = kKvGroup / 4;
static_assert(values == 512 && lanes == 16 && kHkvPackedCell * kHkvPage == 36 * 1024);
static_assert(kHkvWht4Cell * kHkvPage == 20 * 1024 && (kHkvWht4Cell * kHkvPage) % 4096 == 0);

// Exact N(0,1) 4-bit Lloyd-Max centroids and decision thresholds from ashhart/HKV v0.9.0 (hkv_wht.zig).
__constant__ float kWht4Centroids[16] = {
    -2.732589f, -2.069015f, -1.618048f, -1.256157f,
    -0.942343f, -0.656756f, -0.388049f, -0.128400f,
     0.128400f,  0.388049f,  0.656756f,  0.942343f,
     1.256157f,  1.618048f,  2.069015f,  2.732589f
};

__constant__ float kWht4Thresh[15] = {
    -2.400802f,  -1.8435315f, -1.4371025f, -1.099250f,
    -0.7995495f, -0.5224025f, -0.2582245f,  0.0f,
     0.2582245f,  0.5224025f,  0.7995495f,  1.099250f,
     1.4371025f,  1.8435315f,  2.400802f
};

__device__ __forceinline__ float rademacher_sign(uint64_t seed, uint32_t idx) {
    uint64_t z = seed + (uint64_t) idx * 0x9E3779B97F4A7C15ULL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z = z ^ (z >> 31);
    return (z & 1ULL) ? -1.0f : 1.0f;
}

__device__ __forceinline__ float wht_warp_sum(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// Self-inverse normalized 128-point Fast Walsh-Hadamard Transform across one warp (4 consecutive dims/lane).
__device__ __forceinline__ void fwht128_warp(float (&v)[4], int lane) {
    const float a = v[0] + v[1], b = v[0] - v[1];
    const float c = v[2] + v[3], d = v[2] - v[3];
    v[0] = a + c; v[2] = a - c;
    v[1] = b + d; v[3] = b - d;
#pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
        const bool hi = (lane & mask) != 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float other = __shfl_xor_sync(0xffffffffu, v[i], mask);
            v[i] = hi ? (other - v[i]) : (v[i] + other);
        }
    }
    constexpr float inv_sqrt128 = 0.08838834764831844f;
#pragma unroll
    for (int i = 0; i < 4; ++i) v[i] *= inv_sqrt128;
}

__device__ __forceinline__ uint32_t quant_lloyd4(float z) {
    int lo = 0;
    if (z >= kWht4Thresh[7]) lo += 8;
    if (z >= kWht4Thresh[lo + 3]) lo += 4;
    if (z >= kWht4Thresh[lo + 1]) lo += 2;
    if (z >= kWht4Thresh[lo]) lo += 1;
    return (uint32_t) lo;
}

template<bool Seal>
__device__ __forceinline__ void convert(uint8_t* cell, uint8_t* record, int lane) {
    auto* fp = reinterpret_cast<__half*>(cell) + 4 * lane;
    auto* codes = reinterpret_cast<uint32_t*>(record) + lane;
    auto* slot = reinterpret_cast<uint64_t*>(record + values) + lane / lanes;
    float peak;
    uint32_t bits;
    if constexpr (Seal) {
        float x[4];
        peak = 0.f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            x[j] = __half2float(fp[j]);
            peak = fmaxf(peak, fabsf(x[j]));
        }
#pragma unroll
        for (int off = 1; off < lanes; off *= 2)
            peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, off, lanes));
        if (lane % lanes == 0) *slot = __half_as_ushort(__float2half_rn(peak));
        bits = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int code = peak > 0.f ? __float2int_rn(__fdiv_rn(x[j] * 127.f, peak)) : 0;
            bits |= (uint32_t) (uint8_t) max(-127, min(127, code)) << (8 * j);
        }
        *codes = bits;
    } else {
        peak = __half2float(__ushort_as_half((unsigned short) *slot));
        bits = *codes;
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int8_t code = (int8_t) (bits >> (j * 8));
        fp[j] = __float2half_rn(__fdiv_rn(peak * (float) code, 127.f));
    }
}

template<bool Seal>
__global__ void convert_kernel(uint8_t* base, int64_t stride, uint8_t* packed) {
    convert<Seal>(base + blockIdx.x * stride, packed + (size_t) blockIdx.x * kHkvPackedCell, threadIdx.x);
}

template<bool Seal>
void launch(SegKv c, uint8_t* packed, int count, void* stream) {
    if (!c.k || !packed || count < 1 || count > c.cap || c.cs < kHkvCellBytes || c.cs % 2 ||
        (uintptr_t) packed % 8 || (uintptr_t) c.k % 2)
        throw std::invalid_argument("museglimmer: invalid archive codec layout");
    convert_kernel<Seal><<<count, values / 4, 0, (cudaStream_t) stream>>>((uint8_t*) c.k, c.cs, packed);
    if (const auto e = cudaGetLastError(); e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}

// Compute per-layer [K0, K1, V0, V1][128] mean over `count` cells in FP64 for exact reproducibility.
__global__ void mean_init_kernel(const uint8_t* k_base, const uint8_t* v_base, int64_t ks, int64_t vs,
                                 int count, float* mean_out) {
    const int vec = (int) blockIdx.x;   // 0=K0, 1=K1, 2=V0, 3=V1
    const int d = (int) threadIdx.x;
    const bool is_v = vec >= 2;
    const int h = vec & 1;
    const uint8_t* base = is_v ? v_base : k_base;
    const int64_t stride = is_v ? vs : ks;
    double sum = 0.0;
    for (int i = 0; i < count; ++i) {
        const auto* row = reinterpret_cast<const __half*>(base + (int64_t) i * stride) + h * kHeadDim;
        sum += (double) __half2float(row[d]);
    }
    mean_out[vec * kHeadDim + d] = (float) (sum / (double) count);
}

// One block (4 warps = 128 threads) per cell: warp 0..3 = K0, K1, V0, V1.
// Zero shared memory, zero syncthreads; seal writes exact reconstructed FP16 back to the cell.
template <bool Seal>
__global__ void __launch_bounds__(128) wht4_kernel(uint8_t* k_base, uint8_t* v_base, int64_t ks, int64_t vs,
                                                   uint8_t* packed, const float* mean) {
    const int tid = (int) threadIdx.x;
    const int vec = tid >> 5;           // 0=K0, 1=K1, 2=V0, 3=V1
    const int lane = tid & 31;
    const bool is_v = vec >= 2;
    const int h = vec & 1;

    uint8_t* record = packed + (size_t) blockIdx.x * kHkvWht4Cell;
    auto* fp = reinterpret_cast<__half*>((is_v ? v_base : k_base) + (int64_t) blockIdx.x * (is_v ? vs : ks)) +
               h * kHeadDim + 4 * lane;
    auto* code_slot = reinterpret_cast<uint16_t*>(record + vec * 64 + 2 * lane);
    auto* scale_slot = reinterpret_cast<uint16_t*>(record + 256) + vec;

    float sign[4], mu[4];
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        const uint32_t idx = (uint32_t) (vec * kHeadDim + 4 * lane + c);
        sign[c] = rademacher_sign(kHkvWht4Seed, idx);
        mu[c] = mean ? mean[idx] : 0.f;
    }

    float sigma;
    uint32_t q[4];
    if constexpr (Seal) {
        float y[4];
#pragma unroll
        for (int c = 0; c < 4; ++c) y[c] = (__half2float(fp[c]) - mu[c]) * sign[c];
        fwht128_warp(y, lane);
        float ss = y[0] * y[0] + y[1] * y[1] + y[2] * y[2] + y[3] * y[3];
        ss = wht_warp_sum(ss);
        const __half sh = __float2half_rn(sqrtf(ss * (1.0f / (float) kHeadDim)));
        sigma = __half2float(sh);
        if (lane == 0) *scale_slot = __half_as_ushort(sh);
        const float inv = sigma > 0.f ? 1.0f / sigma : 0.f;
#pragma unroll
        for (int c = 0; c < 4; ++c) q[c] = sigma > 0.f ? quant_lloyd4(y[c] * inv) : 7u;
        *code_slot = (uint16_t) (q[0] | (q[1] << 4) | (q[2] << 8) | (q[3] << 12));
        if (tid < 14) reinterpret_cast<uint32_t*>(record + 264)[tid] = 0u;
    } else {
        sigma = __half2float(__ushort_as_half(*scale_slot));
        const uint16_t bits = *code_slot;
#pragma unroll
        for (int c = 0; c < 4; ++c) q[c] = (bits >> (4 * c)) & 0xFu;
    }

    float y_hat[4];
#pragma unroll
    for (int c = 0; c < 4; ++c) y_hat[c] = sigma * kWht4Centroids[q[c]];
    fwht128_warp(y_hat, lane);
#pragma unroll
    for (int c = 0; c < 4; ++c) fp[c] = __float2half_rn(y_hat[c] * sign[c] + mu[c]);
}

template <bool Seal>
void launch_wht4(SegKv c, uint8_t* packed, const float* mean, int count, void* stream) {
    if (!c.k || !c.v || !packed || count < 1 || count > c.cap || (uintptr_t) packed % 8 ||
        (uintptr_t) c.k % 2 || (uintptr_t) c.v % 2)
        throw std::invalid_argument("museglimmer: invalid wht4 codec layout");
    const int64_t ks = c.cs ? c.cs : (int64_t) (2 * kHeadDim * sizeof(__half));
    const int64_t vs = c.vcs ? c.vcs : (int64_t) (2 * kHeadDim * sizeof(__half));
    if (ks % 2 || vs % 2) throw std::invalid_argument("museglimmer: unaligned wht4 cell stride");
    wht4_kernel<Seal><<<count, 128, 0, (cudaStream_t) stream>>>(
        static_cast<uint8_t*>(c.k), static_cast<uint8_t*>(c.v), ks, vs, packed, mean);
    if (const auto e = cudaGetLastError(); e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}

}  // namespace

void hkv_seal_i8(SegKv c, void* packed, int count, void* stream) {
    launch<true>(c, static_cast<uint8_t*>(packed), count, stream);
}
void hkv_load_i8(SegKv c, const void* packed, int count, void* stream) {
    launch<false>(c, static_cast<uint8_t*>(const_cast<void*>(packed)), count, stream);
}

void hkv_mean_init(SegKv c, int count, float* mean_out, void* stream) {
    if (!c.k || !c.v || !mean_out || count < 1 || count > c.cap)
        throw std::invalid_argument("museglimmer: invalid wht4 mean layout");
    const int64_t ks = c.cs ? c.cs : (int64_t) (2 * kHeadDim * sizeof(__half));
    const int64_t vs = c.vcs ? c.vcs : (int64_t) (2 * kHeadDim * sizeof(__half));
    mean_init_kernel<<<4, kHeadDim, 0, (cudaStream_t) stream>>>(
        static_cast<const uint8_t*>(c.k), static_cast<const uint8_t*>(c.v), ks, vs, count, mean_out);
    if (const auto e = cudaGetLastError(); e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}

void hkv_seal_wht4(SegKv c, void* packed, const float* mean, int count, void* stream) {
    launch_wht4<true>(c, static_cast<uint8_t*>(packed), mean, count, stream);
}
void hkv_load_wht4(SegKv c, const void* packed, const float* mean, int count, void* stream) {
    launch_wht4<false>(c, static_cast<uint8_t*>(const_cast<void*>(packed)), mean, count, stream);
}

}  // namespace basalt::models::museglimmer
