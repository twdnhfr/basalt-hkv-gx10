// One block per interleaved FP16 [K,V] cell. Keep the original group's
// absolute peak so exporting and importing a page does not compound error.
#include "basalt/models/museglimmer/kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <stdexcept>

namespace basalt::models::museglimmer {
namespace {

constexpr int values = kHkvCellBytes / 2;
constexpr int lanes = kKvGroup / 4;
static_assert(values == 512 && lanes == 16 && kHkvPackedCell * kHkvPage == 36 * 1024);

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
}  // namespace

void hkv_seal_i8(SegKv c, void* packed, int count, void* stream) {
    launch<true>(c, static_cast<uint8_t*>(packed), count, stream);
}
void hkv_load_i8(SegKv c, const void* packed, int count, void* stream) {
    launch<false>(c, static_cast<uint8_t*>(const_cast<void*>(packed)), count, stream);
}
}  // namespace basalt::models::museglimmer
