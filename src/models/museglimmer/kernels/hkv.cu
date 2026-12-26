// Exact prompt probes and the min/max page index for subsequent HorizonKV retrieval.
#include "basalt/models/museglimmer/kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <stdexcept>
#include <string>

namespace basalt::models::museglimmer {
namespace {

constexpr int HD = kHeadDim;
constexpr int KV = 2;
void check(const char* op) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("museglimmer ") + op + ": " + cudaGetErrorString(e));
}

__device__ __forceinline__ void build_box(SegKv kv, int page, int h, int d) {
    const auto* k = static_cast<const __half*>(kv.k);
    float lo = INFINITY, hi = -INFINITY;
#pragma unroll 8
    for (int j = 0; j < kHkvPage; ++j) {
        const auto row = kv_elem(kv.cs, page * kHkvPage + j, KV, h, HD, 2);
        const float x = __half2float(k[row + d]);
        lo = fminf(lo, x);
        hi = fmaxf(hi, x);
    }
    auto* box = static_cast<__half*>(kv.boxes) + (page * KV + h) * 2 * HD;
    box[d] = __float2half_rn(lo);
    box[HD + d] = __float2half_rn(hi);
}

__global__ void index_kernel(SegKv kv, int first) {
    build_box(kv, first + blockIdx.x, blockIdx.y, threadIdx.x);
}

__device__ __forceinline__ void dot8(float (&c)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// Each warp observes a different recent query. Stage a page's real keys once for all of
// them. Subsequent refreshes use only the two bounds still in memory.
template <bool Boxes, bool Dual = false>
__device__ void probe_page(SegKv kv, int pages, int qrows, float* scores, __half* sm, int page, int h, int sample, int lane) {
    constexpr int ld = HD + 8;
    const int g = lane >> 2, t = lane & 3;
    if constexpr (!Boxes) {
        for (int i = sample * 32 + lane; i < kHkvPage * HD / 8; i += kHkvProbeSamples * 32) {
            const int j = i / (HD / 8), d = i % (HD / 8) * 8;
            const auto* key = static_cast<const __half*>(kv.k) + kv_elem(kv.cs, page * kHkvPage + j, KV, h, HD, 2);
            *reinterpret_cast<uint4*>(sm + j * ld + d) = *reinterpret_cast<const uint4*>(key + d);
        }
        __syncthreads();
    }
    const int samples = min(qrows, Dual ? kHkvProbeSamples / 2 : kHkvProbeSamples);
    if (sample >= samples) return;
    const int row = ((sample + 1) * qrows - 1) / samples;
    const float* q = kv.probes + (row * kMaxHeads + 16 * h) * HD;
    float* dest = scores + (sample * pages + page) * kMaxHeads + 16 * h;
    if constexpr (Boxes) {
        const auto* b = static_cast<const __half*>(kv.boxes) + (page * KV + h) * 2 * HD;
        const int head = lane / 2;
        float s = 0.f, center = 0.f;
        for (int d = lane % 2; d < HD; d += 2) {
            const float x = q[head * HD + d];
            s += x * __half2float(b[d + (x >= 0.f ? HD : 0)]);
            if constexpr (Dual)
                center += x * (.5f * (__half2float(b[d]) + __half2float(b[HD + d])));
        }
        s += __shfl_xor_sync(0xffffffffu, s, 1);
        if (!(lane & 1)) dest[head] = s;
        if constexpr (Dual) {
            center += __shfl_xor_sync(0xffffffffu, center, 1);
            if (!(lane & 1)) dest[samples * pages * kMaxHeads + head] = center;
        }
    } else {
        unsigned qf[HD / 16][4];
#pragma unroll
        for (int d = 0; d < HD / 16; ++d)
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int head = g + 8 * (j & 1);
                const auto v = *reinterpret_cast<const float2*>(q + head * HD + d * 16 + 2 * t + (j >> 1) * 8);
                const __half2 p = __floats2half2_rn(v.x, v.y);
                qf[d][j] = *reinterpret_cast<const unsigned*>(&p);
            }
        float mx[2] = {-INFINITY, -INFINITY};
        for (int j = 0; j < kHkvPage; j += 8) {
            float z[4] = {};
#pragma unroll
            for (int d = 0; d < HD / 16; ++d) {
                const auto* k = reinterpret_cast<const unsigned*>(sm + (j + g) * ld + 16 * d + 2 * t);
                dot8(z, qf[d], k[0], k[4]);
            }
            mx[0] = fmaxf(mx[0], fmaxf(z[0], z[1]));
            mx[1] = fmaxf(mx[1], fmaxf(z[2], z[3]));
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            float x = fmaxf(mx[i], __shfl_xor_sync(0xffffffffu, mx[i], 1));
            x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, 2));
            if (!t) dest[g + 8 * i] = x;
        }
    }
}

template <bool Boxes, bool Dual = false>
__global__ void probe_kernel(SegKv kv, int pages, int qrows, float* scores) {
    extern __shared__ __align__(16) unsigned char storage[];
    probe_page<Boxes, Dual>(kv, pages, qrows, scores, reinterpret_cast<__half*>(storage), blockIdx.x, blockIdx.y,
                            threadIdx.x / 32, threadIdx.x & 31);
}
}  // namespace

void hkv_index(SegKv kv, int first_page, int pages, void* stream) {
    if (pages <= 0) return;
    if (!kv.boxes || !kv.k || first_page < 0 || (int64_t) first_page + pages > kv.cap / kHkvPage)
        throw std::invalid_argument("museglimmer hkv: invalid index range");
    index_kernel<<<dim3((unsigned) pages, KV), HD, 0, (cudaStream_t) stream>>>(kv, first_page);
    check("hkv_index");
}

void hkv_probe(SegKv kv, int pages, int probe_rows, bool boxes, float* scores, void* stream) {
    if (!kv.probes || !scores || !kv.k || (boxes && !kv.boxes) || pages < 1 || pages > kv.cap / kHkvPage ||
        probe_rows < 1 || probe_rows > kHkvProbeRows)
        throw std::invalid_argument("museglimmer hkv: invalid observation shape");
    const dim3 grid(pages, KV);
    if (boxes)
        probe_kernel<true><<<grid, 32 * min(probe_rows, kHkvProbeSamples), 0, (cudaStream_t) stream>>>(kv, pages, probe_rows, scores);
    else
        probe_kernel<false><<<grid, 32 * kHkvProbeSamples, kHkvPage * (HD + 8) * 2, (cudaStream_t) stream>>>(kv, pages, probe_rows, scores);
    check("hkv_probe");
}

void hkv_dual_probe(SegKv kv, int pages, int probe_rows, float* scores, void* stream) {
    if (!kv.probes || !scores || !kv.boxes || pages < 1 || pages > kv.cap / kHkvPage ||
        probe_rows < 1 || probe_rows > kHkvProbeRows)
        throw std::invalid_argument("museglimmer hkv: invalid dual observation shape");
    const int threads = 32 * min(probe_rows, kHkvProbeSamples / 2);
    probe_kernel<true, true><<<dim3((unsigned) pages, KV), threads, 0, (cudaStream_t) stream>>>(kv, pages, probe_rows, scores);
    check("hkv_dual_probe");
}

}  // namespace basalt::models::museglimmer
