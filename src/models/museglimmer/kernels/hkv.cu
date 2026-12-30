// Exact prompt probes, min/max page index, and HKV v0.9.0 Moment-Box index + Zero-Drop Value Moment Residuals.
#include "basalt/models/museglimmer/kernels.hpp"
#include "basalt/kernels/pdl.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>

namespace basalt::models::museglimmer {
namespace {

namespace bk = basalt::kernels;

constexpr int HD = kHeadDim;
constexpr int KV = 2;
constexpr int kResChunks = 32;
constexpr int kResRowGroup = 8;
constexpr int kResTile = 32;
constexpr int kResLd = HD + 8;
constexpr float kLog2e = 1.4426950408889634f;
constexpr float kLn2 = 0.6931471805599453f;

__device__ __forceinline__ unsigned res_smem_u32(const void* p) { return (unsigned) __cvta_generic_to_shared(p); }
__device__ __forceinline__ void res_ldsm_x4(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(res_smem_u32(p)));
}
__device__ __forceinline__ void res_ldsm_x4_t(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(res_smem_u32(p)));
}
__device__ __forceinline__ void res_mma16816(float (&c)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ unsigned res_pack_h2(float lo, float hi) {
    const __half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<const unsigned*>(&h);
}
__device__ __forceinline__ float res_quad_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    return fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
}
__device__ __forceinline__ float res_quad_sum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v + __shfl_xor_sync(0xffffffffu, v, 2);
}

void check(const char* op) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("museglimmer ") + op + ": " + cudaGetErrorString(e));
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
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

// HKV v0.9.0 Moment-Box builder: computes outward-ceiling k_scale, quantized k_min/k_max/k_mu,
// value centroid v_bar + v_scale, and upper Euclidean ball radii r_k, rho_v in two passes (second pass from SMEM).
__global__ void __launch_bounds__(HD) moment_index_kernel(SegKv kv, int first_page, int64_t cell_base) {
    __shared__ __half sm_k[kHkvPage][HD];
    __shared__ __half sm_v[kHkvPage][HD];
    __shared__ float k_hat[HD];
    __shared__ float v_hat[HD];
    __shared__ float wbuf[4];
    __shared__ float wbuf2[4];
    __shared__ float s_k_sm, s_v_sm;

    const int page = first_page + (int) blockIdx.x;
    const int h = (int) blockIdx.y;
    const int d = (int) threadIdx.x;
    const int warp = d >> 5, lane = d & 31;

    auto* base = static_cast<uint8_t*>(kv.boxes);
    const auto* hdr = reinterpret_cast<const HkvMomentHeader*>(base);
    auto* c_out = reinterpret_cast<HkvCentroid*>(base + hdr->off_centroids) + ((size_t) page * KV + h);
    auto* b_out = reinterpret_cast<HkvBounds*>(base + hdr->off_bounds) + ((size_t) page * KV + h);

    const auto* k_ptr = static_cast<const __half*>(kv.k);
    const auto* v_ptr = static_cast<const __half*>(kv.v);
    float lo = INFINITY, hi = -INFINITY, k_sum = 0.f, v_sum = 0.f;
#pragma unroll 4
    for (int j = 0; j < kHkvPage; ++j) {
        const int64_t cell = cell_base + (int64_t) blockIdx.x * kHkvPage + j;
        const __half kh = k_ptr[kv_elem(kv.cs, cell, KV, h, HD, 2) + d];
        const __half vh = v_ptr[kv_elem(kv.vcs, cell, KV, h, HD, 2) + d];
        sm_k[j][d] = kh;
        sm_v[j][d] = vh;
        const float kf = __half2float(kh);
        const float vf = __half2float(vh);
        lo = fminf(lo, kf);
        hi = fmaxf(hi, kf);
        k_sum += kf;
        v_sum += vf;
    }
    const float k_mean = k_sum * (1.0f / (float) kHkvPage);
    const float v_mean = v_sum * (1.0f / (float) kHkvPage);

    const float km = warp_max(fmaxf(fabsf(lo), fabsf(hi)));
    const float vm = warp_max(fabsf(v_mean));
    if (lane == 0) {
        wbuf[warp] = km;
        wbuf2[warp] = vm;
    }
    __syncthreads();

    if (d == 0) {
        const float k_absmax = fmaxf(fmaxf(wbuf[0], wbuf[1]), fmaxf(wbuf[2], wbuf[3]));
        const float v_absmax = fmaxf(fmaxf(wbuf2[0], wbuf2[1]), fmaxf(wbuf2[2], wbuf2[3]));
        auto ceil_scale = [](float amax, float& out_f) -> uint16_t {
            if (amax <= 0.f) {
                out_f = 0.f;
                return 0u;
            }
            __half h16 = __float2half_ru(__fdiv_ru(amax, 127.0f));
            float sf = __half2float(h16);
            if (sf * 127.0f < amax && __half_as_ushort(h16) < 0x7bffu) {
                h16 = __ushort_as_half(__half_as_ushort(h16) + 1u);
                sf = __half2float(h16);
            }
            out_f = sf;
            return __half_as_ushort(h16);
        };
        float sk = 0.f, sv = 0.f;
        c_out->k_scale = ceil_scale(k_absmax, sk);
        c_out->v_scale = ceil_scale(v_absmax, sv);
        c_out->n_tok = (uint16_t) kHkvPage;
        c_out->pad[0] = c_out->pad[1] = c_out->pad[2] = 0u;
        s_k_sm = sk;
        s_v_sm = sv;
    }
    __syncthreads();

    const float s_k = s_k_sm, s_v = s_v_sm;
    int q_lo = 0, q_hi = 0, q_mu = 0;
    if (s_k > 0.f) {
        q_lo = max(-127, min(127, (int) floorf(lo / s_k)));
        while (q_lo > -127 && s_k * (float) q_lo > lo) --q_lo;
        q_hi = max(-127, min(127, (int) ceilf(hi / s_k)));
        while (q_hi < 127 && s_k * (float) q_hi < hi) ++q_hi;
        q_mu = max(q_lo, min(q_hi, max(-127, min(127, __float2int_rn(k_mean / s_k)))));
    }
    const int q_vb = s_v > 0.f ? max(-127, min(127, __float2int_rn(v_mean / s_v))) : 0;
    c_out->k_mu[d] = (int8_t) q_mu;
    c_out->v_bar[d] = (int8_t) q_vb;
    b_out->k_min[d] = (int8_t) q_lo;
    b_out->k_max[d] = (int8_t) q_hi;
    k_hat[d] = s_k * (float) q_mu;
    v_hat[d] = s_v * (float) q_vb;
    __syncthreads();

    // Pass 2: 4 warps each process 16 tokens; 32 lanes * 4 dims cover HD = 128 without extra syncthreads.
    float max_dk2 = 0.f, max_dv2 = 0.f;
    float kh4[4], vh4[4];
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        kh4[c] = k_hat[4 * lane + c];
        vh4[c] = v_hat[4 * lane + c];
    }
    for (int j = warp; j < kHkvPage; j += 4) {
        float dk2 = 0.f, dv2 = 0.f;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const float dk = __half2float(sm_k[j][4 * lane + c]) - kh4[c];
            const float dv = __half2float(sm_v[j][4 * lane + c]) - vh4[c];
            dk2 += dk * dk;
            dv2 += dv * dv;
        }
        max_dk2 = fmaxf(max_dk2, warp_sum(dk2));
        max_dv2 = fmaxf(max_dv2, warp_sum(dv2));
    }
    if (lane == 0) {
        wbuf[warp] = max_dk2;
        wbuf2[warp] = max_dv2;
    }
    __syncthreads();
    if (d == 0) {
        auto ceil_radius = [](float d2) -> uint16_t {
            if (d2 <= 0.f) return 0u;
            float r = sqrtf(d2) * (1.0f + 2e-6f);
            if (r > 65504.f) r = 65504.f;
            return __half_as_ushort(__float2half_ru(r));
        };
        c_out->r_k = ceil_radius(fmaxf(fmaxf(wbuf[0], wbuf[1]), fmaxf(wbuf[2], wbuf[3])));
        c_out->rho_v = ceil_radius(fmaxf(fmaxf(wbuf2[0], wbuf2[1]), fmaxf(wbuf2[2], wbuf2[3])));
    }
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

// HKV v0.9.0 Theorem 1 Box-cap-Ball probe over Moment-Boxes (and optional true centroid channel).
template <bool Dual>
__global__ void moment_probe_kernel(SegKv kv, int pages, int qrows, float* scores) {
    const int page = (int) blockIdx.x;
    const int h = (int) blockIdx.y;
    const int sample = (int) (threadIdx.x >> 5);
    const int lane = (int) (threadIdx.x & 31);
    const int samples = min(qrows, Dual ? kHkvProbeSamples / 2 : kHkvProbeSamples);
    if (sample >= samples) return;

    const auto* base = static_cast<const uint8_t*>(kv.boxes);
    const auto* hdr = reinterpret_cast<const HkvMomentHeader*>(base);
    const auto& cen = reinterpret_cast<const HkvCentroid*>(base + hdr->off_centroids)[(size_t) page * KV + h];
    const auto& bnd = reinterpret_cast<const HkvBounds*>(base + hdr->off_bounds)[(size_t) page * KV + h];

    const int row = ((sample + 1) * qrows - 1) / samples;
    const float* q = kv.probes + ((size_t) row * kMaxHeads + 16 * h) * HD;
    float* dest = scores + ((size_t) sample * pages + page) * kMaxHeads + 16 * h;

    const int head = lane >> 1;
    float dot_box = 0.f, dot_mu = 0.f, q2 = 0.f, nm2 = 0.f, na2 = 0.f;
    for (int d = lane & 1; d < HD; d += 2) {
        const float x = q[head * HD + d];
        const float kmin = (float) bnd.k_min[d];
        const float kmax = (float) bnd.k_max[d];
        const float kmu = (float) cen.k_mu[d];
        dot_box += x * (x >= 0.f ? kmax : kmin);
        dot_mu += x * kmu;
        q2 += x * x;
        nm2 += kmu * kmu;
        const float ka = fmaxf(fabsf(kmin), fabsf(kmax));
        na2 += ka * ka;
    }
    dot_box += __shfl_xor_sync(0xffffffffu, dot_box, 1);
    dot_mu  += __shfl_xor_sync(0xffffffffu, dot_mu, 1);
    q2      += __shfl_xor_sync(0xffffffffu, q2, 1);
    nm2     += __shfl_xor_sync(0xffffffffu, nm2, 1);
    na2     += __shfl_xor_sync(0xffffffffu, na2, 1);
    if (!(lane & 1)) {
        constexpr float c_d = (float) (HD + 4) * (1.0f / 4194304.0f);  // (d + 4) * 2^-22
        const float s_k = __half2float(__ushort_as_half(cen.k_scale));
        const float r_k = __half2float(__ushort_as_half(cen.r_k));
        const float qn = sqrtf(q2);
        const float u_box = s_k * dot_box + c_d * qn * s_k * sqrtf(na2);
        const float u_ball = s_k * dot_mu + qn * r_k + c_d * qn * s_k * sqrtf(nm2);
        dest[head] = fminf(u_box, u_ball);
        if constexpr (Dual) dest[(size_t) samples * pages * kMaxHeads + head] = s_k * dot_mu;
    }
}

// ---- Zero-Drop Value Moment Residuals (2-stage split-P scan using a.scratch before attn_chunks)

struct ResArgs {
    const float* q;
    float* scratch;
    const void* boxes[bk::kWindowSegsMax];
    uint8_t grp_r0[kBatchRows];
    uint8_t grp_rn[kBatchRows];
    uint8_t grp_seg[kBatchRows];
    int n_head;
    int n_kv;
};
static_assert(sizeof(ResArgs) <= 4096);

__host__ __device__ __forceinline__ size_t res_ml_off(int rows, int n_head) {
    return (size_t) rows * n_head * kResChunks * HD;
}

// Stage 1: Tensor-Core Flash-Decode over pruned page moments.
// grid (ngrp, kResChunks, n_kv), block 256 (8 warps = up to 8 rows/block, 1 warp/row over all 16 GQA heads).
// Tiles 32 pruned HkvCentroids into SMEM once for all 8 rows and uses m16n8k16 MMA + tiled exp2f softmax.
__global__ void __launch_bounds__(256) moment_residual_chunks_kernel(ResArgs a, int rows) {
    constexpr int KS = HD / 16, NT = HD / 8;
    __shared__ __half sm_k[kResTile][kResLd];
    __shared__ __half sm_v[kResTile][kResLd];
    __shared__ float sm_logn[kResTile];

    const int grp = (int) blockIdx.x;
    const int ch = (int) blockIdx.y;
    const int h = (int) blockIdx.z;
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, t = lane & 3;

    const int r0 = (int) a.grp_r0[grp];
    const int rn = (int) a.grp_rn[grp];
    const int seg = (int) a.grp_seg[grp];
    const int G = a.n_head / a.n_kv;

    const auto* base = static_cast<const uint8_t*>(a.boxes[seg]);
    const auto* hdr = base ? reinterpret_cast<const HkvMomentHeader*>(base) : nullptr;
    const int n_pruned = hdr ? hdr->n_pruned : 0;
    const int p0 = n_pruned > 0 ? (int) ((int64_t) ch * n_pruned / kResChunks) : 0;
    const int p1 = n_pruned > 0 ? (int) ((int64_t) (ch + 1) * n_pruned / kResChunks) : 0;

    if (p0 >= p1) {
        if (warp < rn && t == 0) {
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const int rr = g + 8 * e;
                if (rr >= G) continue;
                const int qh = h * G + rr;
                const size_t at = ((size_t) (r0 + warp) * a.n_head + qh) * kResChunks + ch;
                *reinterpret_cast<float2*>(a.scratch + res_ml_off(rows, a.n_head) + 2 * at) = make_float2(-INFINITY, 0.f);
            }
        }
        return;
    }

    const auto* centroids = reinterpret_cast<const HkvCentroid*>(base + hdr->off_centroids);
    const auto* pruned = reinterpret_cast<const int32_t*>(base + hdr->off_pruned);

    const bool wact = warp < rn;
    const int r = wact ? r0 + warp : r0;
    bool rok[2];
    int rhead[2];
#pragma unroll
    for (int e = 0; e < 2; ++e) {
        const int rr = g + 8 * e;
        rok[e] = rr < G;
        rhead[e] = h * G + (rok[e] ? rr : 0);
    }

    // Load Q into m16n8k16 A-fragments once per active warp.
    unsigned qf[KS][4];
    if (wact) {
#pragma unroll
        for (int ks = 0; ks < KS; ++ks) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int qh = rhead[j & 1];
                const float2 v = *reinterpret_cast<const float2*>(
                    a.q + ((size_t) r * a.n_head + qh) * HD + ks * 16 + 2 * t + (j >> 1) * 8);
                qf[ks][j] = res_pack_h2(v.x, v.y);
            }
        }
    }

    float o[NT][4];
#pragma unroll
    for (int dt = 0; dt < NT; ++dt) o[dt][0] = o[dt][1] = o[dt][2] = o[dt][3] = 0.f;
    float m[2] = {-INFINITY, -INFINITY};
    float l[2] = {0.f, 0.f};

    // 256 threads = 32 pages * 8 threads/page; each thread loads 16 consecutive int8s (1 uint4) of k_mu & v_bar.
    const int pl = tid >> 3;
    const int seg16 = tid & 7;
    const int d0 = seg16 * 16;

    for (int idx = p0; idx < p1; idx += kResTile) {
        const int cnt = min(kResTile, p1 - idx);
        if (pl < cnt) {
            const int page = pruned[idx + pl];
            const HkvCentroid& cen = centroids[(size_t) page * a.n_kv + h];
            const float sk = __half2float(__ushort_as_half(cen.k_scale));
            const float sv = __half2float(__ushort_as_half(cen.v_scale));
            if (seg16 == 0) sm_logn[pl] = logf((float) cen.n_tok);
            const uint4 km = *reinterpret_cast<const uint4*>(cen.k_mu + d0);
            const uint4 vb = *reinterpret_cast<const uint4*>(cen.v_bar + d0);
            const uint32_t kmw[4] = {km.x, km.y, km.z, km.w};
            const uint32_t vbw[4] = {vb.x, vb.y, vb.z, vb.w};
            __half2 kh2[8], vh2[8];
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                const uint32_t kw = kmw[w], vw = vbw[w];
                kh2[2 * w + 0] = __floats2half2_rn(sk * (float) (int8_t) (kw), sk * (float) (int8_t) (kw >> 8));
                kh2[2 * w + 1] = __floats2half2_rn(sk * (float) (int8_t) (kw >> 16), sk * (float) (int8_t) (kw >> 24));
                vh2[2 * w + 0] = __floats2half2_rn(sv * (float) (int8_t) (vw), sv * (float) (int8_t) (vw >> 8));
                vh2[2 * w + 1] = __floats2half2_rn(sv * (float) (int8_t) (vw >> 16), sv * (float) (int8_t) (vw >> 24));
            }
            *reinterpret_cast<uint4*>(&sm_k[pl][d0])     = *reinterpret_cast<const uint4*>(&kh2[0]);
            *reinterpret_cast<uint4*>(&sm_k[pl][d0 + 8]) = *reinterpret_cast<const uint4*>(&kh2[4]);
            *reinterpret_cast<uint4*>(&sm_v[pl][d0])     = *reinterpret_cast<const uint4*>(&vh2[0]);
            *reinterpret_cast<uint4*>(&sm_v[pl][d0 + 8]) = *reinterpret_cast<const uint4*>(&vh2[4]);
        } else {
            if (seg16 == 0) sm_logn[pl] = -INFINITY;
            const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&sm_k[pl][d0])     = z4;
            *reinterpret_cast<uint4*>(&sm_k[pl][d0 + 8]) = z4;
            *reinterpret_cast<uint4*>(&sm_v[pl][d0])     = z4;
            *reinterpret_cast<uint4*>(&sm_v[pl][d0 + 8]) = z4;
        }
        __syncthreads();

        if (wact) {
            float s[kResTile / 8][4];
#pragma unroll
            for (int nt = 0; nt < kResTile / 8; ++nt) s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.f;
#pragma unroll
            for (int kb = 0; kb < kResTile / 16; ++kb)
#pragma unroll
                for (int ks = 0; ks < KS; ++ks) {
                    unsigned b0, b1, b2, b3;
                    res_ldsm_x4(b0, b1, b2, b3,
                                &sm_k[kb * 16 + (lane & 7) + ((lane >> 4) << 3)][ks * 16 + ((lane >> 3) & 1) * 8]);
                    res_mma16816(s[2 * kb], qf[ks], b0, b1);
                    res_mma16816(s[2 * kb + 1], qf[ks], b2, b3);
                }

            float p[2][kResTile / 8][2];
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                float v[kResTile / 8][2];
                float mx = -INFINITY;
#pragma unroll
                for (int nt = 0; nt < kResTile / 8; ++nt)
#pragma unroll
                    for (int c = 0; c < 2; ++c) {
                        const float lg = sm_logn[nt * 8 + 2 * t + c];
                        v[nt][c] = isfinite(lg) ? (s[nt][2 * e + c] + lg) * kLog2e : -INFINITY;
                        mx = fmaxf(mx, v[nt][c]);
                    }
                mx = res_quad_max(mx);
                const float mn = fmaxf(m[e], mx);
                const float corr = m[e] == -INFINITY ? 0.f : exp2f(m[e] - mn);
                float sum = 0.f;
#pragma unroll
                for (int nt = 0; nt < kResTile / 8; ++nt)
#pragma unroll
                    for (int c = 0; c < 2; ++c) {
                        p[e][nt][c] = isfinite(v[nt][c]) ? exp2f(v[nt][c] - mn) : 0.f;
                        sum += p[e][nt][c];
                    }
                l[e] = l[e] * corr + sum;
                m[e] = mn;
#pragma unroll
                for (int dt = 0; dt < NT; ++dt) {
                    o[dt][2 * e] *= corr;
                    o[dt][2 * e + 1] *= corr;
                }
            }

#pragma unroll
            for (int kb = 0; kb < kResTile / 16; ++kb) {
                const unsigned pa[4] = {
                    res_pack_h2(p[0][2 * kb][0], p[0][2 * kb][1]),
                    res_pack_h2(p[1][2 * kb][0], p[1][2 * kb][1]),
                    res_pack_h2(p[0][2 * kb + 1][0], p[0][2 * kb + 1][1]),
                    res_pack_h2(p[1][2 * kb + 1][0], p[1][2 * kb + 1][1])
                };
#pragma unroll
                for (int dt = 0; dt < NT; dt += 2) {
                    unsigned b0, b1, b2, b3;
                    res_ldsm_x4_t(b0, b1, b2, b3,
                                  &sm_v[kb * 16 + (lane & 7) + ((lane >> 3) & 1) * 8][dt * 8 + (lane >> 4) * 8]);
                    res_mma16816(o[dt], pa, b0, b1);
                    res_mma16816(o[dt + 1], pa, b2, b3);
                }
            }
        }
        __syncthreads();
    }

    if (wact) {
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            const float L = res_quad_sum(l[e]);
            if (!rok[e]) continue;
            const size_t at = ((size_t) r * a.n_head + rhead[e]) * kResChunks + ch;
            float* out = a.scratch + at * HD + 2 * t;
            if (t == 0)
                *reinterpret_cast<float2*>(a.scratch + res_ml_off(rows, a.n_head) + 2 * at) =
                    make_float2(m[e] * kLn2, L);
#pragma unroll
            for (int dt = 0; dt < NT; ++dt)
                *reinterpret_cast<float2*>(out + dt * 8) = make_float2(o[dt][2 * e], o[dt][2 * e + 1]);
        }
    }
}

// Stage 2: merge the kResChunks partials in fixed chunk order into normalized (res_v, res_log_z).
__global__ void __launch_bounds__(HD) moment_residual_reduce_kernel(const float* scratch, float* res_v, float* res_log_z,
                                                                    int rows, int n_head, int heads) {
    __shared__ float wt[kResChunks], ls[kResChunks];
    __shared__ float M_sm, inv_l_sm;
    const int r = (int) blockIdx.x / heads;
    const int head = (int) blockIdx.x % heads;
    const int d = (int) threadIdx.x;
    if (r >= rows) return;

    const size_t at = ((size_t) r * n_head + head) * kResChunks;
    const float* part = scratch + at * HD;
    const float* ml = scratch + res_ml_off(rows, n_head) + 2 * at;

    float m = -INFINITY;
    if (d < kResChunks) {
        const float2 v = *reinterpret_cast<const float2*>(ml + 2 * d);
        m = v.y > 0.f ? v.x : -INFINITY;
        ls[d] = v.y;
    }
    if (d < 32) {
        float M = m;
#pragma unroll
        for (int o = 16; o; o >>= 1) M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, o));
        if (d == 0) M_sm = M;
    }
    __syncthreads();

    const float M = M_sm;
    if (!isfinite(M)) {
        if (d == 0) res_log_z[(size_t) r * n_head + head] = -INFINITY;
        return;
    }
    if (d < kResChunks) wt[d] = (isfinite(m) && ls[d] > 0.f) ? expf(m - M) : 0.f;
    __syncthreads();

    if (d == 0) {
        float L = 0.f;
        for (int c = 0; c < kResChunks; ++c) L += ls[c] * wt[c];
        inv_l_sm = L > 0.f ? 1.0f / L : 0.f;
        res_log_z[(size_t) r * n_head + head] = L > 0.f ? (M + logf(L)) : -INFINITY;
    }
    __syncthreads();

    float A = 0.f;
#pragma unroll
    for (int c = 0; c < kResChunks; ++c)
        if (wt[c] > 0.f) A += part[(size_t) c * HD + d] * wt[c];
    res_v[((size_t) r * n_head + head) * HD + d] = A * inv_l_sm;
}

}  // namespace

void hkv_index(SegKv kv, int first_page, int pages, void* stream) {
    if (pages <= 0) return;
    if (!kv.boxes || !kv.k || first_page < 0 || (int64_t) first_page + pages > kv.cap / kHkvPage)
        throw std::invalid_argument("museglimmer hkv: invalid index range");
    index_kernel<<<dim3((unsigned) pages, KV), HD, 0, (cudaStream_t) stream>>>(kv, first_page);
    check("hkv_index");
}

void hkv_moment_init(void* mboxes, int max_pages, bool with_mean, void* stream) {
    if (!mboxes || max_pages <= 0)
        throw std::invalid_argument("museglimmer hkv: invalid moment buffer");
    const HkvMomentHeader hdr = hkv_moment_layout(max_pages, with_mean);
    const auto e = cudaMemcpyAsync(mboxes, &hdr, sizeof(hdr), cudaMemcpyHostToDevice, (cudaStream_t) stream);
    if (e != cudaSuccess) throw std::runtime_error(std::string("museglimmer hkv_moment_init: ") + cudaGetErrorString(e));
    if (with_mean) {
        const auto z = cudaMemsetAsync(static_cast<uint8_t*>(mboxes) + hdr.off_mean, 0,
                                       (size_t) kHkvMeanFloats * sizeof(float), (cudaStream_t) stream);
        if (z != cudaSuccess) throw std::runtime_error(std::string("museglimmer hkv_moment_init: ") + cudaGetErrorString(z));
    }
}

void hkv_moment_set_pruned(void* mboxes, int max_pages, bool with_mean, const int32_t* pruned_ids, int n_pruned, void* stream) {
    if (!mboxes || max_pages <= 0 || n_pruned < 0 || n_pruned > max_pages || (n_pruned > 0 && !pruned_ids))
        throw std::invalid_argument("museglimmer hkv: invalid pruned list");
    const auto st = (cudaStream_t) stream;
    const HkvMomentHeader hdr = hkv_moment_layout(max_pages, with_mean);
    if (n_pruned > 0) {
        const auto e = cudaMemcpyAsync(static_cast<uint8_t*>(mboxes) + hdr.off_pruned, pruned_ids,
                                       (size_t) n_pruned * sizeof(int32_t), cudaMemcpyHostToDevice, st);
        if (e != cudaSuccess) throw std::runtime_error(std::string("museglimmer hkv_moment_set_pruned: ") + cudaGetErrorString(e));
    }
    const int32_t cnt = (int32_t) n_pruned;
    const auto e2 = cudaMemcpyAsync(static_cast<uint8_t*>(mboxes) + offsetof(HkvMomentHeader, n_pruned), &cnt,
                                    sizeof(cnt), cudaMemcpyHostToDevice, st);
    if (e2 != cudaSuccess) throw std::runtime_error(std::string("museglimmer hkv_moment_set_pruned: ") + cudaGetErrorString(e2));
}

void hkv_moment_index(SegKv kv, int first_page, int pages, int64_t cell_base, void* stream) {
    if (pages <= 0) return;
    if (!kv.boxes || !kv.k || !kv.v || first_page < 0 || cell_base < 0 ||
        cell_base + (int64_t) pages * kHkvPage > kv.cap)
        throw std::invalid_argument("museglimmer hkv: invalid moment index range");
    moment_index_kernel<<<dim3((unsigned) pages, KV), HD, 0, (cudaStream_t) stream>>>(kv, first_page, cell_base);
    check("hkv_moment_index");
}

void hkv_moment_probe(SegKv kv, int pages, int probe_rows, bool dual, float* scores, void* stream) {
    if (!kv.probes || !scores || !kv.boxes || pages < 1 || probe_rows < 1 || probe_rows > kHkvProbeRows)
        throw std::invalid_argument("museglimmer hkv: invalid moment probe shape");
    const int max_s = dual ? kHkvProbeSamples / 2 : kHkvProbeSamples;
    const int threads = 32 * min(probe_rows, max_s);
    if (dual)
        moment_probe_kernel<true><<<dim3((unsigned) pages, KV), threads, 0, (cudaStream_t) stream>>>(kv, pages, probe_rows, scores);
    else
        moment_probe_kernel<false><<<dim3((unsigned) pages, KV), threads, 0, (cudaStream_t) stream>>>(kv, pages, probe_rows, scores);
    check("hkv_moment_probe");
}

void hkv_moment_residual(const Attn& a, int rows, float* res_v, float* res_log_z, void* stream) {
    if (rows <= 0) return;
    if (!a.q || !a.scratch || !res_v || !res_log_z || rows > kBatchRows || a.sh.hd != HD || a.sh.n_kv < 1 ||
        a.sh.n_head % a.sh.n_kv != 0 || a.sh.n_head / a.sh.n_kv > kMaxGroup)
        throw std::invalid_argument("museglimmer hkv: invalid moment residual arguments");
    ResArgs args{};
    args.q = a.q;
    args.scratch = a.scratch;
    args.n_head = a.sh.n_head;
    args.n_kv = a.sh.n_kv;
    const int nseg = a.kv.at.n > 0 ? a.kv.at.n : 1;
    int ngrp = 0;
    for (int s = 0; s < nseg; ++s) {
        args.boxes[s] = a.kv.c[s].boxes;
        const int b = a.kv.at.n > 0 ? a.kv.at.row0[s] : 0;
        const int e = a.kv.at.n > 0 ? a.kv.at.row0[s + 1] : rows;
        for (int r = b; r < e; r += kResRowGroup) {
            args.grp_r0[ngrp] = (uint8_t) r;
            args.grp_rn[ngrp] = (uint8_t) std::min(kResRowGroup, e - r);
            args.grp_seg[ngrp] = (uint8_t) s;
            ++ngrp;
        }
    }
    const auto st = (cudaStream_t) stream;
    const unsigned nkv = a.first_group ? 1u : (unsigned) a.sh.n_kv;
    const int heads = a.first_group ? kPeerHeads : a.sh.n_head;
    moment_residual_chunks_kernel<<<dim3((unsigned) ngrp, kResChunks, nkv), 256, 0, st>>>(args, rows);
    check("hkv_moment_residual_chunks");
    moment_residual_reduce_kernel<<<dim3((unsigned) (rows * heads)), HD, 0, st>>>(args.scratch, res_v, res_log_z, rows, a.sh.n_head, heads);
    check("hkv_moment_residual_reduce");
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
