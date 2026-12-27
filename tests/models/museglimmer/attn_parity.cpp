// tests/models/museglimmer/attn_parity.cpp - the prompt attention against a CPU reference in double over the same fp16
// queries, keys and values: 32 query heads over 2 key/value heads of 128, a sliding-window layer (window 2048, its ring
// of 4128 cells) and a global one, rows that start past the window, the output times sigmoid of the gate. Exits 77
// without a GPU. Cases follow PierpaoloPernici's community port.
#include "basalt/models/museglimmer/kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

namespace mg = basalt::models::museglimmer;

namespace {

int g_failures = 0;
void check(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) ++g_failures;
}

void ck(cudaError_t e) {
    if (e != cudaSuccess) {
        std::printf("FAIL cuda: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}

double fp16(float x) { return (double) __half2float(__float2half_rn(x)); }

// One layer: `rows` positions from pos0 over keys [max(0, p - window + 1), p] (window 0: [0, p]), a cache of `cap` cells.
void run(const char* name, int window, int64_t cap, int64_t pos0, int rows, double q_std, bool bench = false) {
    constexpr int H = 32, KV = 2, HD = mg::kHeadDim, G = H / KV;
    const int64_t keys = pos0 + rows;
    std::mt19937 rng(1234 + window);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> q((size_t) rows * H * HD), gate((size_t) rows * H * HD), kf((size_t) keys * KV * HD), vf(kf.size());
    for (float& x : q) x = (float) (nd(rng) * q_std);
    for (float& x : gate) x = nd(rng);
    for (float& x : kf) x = nd(rng);
    for (float& x : vf) x = nd(rng);
    std::vector<__half> kc((size_t) cap * KV * HD), vc(kc.size());
    for (int64_t p = std::max<int64_t>(0, keys - cap); p < keys; ++p)
        for (int i = 0; i < KV * HD; ++i) {
            kc[(size_t) ((p % cap) * KV * HD + i)] = __float2half_rn(kf[(size_t) (p * KV * HD + i)]);
            vc[(size_t) ((p % cap) * KV * HD + i)] = __float2half_rn(vf[(size_t) (p * KV * HD + i)]);
        }
    float *dq, *dg, *dout;
    void *dk, *dv;
    ck(cudaMalloc(&dq, q.size() * 4));
    ck(cudaMalloc(&dg, gate.size() * 4));
    ck(cudaMalloc(&dout, q.size() * 4));
    ck(cudaMalloc(&dk, kc.size() * 2));
    ck(cudaMalloc(&dv, vc.size() * 2));
    ck(cudaMemcpy(dq, q.data(), q.size() * 4, cudaMemcpyHostToDevice));
    ck(cudaMemcpy(dg, gate.data(), gate.size() * 4, cudaMemcpyHostToDevice));
    ck(cudaMemcpy(dk, kc.data(), kc.size() * 2, cudaMemcpyHostToDevice));
    ck(cudaMemcpy(dv, vc.data(), vc.size() * 2, cudaMemcpyHostToDevice));
    mg::AttnPrompt a;
    a.q = dq, a.pos0 = pos0, a.gate = dg, a.ld_gate = (int64_t) H * HD, a.out = dout;
    a.sh.n_head = H, a.sh.n_kv = KV, a.sh.rot = 0, a.sh.window = window;
    a.kv.k = dk, a.kv.v = dv, a.kv.cap = cap;
    mg::attn_prompt(a, rows, nullptr);
    ck(cudaDeviceSynchronize());
    if (bench) {
        cudaEvent_t start, end;
        ck(cudaEventCreate(&start));
        ck(cudaEventCreate(&end));
        constexpr int reps = 20;
        ck(cudaEventRecord(start));
        for (int i = 0; i < reps; ++i) mg::attn_prompt(a, rows, nullptr);
        ck(cudaEventRecord(end));
        ck(cudaEventSynchronize(end));
        float ms = 0;
        ck(cudaEventElapsedTime(&ms, start, end));
        const double us = ms * 1.e3 / reps;
        int64_t pairs = 0;
        for (int i = 0; i < rows; ++i)
            pairs += window ? std::min<int64_t>(window, pos0 + i + 1) : pos0 + i + 1;
        std::printf("prompt %s rows=%d us=%.2f effective_TFLOPs=%.3f\n", name, rows, us, 4. * pairs * H * HD / (us * 1.e6));
        ck(cudaEventDestroy(start));
        ck(cudaEventDestroy(end));
        cudaFree(dq), cudaFree(dg), cudaFree(dout), cudaFree(dk), cudaFree(dv);
        return;
    }
    std::vector<float> out(q.size()), again(q.size());
    ck(cudaMemcpy(out.data(), dout, out.size() * 4, cudaMemcpyDeviceToHost));
    mg::attn_prompt(a, rows, nullptr);
    ck(cudaMemcpy(again.data(), dout, again.size() * 4, cudaMemcpyDeviceToHost));
    // the reference on every 7th row (and the last): fp16 q, k, v as the kernel reads them, everything else in double
    double max_err = 0, max_rel = 0, sum_sq = 0, ref_sq = 0;
    std::vector<double> s;
    for (int r = 0; r < rows; r = r + 7 < rows || r == rows - 1 ? r + 7 : rows - 1) {
        const int64_t p = pos0 + r, lo = window > 0 ? std::max<int64_t>(0, p - window + 1) : 0;
        for (int h = 0; h < H; ++h) {
            const int kh = h / G;
            const float* qr = &q[((size_t) r * H + h) * HD];
            s.assign((size_t) (p - lo + 1), 0.0);
            double mx = -1e300;
            for (int64_t j = lo; j <= p; ++j) {
                double d = 0;
                for (int i = 0; i < HD; ++i) d += fp16(qr[i]) * fp16(kf[(size_t) ((j * KV + kh) * HD + i)]);
                s[(size_t) (j - lo)] = d;
                mx = std::max(mx, d);
            }
            double l = 0;
            for (double& x : s) l += (x = std::exp(x - mx));
            for (int i = 0; i < HD; ++i) {
                double o = 0;
                for (int64_t j = lo; j <= p; ++j) o += s[(size_t) (j - lo)] * fp16(vf[(size_t) ((j * KV + kh) * HD + i)]);
                const size_t at = ((size_t) r * H + h) * HD + i;
                o = o / l / (1.0 + std::exp(-(double) gate[at]));
                const double e = std::fabs(o - out[at]);
                max_err = std::max(max_err, e);
                max_rel = std::max(max_rel, e / std::max(1.e-6, std::fabs(o)));
                sum_sq += e * e, ref_sq += o * o;
            }
        }
        if (r == rows - 1) break;
    }
    const double rel = std::sqrt(sum_sq / std::max(ref_sq, 1e-300));
    uint64_t hash = 1469598103934665603ull;
    for (size_t i = 0; i < out.size() * sizeof(float); ++i)
        hash = (hash ^ reinterpret_cast<const uint8_t*>(out.data())[i]) * 1099511628211ull;
    std::printf("%s: max abs error %.7g, max rel %.7g, relative rms %.7g, bits=%016llx\n",
                name, max_err, max_rel, rel, (unsigned long long) hash);
    check(rel < 2e-3 && max_err < 2e-2, name);
    check(std::equal(out.begin(), out.end(), again.begin(), [](float x, float y) { return std::memcmp(&x, &y, 4) == 0; }),
          "the same bits on a second call");
    // The last block may be smaller than a full wave. Move its rows to
    // single-position blocks with the same causal prefix.
    bool same = true;
    for (int i : {0, 1, rows / 2, rows - 2, rows - 1}) {
        auto one = a;
        const size_t at = (size_t) i * H * HD;
        one.q += at;
        one.gate += at;
        one.pos0 += i;
        mg::attn_prompt(one, 1, nullptr);
        ck(cudaMemcpy(again.data(), dout, H * HD * sizeof(float), cudaMemcpyDeviceToHost));
        same &= std::memcmp(out.data() + at, again.data(), H * HD * sizeof(float)) == 0;
    }
    check(same, "prompt rows agree bitwise with solo calls");
    cudaFree(dq), cudaFree(dg), cudaFree(dout), cudaFree(dk), cudaFree(dv);
}

}  // namespace

int main(int argc, char** argv) {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("skip: no GPU\n");
        return 77;
    }
    if (argc == 2 && !std::strcmp(argv[1], "--bench")) {
        run("window", 2048, 4128, 3990, 2048, 0.25, true);
        run("global", 0, 32768, 30720, 2048, 0.25, true);
        return 0;
    }
    run("sliding window 2048, ring of 4128, rows 3000..3299", 2048, 4128, 3000, 300, 0.25);
    run("window crossing the ring, partial first and last tiles", 2048, 4128, 4079, 113, 0.25);
    run("global, rows 2048..2347 over every key", 0, 2048 + 300, 2048, 300, 0.25);
    run("global, sharp scores, rows 0..199", 0, 200, 0, 200, 0.6);
    std::printf("%s\n", g_failures ? "FAILED" : "all ok");
    return g_failures ? 1 : 0;
}
