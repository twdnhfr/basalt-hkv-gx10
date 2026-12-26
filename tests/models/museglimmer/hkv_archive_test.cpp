// Two interleaved global layers and an untouched window. Check the probe scores, anonymized
// direct-I/O archive, selected cells, simulated page release, refresh and expansion.
#include "models/museglimmer/archive.hpp"
#include "basalt/platform/file.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <vector>

namespace mg = basalt::models::museglimmer;
namespace {
constexpr int N = 65551, T = mg::kHkvRecent + 137, stride = 2048, HD = 128;
constexpr int page = mg::kHkvPage;
constexpr int samples = mg::kHkvProbeSamples;
constexpr int NQ = mg::kHkvProbeRows;
void check(bool value, const char* text) {
    if (!value) throw std::runtime_error(text);
}
void ck(cudaError_t result) {
    if (result != cudaSuccess) throw std::runtime_error(cudaGetErrorString(result));
}
struct Buffer {
    uint8_t* p = nullptr;
    explicit Buffer(size_t bytes) { ck(cudaMalloc(&p, bytes)); }
    ~Buffer() { cudaFree(p); }
    Buffer(const Buffer&) = delete;
};
void verify(const std::vector<uint8_t>& gold, uint8_t* packed, const mg::Archive& archive, int64_t n) {
    const int64_t active = n - archive.shift();
    std::vector<uint8_t> copy(active * stride);
    ck(cudaMemcpy(copy.data(), packed, copy.size(), cudaMemcpyDeviceToHost));
    for (int l = 0; l < 2; ++l) {
        auto pages = archive.active.at(l);
        std::sort(pages.begin(), pages.end());
        check(std::adjacent_find(pages.begin(), pages.end()) == pages.end(), "duplicate page");
        check(pages.front() == 0 && pages.back() < archive.cold / page, "bad archive page");
        for (int i = 0; i < active; ++i) {
            const int64_t j = i < mg::Archive::retained ? archive.active.at(l).at(i / page) * page + i % page : i + archive.shift();
            check(!std::memcmp(copy.data() + i * stride + l * 1024, gold.data() + j * stride + l * 1024, 1024), "wrong packed KV");
        }
    }
}

void probes(mg::SegKv c, float* scores, const std::vector<float>& queries, const std::vector<uint8_t>& gold) {
    constexpr int pages = 12;
    mg::hkv_index(c, 0, pages, nullptr);
    for (bool boxes : {false, true}) {
        mg::hkv_probe(c, pages, NQ, boxes, scores, nullptr);
        std::vector<float> result(samples * pages * 32);
        ck(cudaMemcpy(result.data(), scores, result.size() * sizeof(float), cudaMemcpyDeviceToHost));
        double max_abs = 0., max_rel = 0.;
        for (int p = 0; p < pages; ++p)
            for (int h = 0; h < 32; ++h) {
                const int q = (p * 7 + h) % samples;
                const int r = ((q + 1) * NQ - 1) / samples;
                const auto* query = queries.data() + (r * 32 + h) * HD;
                double best = -INFINITY, bound = 0.;
                float lo[HD], hi[HD];
                std::fill_n(lo, HD, INFINITY);
                std::fill_n(hi, HD, -INFINITY);
                for (int i = 0; i < page; ++i) {
                    const auto* k = reinterpret_cast<const __half*>(gold.data() + (p * page + i) * stride) + (h / 16) * HD;
                    double score = 0.;
                    for (int d = 0; d < HD; ++d) {
                        const float x = __half2float(k[d]);
                        lo[d] = std::min(lo[d], x);
                        hi[d] = std::max(hi[d], x);
                        score += (double) __half2float(__float2half(query[d])) * x;
                    }
                    best = std::max(best, score);
                }
                for (int d = 0; d < HD; ++d) bound += (double) query[d] * (query[d] < 0.f ? lo[d] : hi[d]);
                const double expected = boxes ? bound : best;
                const double delta = std::fabs(expected - result[(q * pages + p) * 32 + h]);
                check(std::isfinite(delta), "nonfinite probe");
                max_abs = std::max(max_abs, delta);
                max_rel = std::max(max_rel, delta / std::max(1.e-6, std::fabs(expected)));
            }
        std::printf("probe %s max_abs %.7g max_rel %.7g\n", boxes ? "bounds" : "full", max_abs, max_rel);
        check(max_abs < 1.e-4, "probe disagrees with CPU");
    }
}
}  // namespace

int main() try {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices) return 77;
    const int fd = basalt::platform::open_scratch_unbuffered();
    if (fd < 0) {
        std::puts("skip: no private direct-I/O file in the temp directory");
        return 77;
    }
    basalt::platform::close_fd(fd);
    std::mt19937 rng(5213);
    std::uniform_real_distribution<float> uniform(-1.f, 1.f);
    std::vector<uint8_t> gold((size_t) (N + T) * stride);
    for (size_t i = 0; i < gold.size(); i += 2) {
        const auto half = __float2half(uniform(rng));
        std::memcpy(gold.data() + i, &half, 2);
    }
    std::vector<float> q(mg::kHkvProbeFloats);
    for (float& x : q) x = 0.4f * uniform(rng);
    Buffer pool(gold.size()), query(q.size() * 4), scores(samples * 32 * (N / page) * 4);
    const auto box_bytes = mg::hkv_box_bytes(N, 2, HD);
    Buffer boxes(2 * box_bytes);
    ck(cudaMemcpy(pool.p, gold.data(), gold.size(), cudaMemcpyHostToDevice));
    ck(cudaMemcpy(query.p, q.data(), q.size() * 4, cudaMemcpyHostToDevice));
    std::vector<mg::SegKv> layers(3);
    for (int l = 0; l < 2; ++l) {
        uint8_t* k = pool.p + l * 1024;
        layers[l * 2] = {k, k + 512, N + T, stride, stride, boxes.p + l * box_bytes, (float*)query.p};
    }
    mg::Archive archive;
    archive.scores = (float*) scores.p;
    archive.observed = NQ;
    archive.observed_at = N;
    probes(layers.front(), archive.scores, q, gold);
    archive.pack(layers, N, nullptr);
    check(archive.written == (uint64_t) archive.cold * stride && archive.read == (uint64_t) mg::Archive::retained * stride,
          "unexpected direct-I/O size");
    verify(gold, pool.p, archive, N);
    const auto cutoff = (N - archive.shift()) * stride;
    ck(cudaMemset(pool.p + cutoff, 0, gold.size() - cutoff));
    ck(cudaMemcpy(pool.p + cutoff, gold.data() + N * stride, T * stride, cudaMemcpyHostToDevice));
    const auto shift = archive.shift();
    archive.roll(layers, N + T, nullptr);
    check(archive.shift() == shift + mg::kHkvRecent, "old continuation was not archived");
    verify(gold, pool.p, archive, N + T);
    const auto bytes = archive.read;
    archive.refresh(layers, N + T, nullptr);
    check(archive.read > bytes, "refresh read no new pages");
    verify(gold, pool.p, archive, N + T);
    archive.expand(layers, N + T, nullptr);
    std::vector<uint8_t> copy(gold.size());
    ck(cudaMemcpy(copy.data(), pool.p, copy.size(), cudaMemcpyDeviceToHost));
    check(copy == gold, "restore changed the archive or continuation");
    check(!archive.shift() && archive.fd < 0, "archive not closed");
    std::puts("ok archive cells, page-in, new tail, refresh and byte-exact restore");
    return 0;
} catch (const std::exception& e) {
    std::printf("FAIL %s\n", e.what());
    return 1;
}
