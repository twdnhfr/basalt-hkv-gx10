// Two interleaved global layers and an untouched window. Check the probe scores, anonymized
// direct-I/O archive, selected cells, simulated page release, refresh and expansion.
#include "models/museglimmer/archive.hpp"
#include "models/museglimmer/archive_io.hpp"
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

void codec(bool bench) {
    constexpr int n = mg::kHkvBatchPages * page, values = mg::kHkvCellBytes / 2;
    constexpr int pitch = stride / 2;
    std::mt19937 rng(4815);
    std::uniform_real_distribution<float> dist(-6.f, 6.f);
    std::vector<__half> src(n * pitch), sealed(src.size()), restored(src.size());
    for (auto& h : src) h = __float2half(dist(rng));
    std::fill_n(src.begin(), 64, __float2half(0.f));
    for (int j = 0; j < 64; ++j) {
        src[64 + j] = __float2half((j - 31) * 0x1p-24f);
        src[128 + j] = __float2half((j - 31) * 2000.f);
    }
    Buffer input(src.size() * 2), disk(mg::kHkvCodecBytes);
    mg::SegKv c{input.p, input.p + 512, n, stride, stride};
    ck(cudaMemcpy(input.p, src.data(), src.size() * 2, cudaMemcpyHostToDevice));
    mg::hkv_seal_i8(c, disk.p, n, nullptr);
    ck(cudaMemcpy(sealed.data(), input.p, src.size() * 2, cudaMemcpyDeviceToHost));
    std::vector<uint8_t> bytes(mg::kHkvCodecBytes), second(bytes.size());
    ck(cudaMemcpy(bytes.data(), disk.p, bytes.size(), cudaMemcpyDeviceToHost));
    ck(cudaMemset2D(input.p, stride, 0, mg::kHkvCellBytes, n));
    mg::hkv_load_i8(c, disk.p, n, nullptr);
    ck(cudaMemcpy(restored.data(), input.p, src.size() * 2, cudaMemcpyDeviceToHost));
    check(!std::memcmp(sealed.data(), restored.data(), src.size() * 2), "archive decode differs from sealing");
    mg::hkv_seal_i8(c, disk.p, n, nullptr);
    ck(cudaMemcpy(second.data(), disk.p, second.size(), cudaMemcpyDeviceToHost));
    check(bytes == second, "archive export/import compounds quantization");
    double abs_err = 0, rel_err = 0, loss = 0, norm = 0;
    for (int i = 0; i < n; ++i) {
        const auto* row = src.data() + pitch * i;
        const auto* out = restored.data() + pitch * i;
        const auto* packed = bytes.data() + i * mg::kHkvPackedCell;
        check(!std::memcmp(row + values, out + values, (pitch - values) * 2), "codec touched an adjacent layer");
        for (int g = 0; g < values; g += 64) {
            double peak = 0;
            for (int j = g; j < g + 64; ++j) peak = std::max(peak, std::abs((double) __half2float(row[j])));
            const auto* scale = packed + values + g / 64 * 8;
            for (int k = 2; k < 8; ++k) check(scale[k] == 0, "archive padding was not cleared");
            for (int j = g; j < g + 64; ++j) {
                const double orig = __half2float(row[j]), got = __half2float(out[j]);
                const int code = peak ? (int) std::nearbyint(orig * 127. / peak) : 0;
                check(code == (int8_t) packed[j], "archive code differs from double reference");
                const double ref = __half2float(__float2half((float) (code * peak / 127.)));
                abs_err = std::max(abs_err, std::abs(got - ref));
                rel_err = std::max(rel_err, std::abs(got - ref) / std::max(1e-12, std::abs(ref)));
                if (i) {
                    loss += (orig - got) * (orig - got);
                    norm += orig * orig;
                }
            }
        }
    }
    check(abs_err == 0 && loss > 0 && loss < norm * .0001, "archive reconstruction error");
    std::printf("int8 archive CPU max_abs=%.8g max_rel=%.8g vs FP16 relative_rms=%.8g\n", abs_err, rel_err, std::sqrt(loss / norm));
    for (int i : {0, 7, n - 1}) {
        auto one = c;
        one.k = input.p + i * stride;
        one.v = input.p + i * stride + 512;
        one.cap = 1;
        ck(cudaMemcpy(one.k, src.data() + i * pitch, mg::kHkvCellBytes, cudaMemcpyHostToDevice));
        mg::hkv_seal_i8(one, disk.p, 1, nullptr);
        ck(cudaMemcpy(second.data(), disk.p, mg::kHkvPackedCell, cudaMemcpyDeviceToHost));
        check(!std::memcmp(second.data(), bytes.data() + i * mg::kHkvPackedCell, mg::kHkvPackedCell), "codec depends on batch");
    }
    if (!bench) return;
    cudaEvent_t a, b;
    ck(cudaEventCreate(&a));
    ck(cudaEventCreate(&b));
    for (bool write : {true, false}) {
        auto call = [&] {
            if (write) mg::hkv_seal_i8(c, disk.p, n, nullptr);
            else mg::hkv_load_i8(c, disk.p, n, nullptr);
        };
        for (int i = 0; i < 10; ++i) call();
        ck(cudaEventRecord(a));
        for (int i = 0; i < 100; ++i) call();
        ck(cudaEventRecord(b));
        ck(cudaEventSynchronize(b));
        float ms = 0;
        ck(cudaEventElapsedTime(&ms, a, b));
        const double us = ms * 10.;
        const int traffic = mg::kHkvCodecBytes + n * mg::kHkvCellBytes * (write ? 2 : 1);
        std::printf("int8 archive %s bytes=%d %.3f us %.3f GB/s\n", write ? "seal" : "read", traffic, us, traffic / (us * 1000.));
    }
    ck(cudaEventDestroy(a));
    ck(cudaEventDestroy(b));
}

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
    for (int rows : {1, 3, 8, 29, NQ}) {
        const int count = std::min(rows, samples / 2);
        const int plane = count * pages * 32;
        std::vector<float> result(plane * 2), solo(plane * 2);
        mg::hkv_dual_probe(c, pages, rows, scores, nullptr);
        ck(cudaMemcpy(result.data(), scores, result.size() * sizeof(float), cudaMemcpyDeviceToHost));
        double worst = 0, relative = 0;
        for (int q = 0; q < count; ++q) {
            const int r = ((q + 1) * rows - 1) / count;
            auto one = c;
            one.probes += r * 32 * HD;
            mg::hkv_dual_probe(one, pages, 1, scores, nullptr);
            ck(cudaMemcpy(solo.data(), scores, 2 * pages * 32 * sizeof(float), cudaMemcpyDeviceToHost));
            for (int channel = 0; channel < 2; ++channel)
                check(!std::memcmp(solo.data() + channel * pages * 32, result.data() + channel * plane + q * pages * 32,
                                   pages * 32 * sizeof(float)), "a dual score depends on the window width");
            mg::hkv_probe(one, pages, 1, true, scores, nullptr);
            ck(cudaMemcpy(solo.data(), scores, pages * 32 * sizeof(float), cudaMemcpyDeviceToHost));
            check(!std::memcmp(solo.data(), result.data() + q * pages * 32, pages * 32 * sizeof(float)),
                  "the dual probe changed the original upper scores");
            for (int p = 0; p < pages; ++p) {
                const int h = (p * 11 + q * 5) % 32;
                double ref = 0;
                for (int d = 0; d < HD; ++d) {
                    float lo = INFINITY, hi = -INFINITY;
                    for (int i = 0; i < page; ++i) {
                        const auto* key = reinterpret_cast<const __half*>(gold.data() + (p * page + i) * stride);
                        const float x = __half2float(key[(h / 16) * HD + d]);
                        lo = std::min(lo, x);
                        hi = std::max(hi, x);
                    }
                    ref += (double) queries[(r * 32 + h) * HD + d] * ((double) lo + hi) * .5;
                }
                const double delta = std::fabs(result[plane + (q * pages + p) * 32 + h] - ref);
                check(std::isfinite(delta), "nonfinite midpoint");
                worst = std::max(worst, delta);
                relative = std::max(relative, delta / std::max(1.e-6, std::fabs(ref)));
            }
        }
        std::printf("dual midpoint rows=%d max_abs %.7g max_rel %.7g\n", rows, worst, relative);
        check(worst < 1.e-5, "midpoint disagrees with CPU");
    }
}

// Logical traffic counts the unique input and output buffers once per
// launch. Both measurements use exactly the same eight query vectors.
void profile(mg::SegKv c) {
    constexpr int pages = 16384, rows = samples / 2, reps = 50;
    constexpr size_t plane = (size_t) pages * rows * 32 * sizeof(float);
    const size_t index = mg::hkv_box_bytes(pages * page, 2, HD);
    Buffer boxes(index), out(plane * 2);
    ck(cudaMemset(boxes.p, 0x37, index));
    c.boxes = boxes.p;
    c.cap = pages * page;
    cudaEvent_t start, end;
    ck(cudaEventCreate(&start));
    ck(cudaEventCreate(&end));
    for (bool dual : {false, true, true, false}) {
        const auto run = [&] {
            if (dual) mg::hkv_dual_probe(c, pages, rows, (float*) out.p, nullptr);
            else mg::hkv_probe(c, pages, rows, true, (float*) out.p, nullptr);
        };
        for (int i = 0; i < 10; ++i) run();
        ck(cudaEventRecord(start));
        for (int i = 0; i < reps; ++i) run();
        ck(cudaEventRecord(end));
        ck(cudaEventSynchronize(end));
        float ms = 0;
        ck(cudaEventElapsedTime(&ms, start, end));
        const double us = ms * 1.e3 / reps;
        const size_t bytes = index + rows * 32 * HD * sizeof(float) + plane * (dual ? 2 : 1);
        std::printf("probe %s pages=%d rows=%d bytes=%zu %.2f us %.2f GB/s\n", dual ? "dual" : "bounds",
                    pages, rows, bytes, us, bytes / (us * 1000.));
    }
    ck(cudaEventDestroy(start));
    ck(cudaEventDestroy(end));
}
}  // namespace

int main(int argc, char** argv) try {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices) return 77;
    const int fd = basalt::platform::open_scratch_unbuffered();
    if (fd < 0) {
        std::puts("skip: no private direct-I/O file in the temp directory");
        return 77;
    }
    basalt::platform::close_fd(fd);
    codec(argc == 2 && !std::strcmp(argv[1], "--bench"));
    std::mt19937 rng(5213);
    std::uniform_real_distribution<float> uniform(-1.f, 1.f);
    std::vector<uint8_t> gold((size_t) (N + T) * stride);
    for (size_t i = 0; i < gold.size(); i += 2) {
        const auto half = __float2half(uniform(rng));
        std::memcpy(gold.data() + i, &half, 2);
    }
    std::vector<float> q(mg::kHkvProbeFloats);
    for (float& x : q) x = 0.4f * uniform(rng);
    Buffer pool(gold.size()), query(q.size() * 4), scores(samples * 32 * ((N + T) / page) * 4);
    const auto box_bytes = mg::hkv_box_bytes(N + T, 2, HD);
    Buffer boxes(2 * box_bytes);
    ck(cudaMemcpy(pool.p, gold.data(), gold.size(), cudaMemcpyHostToDevice));
    ck(cudaMemcpy(query.p, q.data(), q.size() * 4, cudaMemcpyHostToDevice));
    std::vector<mg::SegKv> layers(3);
    for (int l = 0; l < 2; ++l) {
        uint8_t* k = pool.p + l * 1024;
        layers[l * 2] = {k, k + 512, N + T, stride, stride, boxes.p + l * box_bytes, (float*)query.p};
    }
    mg::Archive archive;
    archive.compressed = argc == 2 && !std::strcmp(argv[1], "--int8");
    const uint64_t file_stride = archive.compressed ? 2 * mg::kHkvPackedCell : stride;
    if (archive.compressed) {
        // Compare file traffic and every subsequent view against a single
        // reconstruction, including re-archiving pages after a rewind.
        Buffer payload((N + T) * mg::kHkvPackedCell);
        for (int l : {0, 2}) mg::hkv_seal_i8(layers[l], payload.p, N + T, nullptr);
        ck(cudaMemcpy(gold.data(), pool.p, gold.size(), cudaMemcpyDeviceToHost));
        archive.streaming = true;
    }
    archive.scores = (float*) scores.p;
    archive.observed = NQ;
    archive.observed_at = N;
    probes(layers.front(), archive.scores, q, gold);
    if (argc == 2 && !std::strcmp(argv[1], "--bench")) profile(layers.front());
    archive.pack(layers, N, nullptr);
    check(archive.written == archive.cold * file_stride && archive.read == mg::Archive::retained * file_stride,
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
    archive.streaming = true;
    Buffer scratch((N + T) * 1024);
    auto apply = [&](int start, int end, int n) {
        archive.sweep(layers, start, end, scratch.p, n, {}, nullptr, [&](int l, mg::SegKv dense) {
            const auto* ref = gold.data() + (l / 2) * 1024;
            std::vector<uint8_t> prefix(start * 1024);
            ck(cudaMemcpy(prefix.data(), dense.k, prefix.size(), cudaMemcpyDeviceToHost));
            for (int j = 0; j < start; ++j)
                check(!std::memcmp(prefix.data() + j * 1024, ref + j * stride, 1024), "wrong streamed layer prefix");
            ck(cudaMemcpy2D(static_cast<uint8_t*>(dense.k) + start * 1024, 1024, ref + start * stride, stride,
                            1024, end - start, cudaMemcpyHostToDevice));
        });
    };
    apply(N, N + 2048, 0);
    apply(N + 2048, N + T, NQ);
    check(archive.prefetched > 0 && archive.prefetched + mg::kHkvBatchPages * archive.page_bytes() == archive.read,
          "prefetched pages were skipped or counted twice");
    verify(gold, pool.p, archive, N + T);
    const int shallow = (int) archive.cold + 143;
    const auto old_cut = archive.cold;
    const auto earlier = archive.read;
    archive.rewind(layers, shallow, nullptr);
    check(shallow - archive.cold >= mg::kHkvRecent, "shallow rewind lost its recent prefix");
    check(archive.read - earlier == (old_cut - archive.cold) * file_stride, "reloaded live cells");
    archive.begin_turn(layers, {}, nullptr);
    archive.finish_turn(layers, shallow, nullptr);
    verify(gold, pool.p, archive, shallow);
    apply(shallow, N + T, NQ);
    const auto written = archive.written;
    const auto before = archive.read;
    archive.rewind(layers, 65536, nullptr);
    check(archive.read - before == mg::kHkvRecent * file_stride, "a rewind read more than its suffix");
    archive.begin_turn(layers, {}, nullptr);
    check(archive.pending && archive.skip() == mg::Archive::overlay * page, "old overlay visible");
    // A small number of repeated phrases fit a refresh. Common boilerplate
    // needs more evidence, including when a phrase crosses a page boundary.
    std::vector<int32_t> history(65536, 0);
    const int32_t key[] = {7, 8, 9, 10, 11, 12};
    std::copy_n(key, 6, history.begin() + page - 2);
    std::copy_n(key, 3, history.begin() + page * 2);
    check(archive.first_anchor(history, key, 6) == 3, "a small candidate set was delayed");
    for (int i = 3; i <= 8; ++i) std::copy_n(key, 3, history.begin() + page * i);
    check(archive.first_anchor(history, key, 6) == 4, "shared prefix triggered a premature read");
    check(archive.first_anchor(history, key, 2) == 2, "short question overrun");
    std::vector<int32_t> late(39, 1111);
    late.insert(late.end(), key, key + 6);
    check(archive.first_anchor(history, late.data(), (int) late.size()) == 43, "lost a phrase after the first window");
    const auto anchors_read = archive.read;
    archive.observed = NQ;
    archive.finish_turn(layers, 65536, nullptr);
    verify(gold, pool.p, archive, 65536);
    check(archive.read - anchors_read == mg::Archive::overlay * page * file_stride, "wrong overlay read size");
    const auto same_read = archive.read;
    archive.begin_turn(layers, {}, nullptr);
    archive.observed = NQ;
    archive.finish_turn(layers, 65536, nullptr);
    check(archive.read == same_read && archive.written == written, "an identical question caused archive I/O");
    archive.refresh(layers, 65536, nullptr);
    verify(gold, pool.p, archive, 65536);
    // A late match must outrank equal-length boilerplate across the whole
    // document, even with no useful probe scores.
    std::fill(history.begin(), history.end(), 0);
    const int32_t phrase[] = {101, 102, 103, 201, 202, 203};
    for (int p = 0; p < archive.cold / page; ++p) std::copy_n(phrase, 3, history.begin() + p * page);
    int target = (int) (archive.cold / page) - 2;
    const auto& active = archive.active.front();
    while (target > 0 && std::find(active.begin(), active.end(), target) != active.end()) --target;
    check(target > mg::Archive::overlay, "no unused late page");
    std::copy_n(phrase + 3, 3, history.begin() + target * page + 16);
    std::copy_n(phrase, 6, history.end() - 6);
    archive.question_at = (int64_t) history.size() - 6;
    archive.begin_turn(layers, history, nullptr);
    archive.finish_turn(layers, 65536, nullptr, history);
    for (const auto& ids : archive.active)
        check(std::find(ids.begin(), ids.end(), target) != ids.end(), "boilerplate displaced the trigger");
    verify(gold, pool.p, archive, 65536);
    apply(65536, N + T, NQ);
    archive.expand(layers, N + T, nullptr);
    ck(cudaMemcpy(copy.data(), pool.p, copy.size(), cudaMemcpyDeviceToHost));
    check(copy == gold, "extending the rewound prefix changed its cells");
    archive.fd = basalt::platform::open_scratch_unbuffered();
    check(archive.fd >= 0, "missing empty control file");
    bool failed = false;
    try {
        mg::ArchiveIo io(archive, nullptr);
        io.prefetch(0, page);
        io.transfer(layers.front(), 0, page, false);
    } catch (const std::runtime_error&) {
        failed = true;
    }
    check(failed, "a failed read-ahead silently supplied a page");
    {
        mg::ArchiveIo io(archive, nullptr);
        io.prefetch(0, page);  // cancellation must join the pending read
    }
    archive.reset();
    std::puts("ok archive cells, page-in, new tail, refresh and byte-exact restore");
    return 0;
} catch (const std::exception& e) {
    std::printf("FAIL %s\n", e.what());
    return 1;
}
