// Each full page is a consecutive run of FP16 keys and values for one global layer.
// The input and output buffers keep their pooled strides and stable graph addresses.
#include "models/museglimmer/archive.hpp"
#include "basalt/platform/file.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace basalt::models::museglimmer {
namespace {
constexpr int kCell = 2 * 2 * kHeadDim * 2;
constexpr int kPageBytes = kHkvPage * kCell;
constexpr int kSlab = 128 * kPageBytes;
constexpr int kKeep = Archive::retained / kHkvPage;
constexpr int kSink = kHkvSink / kHkvPage;
constexpr int kSwap = 16;
constexpr int kInterval = 128;
static_assert(kPageBytes % 4096 == 0);
static_assert((kHkvArchiveMin - kHkvRecent) / kHkvPage > kKeep);
static_assert(kKeep * 2 / 3 + kSink + kKeep / 8 + kSwap < kKeep);

void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}
void ck(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

// A later lookup may depend on a definition whose name is absent from the question. Keep
// atypical spans of input tokens as well. A robust threshold reserves no pages in uniform
// text and caps this part of the working set when there are many outliers.
std::vector<int> novelty(const std::vector<int32_t>& history, int pages) {
    constexpr int width = 12;
    const int n = pages * kHkvPage;
    if ((int64_t) history.size() < n) return {};
    std::unordered_map<int32_t, float> info;
    for (int i = 0; i < n; ++i) ++info[history[i]];
    for (auto& entry : info) entry.second = -std::log(entry.second);
    std::array<float, width> ring{};
    std::vector<float> scores(pages, -INFINITY);
    double sum = 0.;
    for (int i = 0; i < n; ++i) {
        float& prev = ring[i % width];
        sum -= prev;
        prev = info.at(history[i]);
        sum += prev;
        if (i + 1 < width) continue;
        const int center = (i - width / 2) / kHkvPage;
        scores[center] = std::max(scores[center], (float) sum);
    }
    auto tmp = scores;
    const auto mid = tmp.begin() + pages / 2;
    std::nth_element(tmp.begin(), mid, tmp.end());
    const float median = *mid;
    for (float& x : tmp) x = std::fabs(x - median);
    std::nth_element(tmp.begin(), mid, tmp.end());
    const float cut = median + std::max(6.f, 4.f * *mid);
    std::vector<int> ids;
    for (int p = kSink; p < pages; ++p)
        if (scores[p] > cut) ids.push_back(p);
    std::sort(ids.begin(), ids.end(), [&](int a, int b) {
        return scores[a] == scores[b] ? a < b : scores[a] > scores[b];
    });
    if (ids.size() > kKeep * 2 / 3) ids.resize(kKeep * 2 / 3);
    return ids;
}

// Scores are normalized within each observed head and query so an unusually sharp head
// cannot spend the whole layer's budget. A regular sample protects diffuse attention.
std::vector<int> rank_pages(const std::vector<float>& scores, int pages, int samples, const std::vector<int>& rare,
                            const std::vector<int>* existing = nullptr) {
    std::vector<float> rank(pages, -INFINITY);
    std::vector<float> mass(pages);
    for (int q = 0; q < samples; ++q) {
        const auto* sample = scores.data() + q * pages * kMaxHeads;
        std::array<float, kMaxHeads> best;
        best.fill(-INFINITY);
        for (int p = kSink; p < pages; ++p)
            for (int h = 0; h < kMaxHeads; ++h) best[h] = std::max(best[h], sample[p * kMaxHeads + h]);
        for (int p = kSink; p < pages; ++p) {
            float top = -INFINITY;
            for (int h = 0; h < kMaxHeads; ++h) top = std::max(top, sample[p * kMaxHeads + h] - best[h]);
            rank[p] = std::max(rank[p], top);
            mass[p] += std::exp(top);
        }
    }
    for (int p = kSink; p < pages; ++p) rank[p] += .25f * std::log1p(mass[p]);
    const auto raw = rank;
    for (int p = kSink; p < pages; ++p) {
        if (p > kSink) rank[p] = std::max(rank[p], raw[p - 1] - .5f);
        if (p + 1 < pages) rank[p] = std::max(rank[p], raw[p + 1] - 1.f);
    }
    if (existing) {
        for (int p = 0; p < kKeep - kSwap; ++p) rank[(*existing)[p]] = -INFINITY;
    } else {
        for (int p = 0; p < kSink; ++p) rank[p] = INFINITY;
        for (int i = 0; i < kKeep / 8; ++i) rank[i * pages / (kKeep / 8)] = INFINITY;
        for (int p : rare) rank[p] = INFINITY;
    }
    std::vector<int> order(pages);
    std::iota(order.begin(), order.end(), 0);
    const int count = existing ? kSwap : kKeep;
    std::partial_sort(order.begin(), order.begin() + count, order.end(), [&](int a, int b) {
        return rank[a] == rank[b] ? a < b : rank[a] > rank[b];
    });
    order.resize(count);
    if (!existing) std::sort(order.begin(), order.end() - kSwap);
    std::sort(order.end() - kSwap, order.end());
    return order;
}

struct Slab {
    std::vector<uint8_t> bytes;
    explicit Slab(bool enabled = true) : bytes(enabled ? kSlab + 4095 : 0) {}
    uint8_t* data() { return (uint8_t*) (((uintptr_t) bytes.data() + 4095) & ~(uintptr_t) 4095); }
};

// RAM keeps the canonical archive in place. Only the small page table changes, and
// captured graphs always read that table from the same address.
void set_view(const SegKv& c, int64_t shift, const std::vector<int>& ids, cudaStream_t st) {
    std::array<int32_t, kKeep + 1> map;
    map[0] = (int32_t) shift;
    std::copy(ids.begin(), ids.end(), map.begin() + 1);
    ck(cudaMemcpyAsync(c.view, map.data(), sizeof(map), cudaMemcpyHostToDevice, st));
    ck(cudaStreamSynchronize(st));
}

void transfer(const SegKv& c, int fd, uint64_t off, uint8_t* slab, int64_t cells, bool write) {
    for (int64_t start = 0; start < cells; start += kSlab / kCell) {
        auto* dev = static_cast<uint8_t*>(c.k) + start * c.cs;
        const size_t n = (size_t) std::min<int64_t>(kSlab / kCell, cells - start);
        if (write) {
            ck(cudaMemcpy2D(slab, kCell, dev, c.cs, kCell, n, cudaMemcpyDeviceToHost));
            require(platform::pwrite_all(fd, slab, n * kCell, off), "hkv-nvme: archive write failed");
        } else {
            require(platform::pread_all(fd, slab, n * kCell, off), "hkv-nvme: archive restore failed");
            ck(cudaMemcpy2D(dev, c.cs, slab, kCell, kCell, n, cudaMemcpyHostToDevice));
            ck(cudaStreamSynchronize(nullptr));
        }
        off += n * kCell;
    }
}

void page_in(const SegKv& c, int fd, uint64_t off, uint8_t* slab, const std::vector<int>& ids, int slot = 0) {
    for (int start = 0; start < (int) ids.size();) {
        const int n = std::min(kSlab / kPageBytes, (int) ids.size() - start);
        for (int i = 0; i < n;) {
            int run = 1;
            while (i + run < n && ids[start + i + run] == ids[start + i] + run) ++run;
            require(platform::pread_all(fd, slab + i * kPageBytes, (uint64_t) run * kPageBytes,
                                        off + (uint64_t) ids[start + i] * kPageBytes), "hkv-nvme: page-in failed");
            i += run;
        }
        auto* dst = static_cast<uint8_t*>(c.k) + (int64_t) (slot + start) * kHkvPage * c.cs;
        ck(cudaMemcpy2D(dst, c.cs, slab, kCell, kCell, n * kHkvPage, cudaMemcpyHostToDevice));
        ck(cudaStreamSynchronize(nullptr));
        start += n;
    }
}

// Adjacent K and V in each layer, all global layers interleaved by position.
// Copies never overlap, including when a long continuation outgrows the skipped prefix.
void move_tail(const SegKv& first, int64_t cold, int64_t pos, bool expand, cudaStream_t stream) {
    auto* data = static_cast<uint8_t*>(first.k);
    const int64_t step = cold - Archive::retained;
    for (int64_t left = pos - cold; left > 0;) {
        const int64_t n = std::min(step, left);
        const int64_t offset = expand ? left - n : pos - cold - left;
        auto* lo = data + (Archive::retained + offset) * first.cs;
        auto* hi = data + (cold + offset) * first.cs;
        ck(cudaMemcpyAsync(expand ? hi : lo, expand ? lo : hi, n * first.cs, cudaMemcpyDeviceToDevice, stream));
        left -= n;
    }
    ck(cudaStreamSynchronize(stream));
}

}  // namespace

Archive::~Archive() { reset(); }
void Archive::reset() {
    if (fd >= 0) platform::close_fd(fd);
    fd = -1;
    cold = observed_at = 0;
    layer_bytes = 0;
    refresh_at = 0;
    active.clear();
    observed = 0;
    written = read = 0;
}

void Archive::pack(const std::vector<SegKv>& layers, int64_t pos, void* stream, const std::vector<int32_t>& history) {
    const auto st = (cudaStream_t) stream;
    ck(cudaStreamSynchronize(st));
    require(!cold && fd < 0 && pos >= kHkvArchiveMin && observed > 0 && observed_at == pos, "hkv-nvme: invalid prefix");
    const int pages = (int) ((pos - kHkvRecent) / kHkvPage);
    const int64_t prefix = (int64_t) pages * kHkvPage;
    const int samples = std::min(kHkvProbeSamples, observed);
    const auto rare = novelty(history, pages);
    std::vector<float> host((size_t) samples * pages * kMaxHeads);
    Slab slab(!ram);
    std::vector<const SegKv*> globals;
    for (const auto& c : layers)
        if (c.probes) globals.push_back(&c);
    require(!globals.empty(), "hkv-nvme: missing global layers");
    const auto& first = *globals.front();
    layer_bytes = (uint64_t) (first.cap / kHkvPage) * kPageBytes;
    if (!ram) {
        fd = platform::open_scratch_unbuffered();
        require(fd >= 0, "hkv-nvme: private direct-I/O scratch file unavailable");
    }
    for (const auto* layer : globals) {
        const auto& c = *layer;
        require(c.cs == (int64_t) globals.size() * kCell && c.vcs == c.cs &&
                    c.v == static_cast<uint8_t*>(c.k) + kCell / 2 &&
                    c.k == static_cast<uint8_t*>(first.k) + active.size() * kCell, "hkv-nvme: unsupported cache layout");
        hkv_index(c, 0, pages, stream);
        hkv_probe(c, pages, observed, false, scores, stream);
        ck(cudaMemcpyAsync(host.data(), scores, host.size() * sizeof(float), cudaMemcpyDeviceToHost, st));
        ck(cudaStreamSynchronize(st));
        active.push_back(rank_pages(host, pages, samples, rare));
        if (!ram) {
            transfer(c, fd, (active.size() - 1) * layer_bytes, slab.data(), prefix, true);
            written += prefix * kCell;
        }
    }
    if (!ram) require(platform::sync_fd(fd), "hkv-nvme: archive sync failed");
    cold = prefix;
    for (size_t i = 0; i < active.size(); ++i) {
        if (ram) {
            set_view(*globals[i], shift(), active[i], st);
        } else {
            page_in(*globals[i], fd, i * layer_bytes, slab.data(), active[i]);
            read += (uint64_t) retained * kCell;
        }
    }
    if (!ram) move_tail(first, cold, pos, false, st);
    observed = 0;
    observed_at = pos;
    refresh_at = pos + kInterval;
}

// Seal a complete suffix chunk without fetching the old archive. The newest tokens never
// enter the index while a speculative window can still roll them back.
void Archive::roll(const std::vector<SegKv>& layers, int64_t pos, void* stream) {
    const int64_t append = (pos - cold - kHkvRecent) / kHkvRecent * kHkvRecent;
    if (append <= 0) return;
    const auto st = (cudaStream_t) stream;
    ck(cudaStreamSynchronize(st));
    Slab slab(!ram);
    size_t i = 0;
    const SegKv* first = nullptr;
    for (const auto& c : layers) {
        if (!c.probes) continue;
        if (!first) first = &c;
        SegKv src = c;
        src.k = static_cast<uint8_t*>(c.k) + (ram ? cold : retained) * c.cs;
        src.boxes = static_cast<uint8_t*>(c.boxes) + (cold / kHkvPage) * 2 * 2 * kHeadDim * sizeof(uint16_t);
        hkv_index(src, 0, (int) (append / kHkvPage), stream);
        ck(cudaStreamSynchronize(st));
        if (ram) set_view(c, shift() + append, active.at(i), st);
        else transfer(src, fd, i * layer_bytes + cold * kCell, slab.data(), append, true);
        ++i;
    }
    if (!ram) {
        require(first && platform::sync_fd(fd), "hkv-nvme: archive extension failed");
        written += i * append * kCell;
        move_tail(*first, retained + append, retained + pos - cold, false, st);
    }
    cold += append;
}

void Archive::refresh(const std::vector<SegKv>& layers, int64_t pos, void* stream) {
    const auto st = (cudaStream_t) stream;
    const int pages = (int) (cold / kHkvPage);
    std::vector<float> host((size_t) pages * kMaxHeads);
    Slab slab(!ram);
    size_t i = 0;
    for (const auto& c : layers) {
        if (!c.probes) continue;
        hkv_probe(c, pages, 1, true, scores, stream);
        ck(cudaMemcpyAsync(host.data(), scores, host.size() * sizeof(float), cudaMemcpyDeviceToHost, st));
        ck(cudaStreamSynchronize(st));
        auto& current = active.at(i);
        const auto ids = rank_pages(host, pages, 1, {}, &current);
        if (!std::equal(ids.begin(), ids.end(), current.end() - kSwap)) {
            std::copy(ids.begin(), ids.end(), current.end() - kSwap);
            if (ram) {
                set_view(c, shift(), current, st);
            } else {
                page_in(c, fd, i * layer_bytes, slab.data(), ids, kKeep - kSwap);
                read += (uint64_t) kSwap * kPageBytes;
            }
        }
        ++i;
    }
    observed_at = pos;
    refresh_at = pos + kInterval;
}

void Archive::expand(const std::vector<SegKv>& layers, int64_t pos, void* stream) {
    const auto st = (cudaStream_t) stream;
    ck(cudaStreamSynchronize(st));
    require(cold > 0 && fd >= 0, "hkv-nvme: missing archive");
    Slab slab;
    uint64_t offset = 0;
    const int64_t wanted = std::min(cold, (pos + kHkvPage - 1) / kHkvPage * kHkvPage);
    for (const auto& c : layers) {
        if (!c.probes) continue;
        if (!offset) move_tail(c, cold, pos, true, st);
        transfer(c, fd, offset, slab.data(), wanted, false);
        read += wanted * kCell;
        offset += layer_bytes;
    }
    reset();
}

}  // namespace basalt::models::museglimmer
