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
constexpr int kCell = kHkvCellBytes;
constexpr int kPageBytes = kHkvPage * kCell;
constexpr int kSlab = 128 * kPageBytes;
constexpr int kKeep = Archive::retained / kHkvPage;
constexpr int kSink = kHkvSink / kHkvPage;
constexpr int kSwap = 16;
constexpr int kTriggerHits = kSwap / 3;  // a match and both neighboring pages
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
std::vector<float> page_ranks(const float* scores, int pages, int samples) {
    std::vector<float> rank(pages, -INFINITY);
    std::vector<float> mass(pages);
    for (int q = 0; q < samples; ++q) {
        const auto* sample = scores + q * pages * kMaxHeads;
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
    return rank;
}

std::vector<int> rank_pages(const std::vector<float>& scores, int pages, int samples, const std::vector<int>& rare,
                            const std::vector<int>* existing = nullptr, int slot = kKeep - kSwap) {
    auto rank = page_ranks(scores.data(), pages, samples);
    if (existing) {
        for (int p = 0; p < kKeep; ++p)
            if (p < slot || p >= slot + kSwap) rank[(*existing)[p]] = -INFINITY;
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

// Immutable pages for a new prompt. None of the previous question's query scores
// enter this selection, even when two questions branch at the same checkpoint.
std::vector<int> anchors(const std::vector<int32_t>& history, int pages) {
    constexpr int n = kKeep - Archive::overlay;
    std::vector<int> ids;
    std::vector<bool> used(pages);
    const auto take = [&](int p) {
        if (!used[p] && (int) ids.size() < n) {
            used[p] = true;
            ids.push_back(p);
        }
    };
    for (int p = 0; p < kSink; ++p) take(p);
    for (int i = 0; i < kKeep / 8; ++i) take(i * pages / (kKeep / 8));
    for (int p : novelty(history, pages)) take(p);
    // Fill gaps at progressively finer intervals instead of biasing the view
    // toward the end of the document, which already has its own live suffix.
    for (int step = kKeep / 8; (int) ids.size() < n && step < 2 * pages; step *= 2)
        for (int i = 0; i < step; ++i) take((2 * i + 1) * pages / (2 * step));
    for (int p = 0; p < pages && (int) ids.size() < n; ++p) take(p);
    std::sort(ids.begin(), ids.end());
    return ids;
}

// Three Muse vocabulary IDs fit in a word.
uint64_t triple(const int32_t* q) {
    return (uint64_t) q[0] << 42 | (uint64_t) q[1] << 21 | (uint32_t) q[2];
}

// Long verbatim spans (identifiers, names, quotations) can be invisible in
// coordinate-wise bounds. Consult only the tokens already committed. Include
// adjacent pages so a match that straddles a page boundary has both halves.
std::vector<int> matches(const std::vector<int32_t>& history, int cold, int64_t question, int64_t pos) {
    // The end of a shared document can itself be quoted in the prefix.
    // Including it here would route every question to the same old pages.
    if (!question || (int64_t) history.size() < pos) return {};
    const int first = std::max({cold, (int) question, (int) pos - 128});
    if (pos < first + 3) return {};
    const auto phrase = [&](int i) { return triple(history.data() + i - 2); };
    std::unordered_map<uint64_t, std::vector<int>> ends;
    for (int i = first + 2; i < pos; ++i) {
        auto& v = ends[phrase(i)];
        if (v.size() < 8) v.push_back(i);
    }
    constexpr int max_span = 24;
    const auto trigger = phrase((int) pos - 1);
    std::vector<int> triggered;
    const int pages = cold / kHkvPage;
    std::vector<int> lengths(pages);
    for (int i = 2; i < cold; ++i) {
        const auto key = phrase(i);
        const auto it = ends.find(key);
        if (it == ends.end()) continue;
        if (key == trigger && triggered.size() <= kTriggerHits) triggered.push_back(i / kHkvPage);
        int& best = lengths[i / kHkvPage];
        for (int j : it->second) {
            int n = 3;
            while (n <= i && j - n >= first && n < max_span && history[i - n] == history[j - n]) ++n;
            best = std::max(best, n);
        }
    }
    // Keep the phrase that caused the lookup ahead of longer boilerplate
    // and ties sorted by document position.
    if (triggered.size() <= kTriggerHits)
        for (int p : triggered) lengths[p] = max_span + 1;
    std::vector<int> pages_hit;
    for (int i = 0; i < pages; ++i)
        if (lengths[i] >= 3) pages_hit.push_back(i);
    std::sort(pages_hit.begin(), pages_hit.end(), [&](int a, int b) {
        return lengths[a] == lengths[b] ? a < b : lengths[a] > lengths[b];
    });
    std::vector<int> ids;
    for (int p : pages_hit) {
        ids.push_back(p);
        if (p + 1 < pages) ids.push_back(p + 1);
        if (p > 0) ids.push_back(p - 1);
        if (ids.size() >= Archive::overlay / 4) break;
    }
    return ids;
}

// HorizonKV 0.2.1's two-channel candidate budget, applied to Muse FP16 page
// summaries. A page selected by both channels spends a single slot.
std::vector<int> turn_pages(const std::vector<float>& scores, int pages, int samples, const std::vector<int>& current,
                            const std::vector<int>& matched) {
    constexpr int n = Archive::overlay;
    std::vector<int> ids, candidates;
    std::vector<bool> used(pages);
    for (int p = n; p < kKeep; ++p) used[current[p]] = true;
    for (int p : matched)
        if (!used[p] && (int) ids.size() < n / 4) {
            ids.push_back(p);
            used[p] = true;
        }
    for (int channel = 0; channel < 2; ++channel) {
        const auto rank = page_ranks(scores.data() + (size_t) channel * samples * pages * kMaxHeads, pages, samples);
        candidates.clear();
        for (int i = 0; i < pages; ++i)
            if (!used[i]) candidates.push_back(i);
        const int count = (n - (int) ids.size()) / (2 - channel);
        require((int) candidates.size() >= count, "hkv-stream: too few cold pages");
        std::partial_sort(candidates.begin(), candidates.begin() + count, candidates.end(), [&](int a, int b) {
            return rank[a] == rank[b] ? a < b : rank[a] > rank[b];
        });
        for (int j = 0; j < count; ++j) {
            ids.push_back(candidates[j]);
            used[candidates[j]] = true;
        }
    }
    std::sort(ids.begin(), ids.end() - kSwap);
    std::sort(ids.end() - kSwap, ids.end());
    return ids;
}

struct Slab {
    std::vector<uint8_t> bytes;
    explicit Slab(bool enabled = true, size_t size = kSlab) : bytes(enabled ? size + 4095 : 0) {}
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

// Assemble a new view in a disjoint slab before overwriting any old slot.
// Coalesce contiguous runs from either the current pool or the on-disk prefix.
uint64_t remap(const SegKv& c, int fd, uint64_t off, uint8_t* slab, int pages, const std::vector<int>& current,
               const std::vector<int>& ids, int slot) {
    std::vector<int> source(pages, -1);
    for (int i = 0; i < (int) current.size(); ++i)
        if (current[i] >= 0 && current[i] < pages) source[current[i]] = i;
    uint64_t bytes = 0;
    auto* base = static_cast<uint8_t*>(c.k);
    const int count = (int) ids.size();
    for (int i = 0; i < count;) {
        const int from = source[ids[i]];
        int n = 1;
        if (from >= 0) {
            while (i + n < count && source[ids[i + n]] == from + n) ++n;
            ck(cudaMemcpy2D(slab + i * kPageBytes, kCell, base + from * kHkvPage * c.cs, c.cs,
                            kCell, n * kHkvPage, cudaMemcpyDeviceToHost));
        } else {
            while (i + n < count && ids[i + n] == ids[i] + n && source[ids[i + n]] < 0) ++n;
            require(platform::pread_all(fd, slab + i * kPageBytes, (uint64_t) n * kPageBytes,
                                        off + (uint64_t) ids[i] * kPageBytes), "hkv-stream: page read failed");
            bytes += (uint64_t) n * kPageBytes;
        }
        i += n;
    }
    ck(cudaMemcpy2D(base + slot * kHkvPage * c.cs, c.cs, slab, kCell, kCell, count * kHkvPage, cudaMemcpyHostToDevice));
    ck(cudaStreamSynchronize(nullptr));
    return bytes;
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
    reusable = false;
    pending = false;
    question_at = anchored_at = 0;
}

void Archive::pack(const std::vector<SegKv>& layers, int64_t pos, void* stream, const std::vector<int32_t>& history,
                   bool seal_only) {
    const auto st = (cudaStream_t) stream;
    ck(cudaStreamSynchronize(st));
    require(!cold && fd < 0 && pos >= kHkvArchiveMin &&
            (seal_only ? streaming && !ram : observed > 0 && observed_at == pos), "hkv-nvme: invalid prefix");
    const int pages = (int) ((pos - kHkvRecent) / kHkvPage);
    const int64_t prefix = (int64_t) pages * kHkvPage;
    const int samples = seal_only ? 0 : std::min(kHkvProbeSamples, observed);
    const auto rare = seal_only ? std::vector<int>{} : novelty(history, pages);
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
    for (size_t i = 0; i < globals.size(); ++i) {
        const auto& c = *globals[i];
        require(c.cs == (int64_t) globals.size() * kCell && c.vcs == c.cs &&
                    c.v == static_cast<uint8_t*>(c.k) + kCell / 2 &&
                    c.k == static_cast<uint8_t*>(first.k) + i * kCell, "hkv-nvme: unsupported cache layout");
        hkv_index(c, 0, pages, stream);
        if (!seal_only) {
            hkv_probe(c, pages, observed, false, scores, stream);
            ck(cudaMemcpyAsync(host.data(), scores, host.size() * sizeof(float), cudaMemcpyDeviceToHost, st));
        }
        ck(cudaStreamSynchronize(st));
        if (!seal_only) active.push_back(rank_pages(host, pages, samples, rare));
        if (!ram) {
            transfer(c, fd, i * layer_bytes, slab.data(), prefix, true);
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
        const int slot = (anchored_at ? overlay : kKeep) - kSwap;
        const auto ids = rank_pages(host, pages, 1, {}, &current, slot);
        if (!std::equal(ids.begin(), ids.end(), current.begin() + slot)) {
            std::copy(ids.begin(), ids.end(), current.begin() + slot);
            if (ram) {
                set_view(c, shift(), current, st);
            } else {
                page_in(c, fd, i * layer_bytes, slab.data(), ids, slot);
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

void Archive::sweep(const std::vector<SegKv>& layers, int64_t start, int64_t end, void* scratch, int samples,
                    const std::vector<int32_t>& history, void* stream, const std::function<void(int, SegKv)>& forward) {
    require(streaming && !ram && scratch && end >= kHkvArchiveMin && end > start && start >= cold &&
            samples >= 0 && samples <= kHkvProbeRows, "hkv-stream: invalid prompt range");
    const auto st = (cudaStream_t) stream;
    ck(cudaStreamSynchronize(st));
    const int pages = (int) (std::max(cold, end - kHkvRecent) / kHkvPage);
    const int64_t prefix = (int64_t) pages * kHkvPage;
    require(prefix >= cold, "hkv-stream: invalid archive boundary");
    if (fd < 0) {
        require(!cold, "hkv-stream: missing archive");
        fd = platform::open_scratch_unbuffered();
        require(fd >= 0, "hkv-stream: private direct-I/O scratch file unavailable");
    }
    const int count = std::min(kHkvProbeSamples, samples);
    const auto rare = count ? novelty(history, pages) : std::vector<int>{};
    std::vector<float> host((size_t) count * pages * kMaxHeads);
    Slab slab;
    active.clear();
    anchored_at = 0;
    pending = false;
    size_t i = 0;
    for (int l = 0; l < (int) layers.size(); ++l) {
        const auto& c = layers[l];
        if (!c.probes) continue;
        require(end <= c.cap && c.cs == c.vcs && c.v == static_cast<uint8_t*>(c.k) + kCell / 2,
                "hkv-stream: unsupported cache layout");
        if (!i) layer_bytes = (uint64_t) (c.cap / kHkvPage) * kPageBytes;
        auto* full = static_cast<uint8_t*>(scratch);
        auto* local = static_cast<uint8_t*>(c.k);
        SegKv dense = c;
        dense.k = full;
        dense.v = full + kCell / 2;
        dense.cs = dense.vcs = kCell;
        dense.cap = end;
        if (cold) {
            transfer(dense, fd, i * layer_bytes, slab.data(), cold, false);
            read += cold * kCell;
        }
        if (start > cold)
            ck(cudaMemcpy2DAsync(full + cold * kCell, kCell, local + (cold ? retained * c.cs : 0), c.cs,
                                 kCell, start - cold, cudaMemcpyDeviceToDevice, st));
        forward(l, dense);
        const int first = (int) (cold / kHkvPage);
        hkv_index(dense, first, pages - first, stream);
        if (count) {
            hkv_probe(dense, pages, samples, false, scores, stream);
            ck(cudaMemcpyAsync(host.data(), scores, host.size() * sizeof(float), cudaMemcpyDeviceToHost, st));
        }
        ck(cudaMemcpy2DAsync(local + retained * c.cs, c.cs, full + prefix * kCell, kCell, kCell,
                             end - prefix, cudaMemcpyDeviceToDevice, st));
        ck(cudaStreamSynchronize(st));
        SegKv part = dense;
        part.k = full + cold * kCell;
        transfer(part, fd, i * layer_bytes + cold * kCell, slab.data(), prefix - cold, true);
        written += (prefix - cold) * kCell;
        if (count) {
            active.push_back(rank_pages(host, pages, count, rare));
            const auto& ids = active.back();
            for (int p = 0; p < kKeep;) {
                int run = 1;
                while (p + run < kKeep && ids[p + run] == ids[p] + run) ++run;
                ck(cudaMemcpy2DAsync(local + p * kHkvPage * c.cs, c.cs, full + (size_t) ids[p] * kPageBytes,
                                     kCell, kCell, run * kHkvPage, cudaMemcpyDeviceToDevice, st));
                p += run;
            }
            ck(cudaStreamSynchronize(st));
        }
        ++i;
    }
    require(i > 0, "hkv-stream: missing global layers");
    if (count || !start) require(platform::sync_fd(fd), "hkv-stream: archive sync failed");
    cold = prefix;
    observed = 0;
    observed_at = end;
    refresh_at = end + kInterval;
}

// Explicit conversation export is separate from resuming the in-place prefix.
// Materialize just this layer, leaving both the live view and the file intact.
SegKv Archive::snapshot_layer(const SegKv& c, size_t index, int64_t pos, void* scratch, void* stream) const {
    require(streaming && cold && fd >= 0 && c.probes && pos <= c.cap, "hkv-stream: invalid snapshot");
    const auto st = (cudaStream_t) stream;
    ck(cudaStreamSynchronize(st));
    SegKv dense = c;
    dense.k = scratch;
    dense.v = static_cast<uint8_t*>(scratch) + kCell / 2;
    dense.cs = dense.vcs = kCell;
    Slab slab;
    const int64_t wanted = std::min(cold, (pos + kHkvPage - 1) / kHkvPage * kHkvPage);
    transfer(dense, fd, index * layer_bytes, slab.data(), wanted, false);
    if (pos > cold) {
        ck(cudaMemcpy2DAsync(static_cast<uint8_t*>(scratch) + cold * kCell, kCell,
                             static_cast<uint8_t*>(c.k) + retained * c.cs, c.cs, kCell, pos - cold,
                             cudaMemcpyDeviceToDevice, st));
        ck(cudaStreamSynchronize(st));
    }
    return dense;
}

// Keep the sealed file and its index on a checkpoint hit. A deeper rewind needs
// only the new suffix. Positions past the logical boundary can be overwritten.
void Archive::rewind(const std::vector<SegKv>& layers, int64_t pos, void* stream) {
    require(streaming && cold && fd >= 0 && pos >= kHkvArchiveMin, "hkv-stream: invalid rewind");
    const int64_t prefix = (pos - kHkvRecent) / kHkvPage * kHkvPage;
    if (prefix < cold) {
        const auto st = (cudaStream_t) stream;
        ck(cudaStreamSynchronize(st));
        const int64_t cells = std::min(cold, (pos + kHkvPage - 1) / kHkvPage * kHkvPage) - prefix;
        Slab slab;
        size_t i = 0;
        for (auto c : layers) {
            if (!c.probes) continue;
            // Part of the new recent suffix may already be live. Shift all
            // interleaved layers together before filling the missing pages.
            if (!i && pos > cold) move_tail(c, retained + cells, retained + pos - prefix, true, st);
            c.k = static_cast<uint8_t*>(c.k) + retained * c.cs;
            transfer(c, fd, i++ * layer_bytes + prefix * kCell, slab.data(), cells, false);
            read += cells * kCell;
        }
        cold = prefix;
        anchored_at = 0;
        active.clear();
    }
    observed_at = pos;
    observed = 0;
    pending = false;
}

void Archive::begin_turn(const std::vector<SegKv>& layers, const std::vector<int32_t>& history, void* stream) {
    require(streaming && cold && fd >= 0, "hkv-stream: missing turn archive");
    if (anchored_at != cold) {
        ck(cudaStreamSynchronize((cudaStream_t) stream));
        const auto fixed = anchors(history, (int) (cold / kHkvPage));
        Slab slab(true, fixed.size() * kPageBytes);
        const auto old = std::move(active);
        active.clear();
        const std::vector<int> empty;
        for (const auto& c : layers) {
            if (!c.probes) continue;
            const size_t i = active.size();
            read += remap(c, fd, i * layer_bytes, slab.data(), (int) (cold / kHkvPage),
                          i < old.size() ? old[i] : empty, fixed, overlay);
            active.emplace_back(kKeep, -1);
            std::copy(fixed.begin(), fixed.end(), active.back().begin() + overlay);
        }
        anchored_at = cold;
    }
    pending = true;
}

int Archive::first_anchor(const std::vector<int32_t>& history, const int32_t* tokens, int rows) const {
    const int n = std::min(rows, kHkvProbeRows);
    if (n < 3 || (int64_t) history.size() < cold) return n;
    // Load plausible matches before later rows resolve the ambiguity. The
    // phrase and both neighbors of every hit must fit one refresh budget.
    std::unordered_map<uint64_t, int> freq;
    for (int i = 0; i <= n - 3; ++i) freq.emplace(triple(tokens + i), 0);
    for (int i = 0; i <= cold - 3; ++i) {
        const auto it = freq.find(triple(history.data() + i));
        if (it != freq.end()) ++it->second;
    }
    for (int i = 0; i <= n - 3; ++i) {
        const int count = freq.at(triple(tokens + i));
        if (count && count <= kTriggerHits) return i + 3;
    }
    return n;
}

void Archive::finish_turn(const std::vector<SegKv>& layers, int64_t pos, void* stream, const std::vector<int32_t>& history) {
    require(streaming && pending && anchored_at && fd >= 0, "hkv-stream: missing turn prefix");
    const auto st = (cudaStream_t) stream;
    const int pages = (int) (cold / kHkvPage);
    const int rows = observed && observed_at == pos ? observed : 0;
    const auto matched = matches(history, (int) cold, question_at, pos);
    const int samples = std::min(kHkvProbeSamples / 2, std::max(rows, 1));
    std::vector<float> host((size_t) 2 * samples * pages * kMaxHeads);
    Slab slab;
    size_t i = 0;
    ck(cudaStreamSynchronize(st));
    for (const auto& c : layers) {
        if (!c.probes) continue;
        if (rows) {
            hkv_dual_probe(c, pages, rows, scores, stream);
            ck(cudaMemcpyAsync(host.data(), scores, host.size() * sizeof(float), cudaMemcpyDeviceToHost, st));
            ck(cudaStreamSynchronize(st));
        }
        auto& current = active.at(i);
        const auto ids = turn_pages(host, pages, samples, current, matched);
        if (!std::equal(ids.begin(), ids.end(), current.begin())) {
            read += remap(c, fd, i * layer_bytes, slab.data(), pages, current, ids, 0);
            std::copy(ids.begin(), ids.end(), current.begin());
        }
        ++i;
    }
    pending = false;
    observed_at = pos;
    observed = 0;
    refresh_at = pos + kInterval;
}

}  // namespace basalt::models::museglimmer
