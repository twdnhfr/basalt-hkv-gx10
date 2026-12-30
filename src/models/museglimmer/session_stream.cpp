// One global layer's exact KV at a time. Between sweeps the sealed prefix lives
// on disk and the rolling suffix stays in its original interleaved pool.
#include "models/museglimmer/session_internal.hpp"
#include "basalt/kernels/elementwise.hpp"

#include <stdexcept>

namespace basalt::models::museglimmer {

namespace {
struct Cancelled {};
struct Scratch {
    uint8_t* bytes = nullptr;
    uint64_t size;
    explicit Scratch(uint64_t n, uint64_t minimum = 0) : size(n) {
        cudaError_t result = cudaMalloc(&bytes, size);
        if (result == cudaErrorMemoryAllocation && minimum && minimum < n) {
            cudaGetLastError();
            size = minimum;
            result = cudaMalloc(&bytes, size);
        }
        if (result != cudaSuccess) {
            cudaGetLastError();
            throw std::runtime_error("cannot allocate layer staging");
        }
    }
    ~Scratch() { cudaFree(bytes); }
    Scratch(const Scratch&) = delete;
};
}  // namespace

// The last (or unaligned first) piece can be a short A16 window. Its
// activations and draft taps live in the decode scratch across layer groups,
// disjoint from every W4A4 prompt chunk in the same sweep.
void Session::sweep_window(const int32_t* tokens, int rows, int64_t pos, int l0, int l1, const SegKv& dense) {
    Shared& x = *x_;
    bk::PdlScope pdl(true, true);
    if (!l0) {
        stage(tokens, rows, pos, nullptr);
        if (adapted_ && m_.adapters()->touches(embed_place(g_))) {
            const adapter::Bank& bank = *m_.adapters();
            embed_tokens(m_, x.io, rows, x.tmp, stream_, false);
            bk::adapter::embed_window(x.io, g_.n_vocab, {bank.slots(embed_place(g_), m_.device()), x.tmp, g_.n_embd, g_.n_embd}, rows,
                                      {x.io + 2 * x.R, 1, bank.stride()}, stream_);
            bk::rms_norm_rows(x.tmp, m_.ones(), x.x, rows, g_.n_embd, g_.rms_eps, stream_);
        } else {
            embed_tokens(m_, x.io, rows, x.x, stream_);
        }
        wg::norm_pack(x.x, m_.layer(0).attn_norm, g_.rms_eps, g_.n_embd, rows, x.act, nullptr, stream_);
    }
    layers(x, l0, l1, rows, stream_, false, 0, nullptr, nullptr, nullptr, nullptr, true, &dense);
    if (l1 == g_.n_layers) draft_commit(x.draft.dacc, rows, pos, stream_);
}

model::Result Session::sweep_prompt(const model::PrefillRequest& r, int& start, int end) {
    const int64_t limit = r.pos + end;
    const int grid = prompt_grid(m_.flags().prompt_cache_every);
    const int tile = sweep_rows(limit);
    const int stride = g_.n_embd;
    const int reserved = std::min(tile, end - start);
    // Earlier draft features would be overwritten before the first decode. Keep
    // just the complete chunks covering the end of the drafter's context ring.
    const int64_t tap_from = ds_ ? std::max<int64_t>(r.pos + start, (limit - ds_->cells) / grid * grid) : limit;
    const int64_t tap_rows = std::min<int64_t>(reserved, limit - tap_from);
    const uint64_t baseline = sweep_bytes(limit, reserved, stride, tap_rows);
    const uint64_t before_read = archive_.read, before_write = archive_.written;
    const uint64_t before_prefetch = archive_.prefetched;
    const uint64_t initial = pooled_[0].backing();
    int sweeps = 0;
    int observed = archive_.observed_at == r.pos + start ? archive_.observed : 0;
    try {
        // Release the dense prefix before allocating the layer workspace.
        // Its final selection is only needed after the last sweep.
        if (!archive_.cold)
            archive_.pack(caches_, r.pos + start, stream_, {}, true);
        constexpr int live = Archive::retained + 2 * kHkvRecent;
        const int64_t keep = std::max<int64_t>(live, r.pos + start - archive_.shift());
        pooled_[0].trim(keep, m_.kv_pool(0));
        const uint64_t resident = pooled_[0].backing();
        const uint64_t globals = std::count(g_.swa.begin(), g_.swa.end(), false);
        const uint64_t fixed = globals * (keep * kHkvCellBytes + hkv_box_bytes(m_.context(), g_.n_kv, g_.hd)
            + kHkvProbeFloats * sizeof(float)) + (m_.context() / kHkvPage) * kMaxHeads * kHkvProbeSamples * sizeof(float)
            + (archive_.compressed ? kHkvCodecBytes : 0);
        const uint64_t whole = sweep_bytes(limit, end - start, stride, limit - tap_from);
        const uint64_t available = m_.pool_room();
        Scratch scratch(sweep_budget(baseline, whole, fixed, available), baseline);
        const uint64_t bytes = scratch.size;
        std::vector<int64_t> stops;
        for (int64_t stop = limit; stop > r.pos + start;) {
            stops.push_back(stop);
            stop = sweep_begin(r.pos + start, stop, stride, tap_from, bytes, grid);
            if (stop == stops.back()) throw std::runtime_error("insufficient layer workspace");
        }
        auto views = caches_;
        while (!stops.empty()) {
            const int64_t pos = r.pos + start;
            const int64_t stop = stops.back();
            stops.pop_back();
            const int n = (int) (stop - pos);
            float* x = reinterpret_cast<float*>(scratch.bytes + stop * kHkvCellBytes);
            float* taps = stop > tap_from ? x + (int64_t) n * stride : nullptr;
            const int last = std::min(n, (int) ((stop - 1) % grid) + 1);
            // The decode path updates the first probe and leaves the rest
            // of the preceding prompt chunk's observations in place.
            if (n > last) observed = std::min(n - last, kHkvProbeRows);
            observed = ((stop - 1) % grid) >= kRows ? std::min(last, kHkvProbeRows) : std::max(observed, 1);
            const int samples = stop == limit ? observed : 0;
            hist_.insert(hist_.end(), r.tokens + start, r.tokens + start + n);
            int begin = 0;
            archive_.sweep(caches_, pos, stop, scratch.bytes, samples, hist_, stream_, [&](int layer, SegKv dense) {
                views[(size_t) layer] = dense;
                for (int i = 0; i < n;) {
                    if (r.stop && r.stop()) throw Cancelled{};
                    const int rows = std::min(n - i, grid - (int) ((pos + i) % grid));
                    if ((pos + i + rows - 1) % grid < kRows) {
                        sweep_window(r.tokens + start + i, rows, pos + i, begin, layer + 1, dense);
                        i += rows;
                        continue;
                    }
                    const size_t offset = (size_t) i * stride;
                    const bool need_taps = pos + i >= tap_from;
                    float* acc = need_taps ? taps + (pos + i - std::max(pos, tap_from)) * stride : nullptr;
                    sh_->prompt.sweep_part(r.tokens + start + i, rows, pos + i, begin, layer + 1, x + offset,
                                            acc, need_taps ? ds_.get() : nullptr, views, stream_, adapter_);
                    i += rows;
                }
                begin = layer + 1;
                if (r.live) r.live(start + (int) ((int64_t) n * begin / g_.n_layers));
            });
            if (begin != g_.n_layers) throw std::runtime_error("last layer must be global");
            start += n;
            ++sweeps;
            head_rows_ = 0;
            pooled_[0].trim(Archive::retained + 2 * kHkvRecent, m_.kv_pool(0));
            if (r.progress) r.progress(start);
        }
        basalt::log::info("basalt museglimmer", "%s: %llu baseline bytes, %llu global bytes including staging, %llu prefetched bytes",
                          kv_name(m_.kv_type()), (unsigned long long) baseline, (unsigned long long) (fixed + bytes),
                          (unsigned long long) (archive_.prefetched - before_prefetch));
        basalt::log::info("basalt museglimmer", "%s: %lld sealed and %lld live positions across %llu global layers, %llu file bytes per page",
                          kv_name(m_.kv_type()), (long long) archive_.cold, (long long) (limit - archive_.cold),
                          (unsigned long long) globals, (unsigned long long) archive_.page_bytes());
        basalt::log::info("basalt museglimmer", "%s: %lld positions, %d sweeps, %llu staged bytes, "
                          "%llu initial pool bytes, %llu resident pool bytes, %llu archive bytes read, %llu written",
                          kv_name(m_.kv_type()), (long long) limit, sweeps, (unsigned long long) bytes, (unsigned long long) initial,
                          (unsigned long long) resident,
                          (unsigned long long) (archive_.read - before_read), (unsigned long long) (archive_.written - before_write));
    } catch (const Cancelled&) {
        clear_archive();
        return {};
    } catch (const std::exception& e) {
        clear_archive();
        return {model::Status::Error, std::string("museglimmer: hkv-stream: ") + e.what()};
    }
    return {};
}

model::Result Session::start_turn(int64_t pos) {
    if (!archive_.streaming || !archive_.cold) return {};
    try {
        const uint64_t before = archive_.read;
        if (pos - archive_.cold >= 2 * kHkvRecent) archive_.roll(caches_, pos, stream_);
        if (!archive_.pending || archive_.anchored_at != archive_.cold)
            archive_.begin_turn(caches_, hist_, stream_);
        if (archive_.read > before)
            basalt::log::info("basalt museglimmer", "%s: anchors loaded, %llu bytes read",
                              kv_name(m_.kv_type()), (unsigned long long) (archive_.read - before));
    } catch (const std::exception& e) {
        stale_ = true;
        clear_archive();
        return {model::Status::Error, std::string("museglimmer: hkv-stream: ") + e.what()};
    }
    return {};
}

// A conversation parked by the server has separate K and V arrays. Import each
// layer into the same sweep buffer and rebuild its index before handling the next.
model::Result Session::stream_import(const std::vector<core::ConversationKv>& kv, int64_t positions) {
    try {
        Scratch scratch((uint64_t) positions * kHkvCellBytes);
        size_t i = 0;
        archive_.sweep(caches_, 0, positions, scratch.bytes, 0, {}, stream_, [&](int l, SegKv dense) {
            const LayerShape s = g_.shape(l);
            const size_t row = cell_bytes(), run = (size_t) positions * row;
            if (i >= kv.size() || kv[i].format != cell_format() || kv[i].cells != positions || kv[i].heads != s.n_kv ||
                kv[i].head_dim != s.hd || kv[i].k.size() < run || kv[i].v.size() < run)
                throw std::runtime_error("incompatible conversation");
            const auto up = [&](void* dest, const core::ConversationBuffer& from) {
                return from.visit(0, run, [&](const uint8_t* p, size_t bytes, size_t at) {
                    return core::cells_copy(const_cast<uint8_t*>(p), static_cast<uint8_t*>(dest), at, bytes, row, dense.cs, false);
                });
            };
            if (!up(dense.k, kv[i].k) || !up(dense.v, kv[i].v)) throw std::runtime_error("copying conversation failed");
            ++i;
        });
        archive_.reusable = true;
        pooled_[0].trim(Archive::retained + 2 * kHkvRecent, m_.kv_pool(0));
    } catch (const std::exception& e) {
        stale_ = true;
        clear_archive();
        return {model::Status::Error, std::string("museglimmer: hkv-stream import: ") + e.what()};
    }
    return {};
}

}  // namespace basalt::models::museglimmer
