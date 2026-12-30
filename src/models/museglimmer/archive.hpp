// Prompt-conditioned working set for global attention. The archive owns an anonymous direct-I/O
// file. Only global layers remove absolute positions, since their keys have no rotary embedding.
#pragma once
#include "basalt/models/museglimmer/kernels.hpp"

#include <cstdint>
#include <functional>
#include <vector>

namespace basalt::models::museglimmer {

struct Archive {
    static constexpr int retained = kHkvKeep * kHkvPage;
    // At a turn boundary the mutable slots are outside the prompt's visible range.
    // The remaining slots depend only on the sealed prefix. The new question selects
    // the mutable slots using only rows already committed.
    static constexpr int overlay = kHkvKeep / 4;
    bool ram = false;
    bool streaming = false;
    bool compressed = false;  // INT8 in the anonymous file, FP16 in the working set
    bool residual = false;    // HKV v0.9.0 Moment-Box index + Zero-Drop Value Moment Residuals
    bool wht4 = false;        // HKV v0.9.0 Mean-Centered WHT-4 in the anonymous file (20 KiB/page)
    bool mean_ready = false;  // frozen per-layer streaming mean initialized for WHT-4
    bool reusable = false;  // a decode or checkpoint marked the end of the original read
    bool pending = false;
    int max_pages = 0;        // context / kHkvPage for moment-box layout
    int64_t anchored_at = 0;
    int64_t question_at = 0;
    int fd = -1;
    int64_t cold = 0;
    uint64_t layer_bytes = 0;    // sparse extent reserved per layer, only archived pages consume disk space
    int64_t observed_at = 0;
    int observed = 0;
    int64_t refresh_at = 0;
    std::vector<std::vector<int>> active;
    float* scores = nullptr;
    uint64_t written = 0, read = 0, prefetched = 0;
    bool uses_codec() const { return compressed || wht4; }
    uint64_t codec_bytes() const { return wht4 ? kHkvWht4CodecBytes : compressed ? kHkvCodecBytes : 0; }
    uint64_t page_bytes() const {
        return (uint64_t) (wht4 ? kHkvWht4Cell : compressed ? kHkvPackedCell : kHkvCellBytes) * kHkvPage;
    }
    uint64_t disk_bytes(int64_t cells) const { return (uint64_t) (cells / kHkvPage) * page_bytes(); }
    float* layer_mean(const SegKv& c) const {
        if (!wht4 || !c.boxes || max_pages <= 0) return nullptr;
        return reinterpret_cast<float*>(static_cast<uint8_t*>(c.boxes) + hkv_moment_layout(max_pages, true).off_mean);
    }
    Archive() = default;
    Archive(const Archive&) = delete;
    Archive& operator=(const Archive&) = delete;
    ~Archive();
    int64_t shift() const { return cold ? cold - retained : 0; }
    int64_t disk_shift() const { return ram ? 0 : shift(); }
    int skip() const { return pending ? overlay * kHkvPage : 0; }
    int64_t input_shift() const { return disk_shift() + skip(); }
    SegKv visible(SegKv c) const {
        if (pending && c.probes) {
            c.k = static_cast<uint8_t*>(c.k) + skip() * c.cs;
            c.v = static_cast<uint8_t*>(c.v) + skip() * c.vcs;
        }
        return c;
    }
    void reset();
    // Complete the file before replacing a single cell. Failure after that point invalidates
    // the slot until a fresh prompt from zero.
    void pack(const std::vector<SegKv>& layers, int64_t pos, void* stream, const std::vector<int32_t>& history = {},
              bool seal_only = false);
    void roll(const std::vector<SegKv>& layers, int64_t pos, void* stream);
    void refresh(const std::vector<SegKv>& layers, int64_t pos, void* stream);
    void expand(const std::vector<SegKv>& layers, int64_t pos, void* stream);
    // Stream the prefix one global layer at a time through the caller's contiguous
    // [end][K,V] staging buffer. Run all rows of that layer before releasing it.
    void sweep(const std::vector<SegKv>& layers, int64_t start, int64_t end, void* scratch, int samples,
               const std::vector<int32_t>& history, void* stream, const std::function<void(int, SegKv)>& forward);
    void rewind(const std::vector<SegKv>& layers, int64_t pos, void* stream);
    SegKv snapshot_layer(const SegKv& c, size_t index, int64_t pos, void* scratch, void* stream);
    void begin_turn(const std::vector<SegKv>& layers, const std::vector<int32_t>& history, void* stream);
    int first_anchor(const std::vector<int32_t>& history, const int32_t* tokens, int rows) const;
    void finish_turn(const std::vector<SegKv>& layers, int64_t pos, void* stream, const std::vector<int32_t>& history = {});
};

}  // namespace basalt::models::museglimmer
