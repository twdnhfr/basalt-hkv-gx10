// Prompt-conditioned working set for global attention. The archive owns an anonymous direct-I/O
// file. Only global layers remove absolute positions, since their keys have no rotary embedding.
#pragma once
#include "basalt/models/museglimmer/kernels.hpp"

#include <cstdint>
#include <vector>

namespace basalt::models::museglimmer {

struct Archive {
    static constexpr int retained = kHkvKeep * kHkvPage;
    bool ram = false;
    int fd = -1;
    int64_t cold = 0;
    uint64_t layer_bytes = 0;    // sparse extent reserved per layer, only archived pages consume disk space
    int64_t observed_at = 0;
    int observed = 0;
    int64_t refresh_at = 0;
    std::vector<std::vector<int>> active;
    float* scores = nullptr;
    uint64_t written = 0, read = 0;
    Archive() = default;
    Archive(const Archive&) = delete;
    Archive& operator=(const Archive&) = delete;
    ~Archive();
    int64_t shift() const { return cold ? cold - retained : 0; }
    int64_t disk_shift() const { return ram ? 0 : shift(); }
    void reset();
    // Complete the file before replacing a single cell. Failure after that point invalidates
    // the slot until a fresh prompt from zero.
    void pack(const std::vector<SegKv>& layers, int64_t pos, void* stream, const std::vector<int32_t>& history = {});
    void roll(const std::vector<SegKv>& layers, int64_t pos, void* stream);
    void refresh(const std::vector<SegKv>& layers, int64_t pos, void* stream);
    void expand(const std::vector<SegKv>& layers, int64_t pos, void* stream);
};

}  // namespace basalt::models::museglimmer
