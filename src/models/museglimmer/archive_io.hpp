// Bounded disk staging for one archive operation. A worker owns at most one
// batch of positional reads. Only the calling thread submits GPU work.
#pragma once
#include "models/museglimmer/archive.hpp"

#include <memory>

namespace basalt::models::museglimmer {

class ArchiveIo {
public:
    ArchiveIo(Archive& archive, void* stream, int max_pages = kHkvBatchPages);
    ~ArchiveIo();
    ArchiveIo(const ArchiveIo&) = delete;
    ArchiveIo& operator=(const ArchiveIo&) = delete;

    void transfer(SegKv c, uint64_t off, int64_t cells, bool write);
    void prefetch(uint64_t off, int64_t cells);
    void page_in(SegKv c, uint64_t off, const std::vector<int>& ids, int slot = 0);
    void finish_pages();
    uint64_t remap(SegKv c, uint64_t off, int pages, const std::vector<int>& current,
                   const std::vector<int>& ids, int slot);

private:
    struct Span {
        uint8_t* dst;
        uint64_t offset;
        size_t bytes;
    };
    struct Worker;
    struct Slab {
        std::vector<uint8_t> bytes;
        uint8_t* data(size_t n);
    };
    Archive& a_;
    void* stream_;
    int capacity_;
    Slab primary_, ahead_;
    uint8_t* packed_ = nullptr;
    std::unique_ptr<Worker> worker_;
    SegKv target_{};
    int queued_pages_ = 0;
    void submit(std::vector<Span> reads);
    void finish();
    void load(SegKv c, const uint8_t* src, int pages);
};
}  // namespace basalt::models::museglimmer
