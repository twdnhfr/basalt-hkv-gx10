// Anonymous direct-I/O archives cannot be reopened by path. Retain the
// original descriptor and overlap pread with the previous slab's GPU work.
#include "models/museglimmer/archive_io.hpp"
#include "basalt/platform/file.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <semaphore>
#include <stdexcept>
#include <thread>

namespace basalt::models::museglimmer {
namespace {
constexpr int cell = kHkvCellBytes;
constexpr int page = kHkvPage * cell;
static_assert(page % 4096 == 0 && kHkvPackedCell * kHkvPage % 4096 == 0 && kHkvWht4Cell * kHkvPage % 4096 == 0);

void check(cudaError_t result) {
    if (result != cudaSuccess) throw std::runtime_error(cudaGetErrorString(result));
}
void need(bool ok) {
    if (!ok) throw std::runtime_error("museglimmer: archive I/O failed");
}
SegKv advance(SegKv c, int64_t rows) {
    c.k = static_cast<uint8_t*>(c.k) + rows * c.cs;
    c.v = static_cast<uint8_t*>(c.k) + cell / 2;
    c.cap -= rows;
    return c;
}
}  // namespace

// A single in-flight batch bounds both memory and the cancellation cost.
// The worker is joined before either slab or the file can be released.
struct ArchiveIo::Worker {
    int fd;
    std::binary_semaphore ready{0}, done{0};
    std::vector<Span> spans;
    bool pending = false, ok = false;
    std::thread thread;
    explicit Worker(int descriptor) : fd(descriptor), thread([this] {
        for (;;) {
            ready.acquire();
            if (spans.empty()) return;
            ok = true;
            for (const auto& r : spans) {
                if (!platform::pread_all(fd, r.dst, r.bytes, r.offset)) {
                    ok = false;
                    break;
                }
            }
            done.release();
        }
    }) {}
    ~Worker() {
        if (pending) done.acquire();
        spans.clear();
        ready.release();
        thread.join();
    }
};

uint8_t* ArchiveIo::Slab::data(size_t n) {
    if (bytes.size() < n + 4095) bytes.resize(n + 4095);
    return (uint8_t*) (((uintptr_t) bytes.data() + 4095) & ~(uintptr_t) 4095);
}

ArchiveIo::ArchiveIo(Archive& a, void* stream, int max_pages)
    : a_(a), stream_(stream), capacity_(max_pages) {
    if (a.uses_codec()) check(cudaMalloc(&packed_, a.codec_bytes()));
}
ArchiveIo::~ArchiveIo() {
    worker_.reset();
    if (packed_) cudaFree(packed_);
}

void ArchiveIo::submit(std::vector<Span> reads) {
    if (reads.empty()) return;
    if (!worker_) worker_ = std::make_unique<Worker>(a_.fd);
    need(!worker_->pending);
    worker_->spans = std::move(reads);
    worker_->pending = true;
    worker_->ready.release();
}

void ArchiveIo::finish() {
    if (!worker_ || !worker_->pending) return;
    worker_->done.acquire();
    worker_->pending = false;
    need(worker_->ok);
    for (const auto& r : worker_->spans) a_.prefetched += r.bytes;
}

void ArchiveIo::prefetch(uint64_t off, int64_t cells) {
    if (!cells || !a_.streaming) return;
    const size_t n = a_.disk_bytes(std::min<int64_t>(cells, kHkvBatchPages * kHkvPage));
    need(n && !(worker_ && worker_->pending));
    submit({{ahead_.data(n), off, n}});
}

void ArchiveIo::load(SegKv c, const uint8_t* src, int pages) {
    const auto st = (cudaStream_t) stream_;
    const int rows = pages * kHkvPage;
    need(pages > 0 && pages <= kHkvBatchPages);
    if (packed_) {
        check(cudaMemcpyAsync(packed_, src, pages * a_.page_bytes(), cudaMemcpyHostToDevice, st));
        if (a_.wht4) hkv_load_wht4(c, packed_, a_.layer_mean(c), rows, st);
        else hkv_load_i8(c, packed_, rows, st);
    } else {
        check(cudaMemcpy2DAsync(c.k, c.cs, src, cell, cell, rows, cudaMemcpyHostToDevice, st));
    }
    check(cudaStreamSynchronize(st));
}

void ArchiveIo::transfer(SegKv c, uint64_t off, int64_t cells, bool write) {
    const auto st = (cudaStream_t) stream_;
    constexpr int batch = kHkvBatchPages * kHkvPage;
    need(cells >= 0 && cells % kHkvPage == 0 && cells <= c.cap);
    for (int64_t start = 0; start < cells; start += batch) {
        const auto part = advance(c, start);
        const int rows = (int) std::min<int64_t>(batch, cells - start);
        const size_t bytes = a_.disk_bytes(rows);
        if (write) {
            auto* host = primary_.data(bytes);
            if (packed_) {
                if (a_.wht4) hkv_seal_wht4(part, packed_, a_.layer_mean(part), rows, st);
                else hkv_seal_i8(part, packed_, rows, st);
                check(cudaMemcpyAsync(host, packed_, bytes, cudaMemcpyDeviceToHost, st));
            } else {
                check(cudaMemcpy2DAsync(host, cell, part.k, part.cs, cell, rows, cudaMemcpyDeviceToHost, st));
            }
            check(cudaStreamSynchronize(st));
            need(platform::pwrite_all(a_.fd, host, bytes, off));
        } else {
            if (worker_ && worker_->pending) {
                finish();
                const auto& job = worker_->spans;
                need(job.size() == 1 && job[0].offset == off && job[0].bytes == bytes);
                std::swap(primary_, ahead_);
            } else {
                need(platform::pread_all(a_.fd, primary_.data(bytes), bytes, off));
            }
            prefetch(off + bytes, cells - start - rows);
            load(part, primary_.data(bytes), rows / kHkvPage);
        }
        off += bytes;
    }
}

void ArchiveIo::page_in(SegKv c, uint64_t off, const std::vector<int>& ids, int slot) {
    const size_t size = a_.page_bytes();
    finish_pages();
    // At refresh time let one layer's page faults overlap scoring the next.
    const bool deferred = a_.streaming && ids.size() <= kHkvBatchPages;
    for (int start = 0; start < (int) ids.size();) {
        const int n = std::min(kHkvBatchPages, (int) ids.size() - start);
        auto* host = primary_.data(n * size);
        std::vector<Span> requests;
        for (int i = 0; i < n;) {
            int run = 1;
            while (i + run < n && ids[start + i + run] == ids[start + i] + run) ++run;
            const Span r{host + i * size, off + ids[start + i] * size, run * size};
            if (deferred) requests.push_back(r);
            else need(platform::pread_all(a_.fd, r.dst, r.bytes, r.offset));
            i += run;
        }
        auto dst = advance(c, (slot + start) * kHkvPage);
        if (deferred) {
            target_ = dst;
            queued_pages_ = n;
            submit(std::move(requests));
        } else {
            load(dst, host, n);
        }
        start += n;
    }
}

void ArchiveIo::finish_pages() {
    if (!queued_pages_) return;
    finish();
    load(target_, primary_.data(queued_pages_ * a_.page_bytes()), queued_pages_);
    queued_pages_ = 0;
}

// Assemble all hits in a disjoint buffer before changing the view. While
// those cells leave the GPU, the worker reads only absent pages.
uint64_t ArchiveIo::remap(SegKv c, uint64_t off, int pages, const std::vector<int>& current,
                          const std::vector<int>& ids, int slot) {
    const int count = (int) ids.size();
    need(count > 0 && count <= capacity_);
    const size_t size = a_.page_bytes();
    auto* cached = primary_.data((size_t) count * page);
    auto* file = packed_ ? ahead_.data(count * size) : cached;
    auto* base = static_cast<uint8_t*>(c.k);
    std::vector<int> source(pages, -1);
    for (int i = 0; i < (int) current.size(); ++i)
        if (current[i] >= 0 && current[i] < pages) source[current[i]] = i;
    struct Hit { int from, to, n; };
    std::vector<Hit> hits;
    std::vector<Span> missing;
    uint64_t bytes = 0;
    for (int i = 0; i < count;) {
        const int from = source[ids[i]];
        int n = 1;
        if (from >= 0) {
            while (i + n < count && source[ids[i + n]] == from + n) ++n;
            hits.push_back({from, i, n});
        } else {
            while (i + n < count && ids[i + n] == ids[i] + n && source[ids[i + n]] < 0) ++n;
            missing.push_back({file + i * size, off + ids[i] * size, n * size});
            bytes += n * size;
        }
        i += n;
    }
    submit(std::move(missing));
    for (const auto& h : hits)
        check(cudaMemcpy2D(cached + h.to * page, cell, base + h.from * kHkvPage * c.cs, c.cs,
                           cell, h.n * kHkvPage, cudaMemcpyDeviceToHost));
    finish();
    if (!packed_) {
        check(cudaMemcpy2D(base + slot * kHkvPage * c.cs, c.cs, cached, cell, cell, count * kHkvPage, cudaMemcpyHostToDevice));
        check(cudaStreamSynchronize(nullptr));
    } else {
        for (int i = 0; i < count;) {
            const bool hit = source[ids[i]] >= 0;
            int n = 1;
            while (i + n < count && n < kHkvBatchPages && (source[ids[i + n]] >= 0) == hit) ++n;
            auto dst = advance(c, (slot + i) * kHkvPage);
            if (hit) {
                check(cudaMemcpy2D(dst.k, c.cs, cached + i * page, cell, cell, n * kHkvPage, cudaMemcpyHostToDevice));
                check(cudaStreamSynchronize(nullptr));
            } else {
                load(dst, file + i * size, n);
            }
            i += n;
        }
    }
    return bytes;
}
}  // namespace basalt::models::museglimmer
