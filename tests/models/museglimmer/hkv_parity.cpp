// Decode on the pages chosen by HKV, checked against dense decode and a masked CPU softmax.
#include "basalt/models/museglimmer/kernels.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace mg = basalt::models::museglimmer;
namespace {
constexpr int H = 32, D = 128, K = 2, Page = mg::kHkvPage;
int failures = 0;
void check(bool yes, const char* text) {
    std::printf("%s %s\n", yes ? "ok" : "FAIL", text);
    if (!yes) ++failures;
}
void ck(cudaError_t e) {
    if (e != cudaSuccess) {
        std::printf("CUDA failure: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}
template <typename T> struct Device {
    T* p = nullptr;
    size_t n;
    explicit Device(size_t count) : n(count) { ck(cudaMalloc(&p, n * sizeof(T))); }
    explicit Device(const std::vector<T>& v) : Device(v.size()) { put(v); }
    void put(const std::vector<T>& v) { ck(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice)); }
    std::vector<T> get() const {
        std::vector<T> v(n);
        ck(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
        return v;
    }
    ~Device() { cudaFree(p); }
    Device(const Device&) = delete;
};

struct Error {
    double max = 0, sq = 0, ref = 0, max_rel = 0;
    void add(double got, double expected) {
        double delta = std::fabs(got - expected);
        max = std::max(max, delta);
        max_rel = std::max(max_rel, delta / std::max(1e-6, std::fabs(expected)));
        sq += delta * delta;
        ref += expected * expected;
    }
    double rms() const { return std::sqrt(sq / std::max(ref, 1.e-30)); }
    void print(const char* label) const {
        std::printf("%s: max_abs %.7g max_rel %.7g relative_rms %.7g\n", label, max, max_rel, rms());
    }
};

void run(int n, int rows, bool perf, bool pooled = false, bool branch = false, int ring = 0) {
    const int cap = ring ? ring : n;
    const int stride = pooled ? 13 * 2 * K * D : K * D + (perf ? 0 : 16);
    const int offset = perf ? 0 : 8;
    const int cols = H * D;
    std::mt19937 rng(497);
    std::normal_distribution<float> norm;
    std::vector<float> q(rows * cols), gate(q.size());
    std::vector<int> pos(rows);
    const int root = n - rows;
    std::vector<int> tree(rows * mg::kTreeSlots, -1);
    for (int r = 0; r < rows; ++r) {
        pos[r] = root + r;
        if (branch) {
            // Siblings share the position but occupy different cells.
            int* path = tree.data() + r * mg::kTreeSlots;
            path[0] = root;
            pos[r] = root;
            for (int j = r; j; j = (j - 1) / 2) ++pos[r];
            int j = r;
            for (int i = 1 + pos[r] - root; i >= 1; --i) {
                path[i] = root + j;
                j = (j - 1) / 2;
            }
        }
    }
    Device<int> dt(tree);
    for (float& x : q) x = 0.125f * norm(rng);
    for (float& x : gate) x = norm(rng);
    Device<float> dq(q), dg(gate), scratch(mg::attn_scratch_floats(rows, H, D));
    Device<int> dp(pos);
    Device<__nv_bfloat16> out(q.size());
    const int prefix = !ring && n >= mg::kHkvArchiveMin ? (n - rows - mg::kHkvRecent) / Page : 0;
    const int shift = prefix ? (prefix - mg::kHkvKeep) * Page : 0;
    std::vector<int32_t> view(mg::kHkvKeep + 1);
    view[0] = shift;
    std::vector<bool> live(prefix, false);
    if (prefix) {
        const int sinks = mg::kHkvSink / Page;
        for (int i = 0; i < mg::kHkvKeep; ++i) {
            view[i + 1] = i < sinks ? i : sinks + (i - sinks) * (prefix - sinks) / (mg::kHkvKeep - sinks);
            live[view[i + 1]] = true;
        }
    }
    const auto kept = [&](int i) { return i / Page >= prefix || live[i / Page]; };
    Device<int32_t> dm(view);
    Device<__half> dk((size_t) cap * stride), dv(pooled ? 1 : dk.n);
    Device<uint8_t> db(std::max<size_t>(1, mg::hkv_box_bytes(std::max(cap, mg::kHkvArchiveMin), K, D)));
    std::vector<__half> k, v;
    if (perf) {
        // Copy a random stripe to fill the device buffers, so timing excludes host random generation.
        const int stripe = std::min(cap, 16384);
        const int pitch = pooled ? 2 * K * D : stride;
        std::vector<__half> f((size_t) stripe * pitch);
        for (auto& x : f) x = __float2half(norm(rng));
        for (int p = 0; p < cap; p += stripe) {
            const int height = std::min(cap - p, stripe);
            ck(cudaMemcpy2D(dk.p + (size_t) p * stride, stride * 2, f.data(), pitch * 2, pitch * 2, height, cudaMemcpyHostToDevice));
            if (!pooled) ck(cudaMemcpy(dv.p + (size_t) p * stride, f.data(), (size_t) height * stride * 2, cudaMemcpyHostToDevice));
        }
    } else {
        k.resize(dk.n), v.resize(dv.n);
        for (auto& x : k) x = __float2half(norm(rng));
        for (auto& x : v) x = __float2half(norm(rng));
        dk.put(k);
        dv.put(v);
    }

    mg::Attn a;
    a.q = dq.p, a.gate = dg.p, a.ld_gate = cols, a.pos = dp.p;
    a.sh = {H, K, D, 0, ring ? 2048 : 0};
    a.tree = branch ? dt.p : nullptr;
    a.kv.c[0] = {dk.p + offset, pooled ? dk.p + K * D : dv.p + offset, cap, stride * 2, stride * 2, db.p};
    a.max_keys = n;
    a.scratch = scratch.p;
    a.act = out.p;
    // The index covers physical cells, even after several trips around a ring.
    const int pages = std::min(n, cap) / Page;
    mg::hkv_index(a.kv.c[0], 0, pages / 2, nullptr);
    mg::hkv_index(a.kv.c[0], pages / 2, pages - pages / 2, nullptr);
    mg::attn_decode(a, rows, nullptr);
    const auto dense = out.get();
    a.kv.c[0].view = dm.p;
    mg::attn_decode(a, rows, nullptr);
    const auto selected = out.get();
    int64_t active = 0, total = 0;
    bool covered = true;
    const auto first_key = [&](int r) { return ring ? std::max(0, pos[r] - a.sh.window + 1) : 0; };
    for (int r = 0; r < rows; ++r)
        for (int h = 0; h < K; ++h)
            for (int i = first_key(r); i <= pos[r]; ++i) {
                const bool keep = kept(i);
                ++total;
                active += keep;
                if (i < mg::kHkvSink || i > pos[r] - mg::kHkvRecent || !prefix)
                    covered &= keep;
            }
    std::printf("n=%d rows=%d selected=%.3f%%\n", n, rows, 100. * active / total);
    check(covered, "sinks, hot suffix and short contexts are complete");
    if (perf) {
        cudaEvent_t begin, end;
        ck(cudaEventCreate(&begin));
        ck(cudaEventCreate(&end));
        auto bench = [&](bool sparse) {
            const int times = std::max(6, std::min(100, 16000000 / n / rows));
            a.kv.c[0].view = sparse && prefix ? dm.p : nullptr;
            mg::attn_decode(a, rows, nullptr);
            ck(cudaEventRecord(begin));
            for (int rep = 0; rep < times; ++rep) mg::attn_decode(a, rows, nullptr);
            ck(cudaEventRecord(end));
            ck(cudaEventSynchronize(end));
            float ms = 0;
            ck(cudaEventElapsedTime(&ms, begin, end));
            const double us = ms * 1.e3 / times;
            const double bytes = (double) (sparse ? active : total) * 4 * D;
            std::printf("%s%s n=%d rows=%d us=%.2f effective_KV_GBs=%.2f\n", branch ? "tree " : "",
                        sparse ? "hkv" : "full", n, rows, us, bytes / (1.e3 * us));
        };
        bench(false); bench(true); bench(true); bench(false);
        ck(cudaEventDestroy(begin));
        ck(cudaEventDestroy(end));
        return;
    }
    bool boxes_ok = true;
    const auto boxes = db.get();
    for (int page = 0; page < pages; page += 31)
        for (int h = 0; h < K; ++h)
            for (int d = 0; d < D; ++d) {
                float lo = INFINITY, hi = -INFINITY;
                for (int j = 0; j < Page; ++j) {
                    const float x = __half2float(k[(page * Page + j) * stride + offset + h * D + d]);
                    lo = std::min(lo, x);
                    hi = std::max(hi, x);
                }
                const auto* box = reinterpret_cast<const __half*>(boxes.data()) + (page * K + h) * 2 * D;
                boxes_ok &= lo == __half2float(box[d]) && hi == __half2float(box[D + d]);
            }
    check(boxes_ok, "min/max on the pooled, strided cache");
    bool same = true;
    for (int r = 0; r < rows; ++r) {
        mg::Attn one = a;
        one.pos += r;
        if (one.tree) one.tree += r * mg::kTreeSlots;
        one.q += r * cols;
        one.gate += r * cols;
        mg::attn_decode(one, 1, nullptr);
        const auto solo = out.get();
        same &= std::memcmp(solo.data(), selected.data() + r * cols, cols * 2) == 0;
    }
    check(same, "a row is bit-identical alone and in a window");
    if (rows > 1) {
        mg::Attn two = a;
        two.kv.at.n = 2;
        two.kv.at.row0[1] = rows / 2;
        two.kv.at.row0[2] = rows;
        two.kv.c[1] = a.kv.c[0];
        Device<int> identity(std::vector<int>{0});
        two.kv.c[1].view = identity.p;
        mg::attn_decode(two, rows, nullptr);
        const auto mixed = out.get();
        const int mid = rows / 2 * cols;
        check(!std::memcmp(mixed.data(), selected.data(), mid * 2) &&
              !std::memcmp(mixed.data() + mid, dense.data() + mid, (selected.size() - mid) * 2),
              "two slots can use different maps in the same window");
        if (!branch) {
            for (int r = 0; r < rows; ++r) {
                tree[r * mg::kTreeSlots] = pos.front();
                for (int j = 0; j <= r; ++j) tree[r * mg::kTreeSlots + 1 + j] = pos[j];
            }
            dt.put(tree);
            mg::Attn chain = a;
            chain.tree = dt.p;
            mg::attn_decode(chain, rows, nullptr);
            check(std::memcmp(out.get().data(), selected.data(), selected.size() * 2) == 0, "tree maps the hot tail only");
        }
    }
    // The corresponding physical working set, in the same order as the page table.
    if (prefix) {
        std::vector<__half> pk((n - shift) * K * D), pv(pk.size());
        for (int i = 0; i < n - shift; ++i) {
            const int j = i < mg::kHkvKeep * Page ? view[1 + i / Page] * Page + i % Page : i + shift;
            std::copy_n(k.data() + j * stride + offset, K * D, pk.data() + i * K * D);
            std::copy_n(v.data() + j * stride + offset, K * D, pv.data() + i * K * D);
        }
        auto rebased = pos;
        for (auto& i : rebased) i -= shift;
        Device<__half> kp(pk), vp(pv);
        Device<int> pp(rebased);
        mg::Attn physical = a;
        physical.kv.c[0] = {kp.p, vp.p, n - shift};
        physical.pos = pp.p;
        physical.max_keys -= shift;
        if (branch) {
            auto compact = tree;
            for (int& x : compact)
                if (x >= 0) x -= shift;
            dt.put(compact);
        }
        mg::attn_decode(physical, rows, nullptr);
        check(!std::memcmp(out.get().data(), selected.data(), selected.size() * 2),
              "RAM view and physical page-in give identical BF16 results");
    }
    Error reference, change, baseline;
    const int r = rows - 1;
    const int lo = first_key(r);
    const auto source = [&](int i) {
        const int physical = branch && i >= root ? tree[r * mg::kTreeSlots + i - root + 1] : i;
        return ring ? physical % ring : physical;
    };
    for (int h = 0; h < H; ++h) {
        const int group = h / (H / K);
        const int at = (r * H + h) * D;
        std::vector<double> logits(n);
        double mx = -INFINITY;
        for (int i = lo; i <= pos[r]; ++i) {
            double dot = 0.;
            for (int d = 0; d < D; ++d)
                dot += (double) q[at + d] * __half2float(k[source(i) * stride + offset + group * D + d]);
            mx = std::max(mx, logits[i] = dot);
        }
        double sum = 0., all = 0., val[D] = {}, full[D] = {};
        for (int i = lo; i <= pos[r]; ++i) {
            const bool use = kept(i);
            const double weight = std::exp(logits[i] - mx);
            if (use) sum += weight;
            all += weight;
            for (int d = 0; d < D; ++d) {
                const double x = weight * __half2float(v[source(i) * stride + offset + group * D + d]);
                full[d] += x;
                if (use) val[d] += x;
            }
        }
        for (int d = 0; d < D; ++d) {
            const double f = 1. / (1. + std::exp(-(double) gate[at + d]));
            reference.add(__bfloat162float(selected[at + d]), val[d] / sum * f);
            baseline.add(__bfloat162float(dense[at + d]), full[d] / all * f);
            change.add(__bfloat162float(selected[at + d]), __bfloat162float(dense[at + d]));
        }
    }
    reference.print("routed vs masked CPU");
    baseline.print("full vs dense CPU");
    change.print("routed vs full");
    uint64_t hash = 1469598103934665603ull;
    for (size_t i = 0; i < selected.size() * 2; ++i)
        hash = (hash ^ reinterpret_cast<const uint8_t*>(selected.data())[i]) * 1099511628211ull;
    std::printf("decode n=%d branch=%d ring=%d bits=%016llx\n", n, (int) branch, ring, (unsigned long long) hash);
    check(std::isfinite(reference.rms()) && reference.rms() < .004 && baseline.rms() < .004, "BF16 output vs double reference");
    if (!prefix)
        check(std::memcmp(dense.data(), selected.data(), selected.size() * 2) == 0, "exact fallback matches the original kernel");
    else
        check(active < total, "sparse path actually omitted cold pages");
}
}  // namespace

int main(int argc, char** argv) {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices) return 77;
    const bool pooled = argc == 2 && std::strcmp(argv[1], "--bench-pooled") == 0;
    if (argc == 2 && std::strcmp(argv[1], "--bench-tree") == 0) {
        run(131072, 16, true, true, true);
    } else if (pooled || (argc == 2 && std::strcmp(argv[1], "--bench") == 0)) {
        for (int n : {32768, 131072, 262144, 524288, 1048576})
            for (int rows : {1, 8, 16}) run(n, rows, true, pooled);
    } else {
        run(32768, 4, false);
        run(131137, 5, false);
        // A chain starting at the last key of a chunk needs all five tail
        // chunks. Exercise the transition to longer chunks within a call.
        run(65, 16, false);
        for (int n : {143, 1039, 1087, 65600}) run(n, 64, false);
        // Siblings, partially filled groups, ring wrap and the archive threshold.
        const auto forked = [](int n, int rows, int ring = 0) { run(n, rows, false, false, true, ring); };
        forked(17, 2);
        forked(31, 3);
        forked(32, 7);
        forked(64, 15);
        forked(95, 16);
        forked(2049, 13);
        forked(4113, 5, 4128);
        forked(4143, 16, 4128);
        forked(4191, 64, 4128);
        forked(8293, 37, 4128);
        forked(65536, 3);
        forked(65583, 16);
        forked(65617, 17);
    }
    return failures ? 1 : 0;
}
