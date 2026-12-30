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

// HKV v0.9.0 Moment-Box index, Theorem 1 Box-cap-Ball bounds, Zero-Drop Value Moment Residuals,
// 1-slot merge parity, multi-slot mixed batching, and CUDA graph replay across pruned-set updates.
void run_moment_residual(bool bench) {
    const int n = bench ? 1048576 : 131137;
    const int rows = 16;
    const int cols = H * D;
    const int stride = K * D + 16;
    const int offset = 8;
    const int max_pages = n / Page;
    const int prefix = (n - rows - mg::kHkvRecent) / Page;
    const int shift = (prefix - mg::kHkvKeep) * Page;

    std::mt19937 rng(9001);
    std::normal_distribution<float> norm;
    std::vector<float> q(rows * cols), gate(q.size());
    std::vector<int> pos(rows);
    for (int r = 0; r < rows; ++r) pos[r] = n - rows + r;
    for (float& x : q) x = 0.08f * norm(rng);
    for (float& x : gate) x = norm(rng);

    Device<float> dq(q), dg(gate), scratch(mg::attn_scratch_floats(rows, H, D));
    Device<float> res_buf(mg::hkv_residual_floats(rows, H, D));
    Device<int> dp(pos);
    Device<__nv_bfloat16> out(q.size());

    std::vector<int32_t> view(mg::kHkvKeep + 1);
    view[0] = shift;
    std::vector<bool> live(prefix, false);
    const int sinks = mg::kHkvSink / Page;
    for (int i = 0; i < mg::kHkvKeep; ++i) {
        view[i + 1] = i < sinks ? i : sinks + (i - sinks) * (prefix - sinks) / (mg::kHkvKeep - sinks);
        live[view[i + 1]] = true;
    }
    std::vector<int32_t> pruned;
    for (int p = 0; p < prefix; ++p)
        if (!live[p]) pruned.push_back(p);
    Device<int32_t> dm(view);

    Device<__half> dk((size_t) n * stride), dv((size_t) n * stride);
    Device<uint8_t> mboxes(mg::hkv_moment_bytes(n, false));
    mg::hkv_moment_init(mboxes.p, max_pages, false, nullptr);

    std::vector<__half> k, v;
    if (bench) {
        const int stripe = 16384;
        std::vector<__half> fk((size_t) stripe * stride), fv((size_t) stripe * stride);
        for (auto& x : fk) x = __float2half(0.4f * norm(rng));
        for (auto& x : fv) x = __float2half(0.4f * norm(rng));
        for (int p = 0; p < n; p += stripe) {
            const int h = std::min(n - p, stripe);
            ck(cudaMemcpy(dk.p + (size_t) p * stride, fk.data(), (size_t) h * stride * 2, cudaMemcpyHostToDevice));
            ck(cudaMemcpy(dv.p + (size_t) p * stride, fv.data(), (size_t) h * stride * 2, cudaMemcpyHostToDevice));
        }
        mg::SegKv seg{dk.p + offset, dv.p + offset, n, stride * 2, stride * 2, mboxes.p, dq.p, dm.p};
        mg::hkv_moment_index(seg, 0, prefix, 0, nullptr);
        mg::hkv_moment_set_pruned(mboxes.p, max_pages, false, pruned.data(), (int) pruned.size(), nullptr);
        mg::Attn a;
        a.q = dq.p, a.gate = dg.p, a.ld_gate = cols, a.pos = dp.p;
        a.sh = {H, K, D, 0, 0};
        a.kv.c[0] = seg;
        a.max_keys = n;
        a.scratch = scratch.p;
        a.act = out.p;
        a.res_v = res_buf.p;
        a.res_log_z = res_buf.p + (size_t) rows * cols;
        cudaEvent_t ev0, ev1;
        ck(cudaEventCreate(&ev0));
        ck(cudaEventCreate(&ev1));
        for (int r : {1, 8, 16}) {
            for (int w = 0; w < 5; ++w)
                mg::hkv_moment_residual(a, r, res_buf.p, res_buf.p + (size_t) r * cols, nullptr);
            ck(cudaEventRecord(ev0));
            for (int rep = 0; rep < 30; ++rep)
                mg::hkv_moment_residual(a, r, res_buf.p, res_buf.p + (size_t) r * cols, nullptr);
            ck(cudaEventRecord(ev1));
            ck(cudaEventSynchronize(ev1));
            float ms = 0.f;
            ck(cudaEventElapsedTime(&ms, ev0, ev1));
            const double us = ms * 1e3 / 30.0;
            const double bytes = (double) pruned.size() * K * sizeof(mg::HkvCentroid);
            std::printf("moment_residual n=%d pruned=%zu rows=%d us=%.2f effective_GBs=%.2f\n",
                        n, pruned.size(), r, us, bytes / (1e3 * us));
        }
        ck(cudaEventDestroy(ev0));
        ck(cudaEventDestroy(ev1));
        return;
    }

    // Realistic KV with per-page topics (low intra-page variance, inter-page shifts) so moment residuals shine.
    k.resize(dk.n);
    v.resize(dv.n);
    for (int p = 0; p < max_pages; ++p) {
        float k_topic[K][D], v_topic[K][D];
        for (int h = 0; h < K; ++h)
            for (int d = 0; d < D; ++d) {
                k_topic[h][d] = 0.8f * norm(rng);
                v_topic[h][d] = 0.8f * norm(rng);
            }
        for (int j = 0; j < Page; ++j) {
            const size_t row_off = (size_t) (p * Page + j) * stride + offset;
            for (int h = 0; h < K; ++h)
                for (int d = 0; d < D; ++d) {
                    k[row_off + h * D + d] = __float2half(k_topic[h][d] + 0.2f * norm(rng));
                    v[row_off + h * D + d] = __float2half(v_topic[h][d] + 0.2f * norm(rng));
                }
        }
    }
    for (int i = max_pages * Page; i < n; ++i)
        for (int h = 0; h < K; ++h)
            for (int d = 0; d < D; ++d) {
                k[(size_t) i * stride + offset + h * D + d] = __float2half(0.6f * norm(rng));
                v[(size_t) i * stride + offset + h * D + d] = __float2half(0.6f * norm(rng));
            }
    dk.put(k);
    dv.put(v);

    mg::SegKv seg{dk.p + offset, dv.p + offset, n, stride * 2, stride * 2, mboxes.p, dq.p, nullptr};
    // Index in two parts (testing first_page + cell_base offset).
    mg::hkv_moment_index(seg, 0, prefix / 2, 0, nullptr);
    mg::hkv_moment_index(seg, prefix / 2, prefix - prefix / 2, (int64_t) (prefix / 2) * Page, nullptr);
    ck(cudaDeviceSynchronize());

    // 1. Verify Theorem 1 soundness (0 containment / partition violations!) and moment_probe parity.
    const auto mb_host = mboxes.get();
    const auto* hdr = reinterpret_cast<const mg::HkvMomentHeader*>(mb_host.data());
    const auto* centroids = reinterpret_cast<const mg::HkvCentroid*>(mb_host.data() + hdr->off_centroids);
    const auto* bounds = reinterpret_cast<const mg::HkvBounds*>(mb_host.data() + hdr->off_bounds);

    int box_violations = 0, ball_violations = 0, partition_violations = 0, ball_tighter = 0;
    constexpr double c_d = (double) (D + 4) * (1.0 / 4194304.0);
    for (int p = 0; p < prefix; p += 13) {
        for (int h = 0; h < K; ++h) {
            const auto& cen = centroids[(size_t) p * K + h];
            const auto& bnd = bounds[(size_t) p * K + h];
            const double sk = __half2float(__ushort_as_half(cen.k_scale));
            const double rk = __half2float(__ushort_as_half(cen.r_k));
            for (int j = 0; j < Page; ++j) {
                const auto* kp = k.data() + (size_t) (p * Page + j) * stride + offset + h * D;
                double d2 = 0.0;
                for (int d = 0; d < D; ++d) {
                    const double x = __half2float(kp[d]);
                    if (sk * bnd.k_min[d] > x + 1e-6 || sk * bnd.k_max[d] < x - 1e-6) ++box_violations;
                    const double diff = x - sk * cen.k_mu[d];
                    d2 += diff * diff;
                }
                if (std::sqrt(d2) > rk + 1e-5) ++ball_violations;
            }
            for (int gq = 0; gq < 16; gq += 4) {
                const int qh = h * 16 + gq;
                const float* qp = q.data() + qh * D;
                double dot_box = 0., dot_mu = 0., q2 = 0., nm2 = 0., na2 = 0.;
                for (int d = 0; d < D; ++d) {
                    const double qv = qp[d];
                    dot_box += qv * (qv >= 0. ? bnd.k_max[d] : bnd.k_min[d]);
                    dot_mu += qv * cen.k_mu[d];
                    q2 += qv * qv;
                    nm2 += (double) cen.k_mu[d] * cen.k_mu[d];
                    const double ka = std::max(std::abs((int) bnd.k_min[d]), std::abs((int) bnd.k_max[d]));
                    na2 += ka * ka;
                }
                const double qn = std::sqrt(q2);
                const double u_box = sk * dot_box + c_d * qn * sk * std::sqrt(na2);
                const double u_ball = sk * dot_mu + qn * rk + c_d * qn * sk * std::sqrt(nm2);
                const double u_b = std::min(u_box, u_ball);
                const double l_b = std::min(u_b, sk * dot_mu - c_d * qn * sk * std::sqrt(nm2) - 0.5 * std::sqrt((double) D) * sk * qn);
                if (u_ball < u_box) ++ball_tighter;
                double z_exact = 0.0;
                for (int j = 0; j < Page; ++j) {
                    const auto* kp = k.data() + (size_t) (p * Page + j) * stride + offset + h * D;
                    double dot = 0.0;
                    for (int d = 0; d < D; ++d) dot += (double) qp[d] * __half2float(kp[d]);
                    z_exact += std::exp(dot);
                }
                const double log_z_exact = std::log(z_exact);
                const double log_z_min = std::log((double) Page) + l_b;
                const double log_z_max = std::log((double) Page) + u_b;
                if (log_z_exact < log_z_min - 1e-5 || log_z_exact > log_z_max + 1e-5) ++partition_violations;
            }
        }
    }
    std::printf("moment_box theorem1: box_viol=%d ball_viol=%d part_viol=%d ball_tighter=%d\n",
                box_violations, ball_violations, partition_violations, ball_tighter);
    check(box_violations == 0 && ball_violations == 0 && partition_violations == 0,
          "Theorem 1 Moment-Box containment and partition bounds hold with 0 violations");
    check(ball_tighter > 0, "Box-cap-Ball strictly tightens U_box on spherical pages");

    // 2. Verify hkv_moment_probe (dual=true) against double CPU reference.
    Device<float> dscores((size_t) 2 * 4 * prefix * H);
    mg::hkv_moment_probe(seg, prefix, 4, true, dscores.p, nullptr);
    const auto got_scores = dscores.get();
    double probe_err = 0.0;
    for (int p = 0; p < prefix; p += 19) {
        for (int qh = 0; qh < H; qh += 5) {
            const int h = qh / 16;
            const auto& cen = centroids[(size_t) p * K + h];
            const auto& bnd = bounds[(size_t) p * K + h];
            const double sk = __half2float(__ushort_as_half(cen.k_scale));
            const double rk = __half2float(__ushort_as_half(cen.r_k));
            const float* qp = q.data() + (3 * H + qh) * D;
            double dot_box = 0., dot_mu = 0., q2 = 0., nm2 = 0., na2 = 0.;
            for (int d = 0; d < D; ++d) {
                const double qv = qp[d];
                dot_box += qv * (qv >= 0. ? bnd.k_max[d] : bnd.k_min[d]);
                dot_mu += qv * cen.k_mu[d];
                q2 += qv * qv;
                nm2 += (double) cen.k_mu[d] * cen.k_mu[d];
                const double ka = std::max(std::abs((int) bnd.k_min[d]), std::abs((int) bnd.k_max[d]));
                na2 += ka * ka;
            }
            const double qn = std::sqrt(q2);
            const double u_b = std::min(sk * dot_box + c_d * qn * sk * std::sqrt(na2),
                                        sk * dot_mu + qn * rk + c_d * qn * sk * std::sqrt(nm2));
            const double got_u = got_scores[(3 * prefix + p) * H + qh];
            const double got_c = got_scores[(4 * prefix + 3 * prefix + p) * H + qh];
            probe_err = std::max(probe_err, std::fabs(got_u - u_b));
            probe_err = std::max(probe_err, std::fabs(got_c - sk * dot_mu));
        }
    }
    std::printf("moment_probe dual max_abs=%.7g\n", probe_err);
    check(probe_err < 1e-4, "hkv_moment_probe matches double CPU reference");

    // 3. Dense vs drop vs Zero-Drop Moment Residual decode parity.
    mg::Attn a;
    a.q = dq.p, a.gate = dg.p, a.ld_gate = cols, a.pos = dp.p;
    a.sh = {H, K, D, 0, 0};
    a.kv.c[0] = seg;
    a.max_keys = n;
    a.scratch = scratch.p;
    a.act = out.p;
    mg::attn_decode(a, rows, nullptr);
    const auto dense = out.get();

    // n_pruned == 0 fallback must be bit-identical to dense.
    mg::Attn a_res = a;
    a_res.res_v = res_buf.p;
    a_res.res_log_z = res_buf.p + (size_t) rows * cols;
    mg::hkv_moment_residual(a_res, rows, res_buf.p, res_buf.p + (size_t) rows * cols, nullptr);
    mg::attn_decode(a_res, rows, nullptr);
    check(std::memcmp(out.get().data(), dense.data(), dense.size() * 2) == 0,
          "moment residual with n_pruned=0 is bit-identical to dense");

    // Sparse drop (without residual) vs Sparse + Zero-Drop Moment Residual.
    a.kv.c[0].view = dm.p;
    mg::attn_decode(a, rows, nullptr);
    const auto dropped = out.get();

    mg::hkv_moment_set_pruned(mboxes.p, max_pages, false, pruned.data(), (int) pruned.size(), nullptr);
    a_res.kv.c[0].view = dm.p;
    mg::hkv_moment_residual(a_res, rows, res_buf.p, res_buf.p + (size_t) rows * cols, nullptr);
    mg::attn_decode(a_res, rows, nullptr);
    const auto zero_drop = out.get();

    // Verify solo vs window bit-identity with residual.
    bool solo_same = true;
    for (int r : {0, 3, 7, 15}) {
        mg::Attn one = a_res;
        one.pos += r;
        one.q += r * cols;
        one.gate += r * cols;
        one.res_v = res_buf.p;
        one.res_log_z = res_buf.p + cols;
        mg::hkv_moment_residual(one, 1, res_buf.p, res_buf.p + cols, nullptr);
        mg::attn_decode(one, 1, nullptr);
        const auto s = out.get();
        solo_same &= std::memcmp(s.data(), zero_drop.data() + r * cols, cols * 2) == 0;
    }
    check(solo_same, "moment residual decode is bit-identical alone and in a window");

    // Verify multi-slot mixed batch (seg 0 pruned + residual, seg 1 dense n_pruned=0).
    Device<uint8_t> mboxes_empty(mg::hkv_moment_bytes(n, false));
    mg::hkv_moment_init(mboxes_empty.p, max_pages, false, nullptr);
    Device<int32_t> identity(std::vector<int32_t>{0});
    mg::Attn mixed = a_res;
    mixed.kv.at.n = 2;
    mixed.kv.at.row0[0] = 0;
    mixed.kv.at.row0[1] = rows / 2;
    mixed.kv.at.row0[2] = rows;
    mixed.kv.c[1] = a.kv.c[0];
    mixed.kv.c[1].boxes = mboxes_empty.p;
    mixed.kv.c[1].view = identity.p;
    mg::hkv_moment_residual(mixed, rows, res_buf.p, res_buf.p + (size_t) rows * cols, nullptr);
    mg::attn_decode(mixed, rows, nullptr);
    const auto mixed_out = out.get();
    const int half = (rows / 2) * cols;
    check(!std::memcmp(mixed_out.data(), zero_drop.data(), half * 2) &&
          !std::memcmp(mixed_out.data() + half, dense.data() + half, (dense.size() - half) * 2),
          "mixed batch slots with/without moment residuals match solo controls");

    // Verify CUDA graph capture & replay across pruned-set transitions (0 -> pruned -> 0)!
    cudaStream_t st = nullptr;
    ck(cudaStreamCreate(&st));
    mg::hkv_moment_set_pruned(mboxes.p, max_pages, false, nullptr, 0, st);
    std::vector<int32_t> zero_view(mg::kHkvKeep + 1, 0);
    ck(cudaMemcpyAsync(dm.p, zero_view.data(), zero_view.size() * 4, cudaMemcpyHostToDevice, st));
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    ck(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
    mg::hkv_moment_residual(a_res, rows, res_buf.p, res_buf.p + (size_t) rows * cols, st);
    mg::attn_decode(a_res, rows, st);
    ck(cudaStreamEndCapture(st, &graph));
    ck(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    // Replay 1: n_pruned = 0 -> must match dense.
    ck(cudaGraphLaunch(exec, st));
    ck(cudaStreamSynchronize(st));
    check(std::memcmp(out.get().data(), dense.data(), dense.size() * 2) == 0,
          "captured graph replay at n_pruned=0 matches dense");
    // Replay 2: activate pruned set WITHOUT recapturing graph -> must match zero_drop!
    ck(cudaMemcpyAsync(dm.p, view.data(), view.size() * 4, cudaMemcpyHostToDevice, st));
    mg::hkv_moment_set_pruned(mboxes.p, max_pages, false, pruned.data(), (int) pruned.size(), st);
    ck(cudaGraphLaunch(exec, st));
    ck(cudaStreamSynchronize(st));
    check(std::memcmp(out.get().data(), zero_drop.data(), zero_drop.size() * 2) == 0,
          "captured graph replay after activating pruned set is bit-identical");
    // Replay 3: reset back to n_pruned = 0 -> matches dense again.
    ck(cudaMemcpyAsync(dm.p, zero_view.data(), zero_view.size() * 4, cudaMemcpyHostToDevice, st));
    mg::hkv_moment_set_pruned(mboxes.p, max_pages, false, nullptr, 0, st);
    ck(cudaGraphLaunch(exec, st));
    ck(cudaStreamSynchronize(st));
    check(std::memcmp(out.get().data(), dense.data(), dense.size() * 2) == 0,
          "captured graph replay after clearing pruned set returns to dense");
    ck(cudaGraphExecDestroy(exec));
    ck(cudaGraphDestroy(graph));
    ck(cudaStreamDestroy(st));

    // 4. Double-precision CPU reference for Zero-Drop Moment Residual + quality improvement vs naive drop.
    Error res_vs_cpu, drop_vs_dense, res_vs_dense;
    const int r = rows - 1;
    const auto kept = [&](int i) { return i / Page >= prefix || live[i / Page]; };
    for (int qh = 0; qh < H; ++qh) {
        const int h = qh / 16;
        const int at = (r * H + qh) * D;
        double m_all = -INFINITY;
        std::vector<double> kept_scores;
        std::vector<int> kept_ids;
        kept_scores.reserve(n - shift);
        kept_ids.reserve(n - shift);
        for (int i = 0; i <= pos[r]; ++i) {
            if (!kept(i)) continue;
            double dot = 0.0;
            const auto* kp = k.data() + (size_t) i * stride + offset + h * D;
            for (int d = 0; d < D; ++d) dot += (double) q[at + d] * __half2float(kp[d]);
            kept_scores.push_back(dot);
            kept_ids.push_back(i);
            m_all = std::max(m_all, dot);
        }
        std::vector<double> p_logz(pruned.size());
        for (size_t pi = 0; pi < pruned.size(); ++pi) {
            const auto& cen = centroids[(size_t) pruned[pi] * K + h];
            const double sk = __half2float(__ushort_as_half(cen.k_scale));
            double dot = 0.0;
            for (int d = 0; d < D; ++d) dot += (double) q[at + d] * cen.k_mu[d];
            p_logz[pi] = std::log((double) cen.n_tok) + sk * dot;
            m_all = std::max(m_all, p_logz[pi]);
        }
        double denom = 0.0, acc[D] = {};
        for (size_t ki = 0; ki < kept_ids.size(); ++ki) {
            const double w = std::exp(kept_scores[ki] - m_all);
            denom += w;
            const auto* vp = v.data() + (size_t) kept_ids[ki] * stride + offset + h * D;
            for (int d = 0; d < D; ++d) acc[d] += w * __half2float(vp[d]);
        }
        for (size_t pi = 0; pi < pruned.size(); ++pi) {
            const auto& cen = centroids[(size_t) pruned[pi] * K + h];
            const double sv = __half2float(__ushort_as_half(cen.v_scale));
            const double w = std::exp(p_logz[pi] - m_all);
            denom += w;
            for (int d = 0; d < D; ++d) acc[d] += w * sv * cen.v_bar[d];
        }
        for (int d = 0; d < D; ++d) {
            const double f = 1.0 / (1.0 + std::exp(-(double) gate[at + d]));
            const double ref_res = (acc[d] / denom) * f;
            res_vs_cpu.add(__bfloat162float(zero_drop[at + d]), ref_res);
            drop_vs_dense.add(__bfloat162float(dropped[at + d]), __bfloat162float(dense[at + d]));
            res_vs_dense.add(__bfloat162float(zero_drop[at + d]), __bfloat162float(dense[at + d]));
        }
    }
    res_vs_cpu.print("zero-drop vs double CPU");
    drop_vs_dense.print("naive-drop vs dense");
    res_vs_dense.print("zero-drop vs dense");
    check(std::isfinite(res_vs_cpu.rms()) && res_vs_cpu.rms() < 0.004,
          "zero-drop residual merge matches double CPU reference");
    check(res_vs_dense.rms() < drop_vs_dense.rms() * 0.5,
          "zero-drop moment residual cuts error vs dense by >2x over naive page dropping");
}
}  // namespace

int main(int argc, char** argv) {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices) return 77;
    const bool pooled = argc == 2 && std::strcmp(argv[1], "--bench-pooled") == 0;
    if (argc == 2 && std::strcmp(argv[1], "--bench-res") == 0) {
        run_moment_residual(true);
    } else if (argc == 2 && std::strcmp(argv[1], "--bench-tree") == 0) {
        run(131072, 16, true, true, true);
    } else if (pooled || (argc == 2 && std::strcmp(argv[1], "--bench") == 0)) {
        for (int n : {32768, 131072, 262144, 524288, 1048576})
            for (int rows : {1, 8, 16}) run(n, rows, true, pooled);
    } else {
        run(32768, 4, false);
        run(131137, 5, false);
        run_moment_residual(false);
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
