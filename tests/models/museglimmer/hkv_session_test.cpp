// Real Muse session, synthetic prompt. The model's global cells must survive compression,
// a shifted continuation, a second prompt and a slot reset without retaining old pages.
#include "models/museglimmer/adapter.hpp"
#include "models/museglimmer/archive.hpp"
#include "basalt/adapter/adapter.hpp"
#include "basalt/core/checkpoint_transfer.hpp"
#include "basalt/core/conversation_cache.hpp"
#include "basalt/platform/file.hpp"

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <vector>

using namespace basalt;
namespace {

void check(bool value, const char* text) {
    if (!value) throw std::runtime_error(text);
}
void need(const model::Result& result) {
    if (!result.ok()) throw std::runtime_error(result.message);
}
std::vector<int32_t> fixture(int64_t pos, int count) {
    std::vector<int32_t> input(count);
    for (int i = 0; i < count; ++i) input[i] = 1000 + (int32_t) (((i + pos) * 7919) % 100000);
    return input;
}
void prefill(model::ModelSession& session, int64_t pos, int count, int shift = 0) {
    const auto input = fixture(pos + shift, count);
    model::PrefillRequest req;
    req.tokens = input.data();
    req.n_tokens = req.total_tokens = count;
    req.pos = pos;
    need(session.prefill_chunk(req));
}
int step(model::ModelSession& session, int pos, int32_t tok) {
    int32_t next = -1;
    model::DecodeRequest d;
    d.tokens = &tok;
    d.next_token = &next;
    d.pos = pos;
    d.n_tokens = 1;
    need(session.decode_window(d));
    check(next >= 0, "missing next token");
    return next;
}

// Two different prefixes and their solo controls. Cross a refresh boundary so the page
// selection must see each slot's own observations, even on a captured batch replay.
void batch_test(const char* pack, const char* kv_mode = "hkv") {
    auto adapter = models::museglimmer::make_adapter();
    model::LoadRequest req;
    req.paths = {pack};
    req.max_context = 73728;
    req.kv = kv_mode;
    req.sessions = 4;
    req.spec = 0;
    req.draft = false;
    model::Started engine;
    need(adapter->start(req, engine));
    check(engine.sessions.size() == 4, "expected four RAM slots");
    const int length[] = {65807, 70031};
    model::ModelSession* slots[4];
    for (int i = 0; i < 4; ++i) {
        slots[i] = engine.sessions[i].get();
        need(slots[i]->prepare());
        prefill(*slots[i], 0, length[i % 2]);
    }
    const int vocab = (int) engine.model->desc().n_vocab;
    std::vector<float> solo(vocab), batch(vocab);
    for (int start = 0; start <= 144; start += 8) {
        model::DecodeRequest requests[4];
        int32_t tokens[2][8], next[4] = {};
        for (int i = 0; i < 2; ++i)
            for (int j = 0; j < 8; ++j) tokens[i][j] = 1000 + (i + 1) * 317 + (start + j) * 23;
        for (int i = 0; i < 4; ++i) {
            auto& d = requests[i];
            d.tokens = tokens[i % 2];
            d.pos = length[i % 2] + start;
            d.n_tokens = 8;
            d.next_token = &next[i];
        }
        need(slots[0]->decode_batch(slots, requests, 2));
        for (int i = 0; i < 2; ++i) {
            need(slots[i + 2]->decode_window(requests[i + 2]));
            check(next[i] == next[i + 2], "a batch pick differs from its solo control");
            need(slots[i]->copy_logits(0, batch.data()));
            need(slots[i + 2]->copy_logits(0, solo.data()));
            check(batch == solo, "a batch changed its slot's logits");
        }
    }
    std::printf("ok %s: two concurrent contexts vs solo controls before and after refresh\n", kv_mode);
}

// Compare the staged prefill to the previous NVMe reader, then ask two
// different questions at the same checkpoint and branch back to the first.
void stream_test(const char* pack, const char* kv_mode) {
    const bool compressed = std::strcmp(kv_mode, "hkv-stream-int8") == 0;
    const bool wht4 = std::strcmp(kv_mode, "hkv-stream-wht4") == 0;
    const bool res = std::strcmp(kv_mode, "hkv-stream-res") == 0 || wht4;
    const bool quant = compressed || wht4;
    constexpr int boundary = 65536 + 2048;
    constexpr int n = boundary + 13 * 2048 + 7;
    std::vector<core::ConversationKv> reference;
    std::vector<float> logits;
    uint64_t full = 0;
    for (bool streamed : {false, true}) {
        if ((quant || res) && !streamed) continue;
        auto adapter = models::museglimmer::make_adapter();
        model::LoadRequest req;
        req.max_context = 131072;
        req.paths = {pack};
        req.sessions = 1;
        req.kv = streamed ? kv_mode : "hkv-nvme";
        req.spec = 16;
        req.draft = true;
        model::Started engine;
        need(adapter->start(req, engine));
        auto& session = *engine.sessions.front();
        need(session.prepare());
        need(session.kv_back(req.max_context));
        const auto reserved = session.kv_by_card().at(0).bytes;
        if (!streamed) full = reserved;
        else if (!quant && !res) check(reserved + (uint64_t) (req.max_context - 67584) * 13 * 1024 * 9 / 10 < full, "full context reserved");
        prefill(session, 0, boundary);
        prefill(session, boundary, 7);   // a short window immediately beyond the physical mapping
        prefill(session, boundary + 7, n - boundary - 7);
        std::vector<core::ConversationKv> image;
        need(session.save_cells(image, n));
        auto compare = [&] {
            check(image.size() == reference.size() && reference.size() == 13, "snapshot layer count");
            for (size_t i = 0; i < image.size(); ++i)
                check(image[i].k == reference[i].k && image[i].v == reference[i].v, "different FP16 prefix cells");
        };
        const int vocab = (int) engine.model->desc().n_vocab;
        if (!streamed) {
            reference = std::move(image);
            step(session, n, 954);
            logits.resize(vocab);
            need(session.copy_logits(0, logits.data()));
            continue;
        }
        if (quant || res) reference = std::move(image);
        else compare();
        const auto active = session.kv_by_card().at(0).bytes;
        check(active < reserved, "sweep failed to release unused cells");
        core::RunningState rs;
        need(session.running_state(n, true, rs));
        std::vector<uint8_t> ring(rs.bytes());
        std::string err;
        check(core::running_copy_out(rs, ring.data(), err), "reading the checkpoint failed");
        step(session, n, 954);
        std::vector<float> check_logits(vocab);
        need(session.copy_logits(0, check_logits.data()));
        if (!quant && !res) check(logits == check_logits, "single-turn logits differ after a multi-sweep prefill");
        const auto branch = [&](int len, int shift) {
            core::RunningState restore;
            need(session.running_state(n, false, restore));
            check(core::running_copy_in(restore, ring.data(), err), "writing the checkpoint failed");
            need(session.running_restored(n, ring.data()));
            prefill(session, n, len, shift);
            step(session, n + len, 954);
            check(session.kv_by_card().at(0).bytes <= active, "a follow-up expanded the archive");
            std::vector<float> got(vocab);
            need(session.copy_logits(0, got.data()));
            return got;
        };
        const auto a = branch(42, 0), b = branch(7, 37);
        check(a != b && a == branch(42, 0), "the previous question leaked into a checkpoint");
        check(b == branch(7, 37), "short prompt graph reused the wrong view");
        need(session.save_cells(image, n));
        compare();
        branch(9250, 163);
        const auto rolled = branch(42, 0);
        if (quant) {
            // Formerly live FP16 pages may now have crossed the quantized archive boundary.
            check(rolled == branch(42, 0), "repeated rewind changed the same quantized prefix");
        } else {
            check(a == rolled, "rolling a long continuation changed the shared prefix");
        }
        need(session.save_cells(image, n));
        if (!quant) compare();
        session.kv_trim(0);
        need(session.prepare());
        need(session.restore_cells(reference, n));
        const auto history = fixture(0, n);
        need(session.set_history(history.data(), n));
        if (!wht4) check(a == branch(42, 0), "parked conversation restored a different prefix");
        else {
            const auto imp = branch(42, 0);
            check(imp == branch(42, 0), "wht4 restored prefix not deterministic across branches");
        }
        need(session.save_cells(image, n));
        if (!wht4) compare();
        session.kv_trim(0);
        prefill(session, 0, 64);
        step(session, 64, 954);
        model::DecodeRequest gap;
        gap.tokens = history.data();
        gap.pos = n;
        gap.n_tokens = 1;
        check(!session.decode_window(gap).ok(), "accepted a discontinuous prefix");
        std::printf("ok %s: snapshot, branches, long rewind, export/import, slot reuse, bytes=%llu/%llu/%llu\n",
                    kv_mode, (unsigned long long) full, (unsigned long long) reserved, (unsigned long long) active);
    }
}

// Teacher-forced logit KLD & top-1 agreement vs full FP16 on real token IDs.
void kld_eval(const char* pack, const char* ids_file, int target_ctx) {
    std::vector<int32_t> tokens;
    if (ids_file && *ids_file) {
        FILE* f = std::fopen(ids_file, "r");
        check(f != nullptr, "cannot open token IDs file");
        int32_t id = 0;
        while (std::fscanf(f, "%d", &id) == 1) {
            tokens.push_back(id);
            int ch = std::fgetc(f);
            if (ch != ',' && ch != ' ' && ch != '\n' && ch != '\r' && ch != '\t' && ch != EOF) std::ungetc(ch, f);
            if ((int) tokens.size() >= target_ctx + 64) break;
        }
        std::fclose(f);
    }
    if ((int) tokens.size() < target_ctx + 32) {
        const auto synth = fixture(0, target_ctx + 64);
        tokens.insert(tokens.end(), synth.begin(), synth.end());
    }
    constexpr int eval_steps = 32;
    const int n = target_ctx;
    std::vector<std::vector<float>> ref_logits;
    std::vector<int32_t> ref_tokens;
    auto run_mode = [&](const char* kv_mode, const char* adapter_path = nullptr) {
        auto adapter = models::museglimmer::make_adapter();
        model::LoadRequest req;
        req.paths = {pack};
        req.max_context = n + 2048;
        req.sessions = 1;
        req.kv = kv_mode;
        req.draft = false;
        req.spec = 0;
        if (adapter_path && *adapter_path) {
            std::string aerr;
            check(basalt::adapter::parse(std::string(adapter_path) + ",name=test", req.adapters, aerr), aerr.c_str());
        }
        model::Started engine;
        need(adapter->start(req, engine));
        auto& sess = *engine.sessions.front();
        need(sess.prepare());
        if (adapter_path && *adapter_path) {
            bool known = false;
            const uint64_t aid = sess.adapter_id("test", known);
            check(known, "failed to find loaded LoRA adapter");
            sess.set_adapter(aid);
        }
        model::PrefillRequest pr;
        pr.tokens = tokens.data();
        pr.n_tokens = pr.total_tokens = n;
        pr.pos = 0;
        need(sess.prefill_chunk(pr));
        const int vocab = (int) engine.model->desc().n_vocab;
        std::vector<float> cur(vocab);
        double kld_sum = 0.0, kld_max = 0.0, rms_sq = 0.0, rms_ref = 0.0;
        int top1_ok = 0, top5_ok = 0;
        cudaEvent_t ev0, ev1;
        cudaEventCreate(&ev0);
        cudaEventCreate(&ev1);
        float decode_ms = 0.f;
        int32_t tok = tokens[n];
        for (int s = 0; s < eval_steps; ++s) {
            if (s == 2) cudaEventRecord(ev0);
            int32_t next = -1;
            model::DecodeRequest d;
            d.tokens = &tok;
            d.next_token = &next;
            d.pos = n + s;
            d.n_tokens = 1;
            need(sess.decode_window(d));
            need(sess.copy_logits(0, cur.data()));
            if (std::strcmp(kv_mode, "fp16") == 0) {
                ref_logits.push_back(cur);
                ref_tokens.push_back(next);
            } else {
                const auto& ref = ref_logits[(size_t) s];
                float m_ref = -INFINITY, m_cur = -INFINITY;
                for (int v = 0; v < vocab; ++v) {
                    if (ref[v] > m_ref) m_ref = ref[v];
                    if (cur[v] > m_cur) m_cur = cur[v];
                }
                double z_ref = 0.0, z_cur = 0.0;
                for (int v = 0; v < vocab; ++v) {
                    z_ref += std::exp((double) (ref[v] - m_ref));
                    z_cur += std::exp((double) (cur[v] - m_cur));
                }
                const double log_zr = std::log(z_ref), log_zc = std::log(z_cur);
                double kl = 0.0;
                for (int v = 0; v < vocab; ++v) {
                    const double lp_r = (double) (ref[v] - m_ref) - log_zr;
                    const double lp_c = (double) (cur[v] - m_cur) - log_zc;
                    const double p_r = std::exp(lp_r);
                    if (p_r > 1e-12) kl += p_r * (lp_r - lp_c);
                    const double diff = (double) cur[v] - (double) ref[v];
                    rms_sq += diff * diff;
                    rms_ref += (double) ref[v] * (double) ref[v];
                }
                kld_sum += kl;
                kld_max = std::max(kld_max, kl);
                if (next == ref_tokens[(size_t) s]) ++top1_ok;
                // Check if ref top-1 is in cur's top-5.
                int better = 0;
                const float ref_score = cur[(size_t) ref_tokens[(size_t) s]];
                for (int v = 0; v < vocab; ++v)
                    if (cur[v] > ref_score) ++better;
                if (better < 5) ++top5_ok;
            }
            tok = ref_tokens[(size_t) s];
        }
        cudaEventRecord(ev1);
        cudaEventSynchronize(ev1);
        cudaEventElapsedTime(&decode_ms, ev0, ev1);
        cudaEventDestroy(ev0);
        cudaEventDestroy(ev1);
        const uint64_t kv_bytes = sess.kv_by_card().at(0).bytes;
        const double tok_s = (double) (eval_steps - 2) / (decode_ms * 1e-3);
        if (std::strcmp(kv_mode, "fp16") == 0) {
            std::printf("KLD_ROW mode=%s ctx=%d kv_mib=%.1f tok_s=%.2f kld_mean=0 kld_max=0 top1=%d/%d top5=%d/%d logit_rms=0\n",
                        kv_mode, n, kv_bytes / 1048576.0, tok_s, eval_steps, eval_steps, eval_steps, eval_steps);
        } else {
            std::printf("KLD_ROW mode=%s ctx=%d kv_mib=%.1f tok_s=%.2f kld_mean=%.6f kld_max=%.6f top1=%d/%d top5=%d/%d logit_rms=%.6f\n",
                        kv_mode, n, kv_bytes / 1048576.0, tok_s, kld_sum / eval_steps, kld_max, top1_ok, eval_steps,
                        top5_ok, eval_steps, std::sqrt(rms_sq / std::max(rms_ref, 1e-30)));
        }
        std::fflush(stdout);
    };
    for (const char* m : {"fp16", "hkv", "hkv-res", "hkv-stream-int8", "hkv-stream-res", "hkv-stream-wht4"})
        run_mode(m);
}

}  // namespace

int main(int argc, char** argv) try {
    int devices = 0;
    const bool batch = argc > 1 && std::strcmp(argv[1], "--batch") == 0;
    const bool batch_res = argc > 1 && std::strcmp(argv[1], "--batch-res") == 0;
    const bool kld = argc > 1 && std::strcmp(argv[1], "--kld") == 0;
    const char* stream_kv = nullptr;
    if (argc > 1) {
        if (std::strcmp(argv[1], "--stream") == 0) stream_kv = "hkv-stream";
        else if (std::strcmp(argv[1], "--stream-int8") == 0) stream_kv = "hkv-stream-int8";
        else if (std::strcmp(argv[1], "--stream-res") == 0) stream_kv = "hkv-stream-res";
        else if (std::strcmp(argv[1], "--stream-wht4") == 0) stream_kv = "hkv-stream-wht4";
    }
    const bool flag_arg = batch || batch_res || kld || stream_kv != nullptr;
    const char* pack = argc > 1 && !flag_arg ? argv[1] : std::getenv("BASALT_MUSEGLIMMER_PACK");
    if (!pack || !*pack || cudaGetDeviceCount(&devices) != cudaSuccess || !devices) return 77;
    if (batch || batch_res) {
        batch_test(pack, batch_res ? "hkv-res" : "hkv");
        return 0;
    }
    if (kld) {
        const char* ids = argc > 2 ? argv[2] : nullptr;
        const int ctx = argc > 3 ? std::atoi(argv[3]) : 131072;
        kld_eval(pack, ids, ctx);
        return 0;
    }
    int fd = platform::open_scratch_unbuffered();
    if (fd < 0) return 77;
    platform::close_fd(fd);
    if (stream_kv) {
        stream_test(pack, stream_kv);
        return 0;
    }
    auto adapter = models::museglimmer::make_adapter();
    model::LoadRequest req;
    constexpr int n = 65536 + 481;
    req.paths = {pack};
    req.max_context = n + 4096;
    req.sessions = 1;
    req.kv = "hkv-nvme";
    req.draft = false;
    req.spec = 0;
    model::Started engine;
    need(adapter->start(req, engine));
    auto& sess = *engine.sessions.front();
    need(sess.prepare());
    prefill(sess, 0, n);
    std::vector<core::ConversationKv> before, after;
    need(sess.save_cells(before, n));
    check(before.size() == 13, "wrong layer count");
    const auto full = sess.kv_by_card().at(0).bytes;
    int tok = 954;
    for (int i = 0; i < 6; ++i) tok = step(sess, n + i, tok);
    const auto active = sess.kv_by_card().at(0).bytes;
    std::printf("dense_backing=%llu active_backing=%llu\n", (unsigned long long) full, (unsigned long long) active);
    const uint64_t expected = (n - models::museglimmer::Archive::retained - 2 * models::museglimmer::kHkvRecent) * 13ull * 1024;
    check(active + expected * 9 / 10 < full, "the archived portion is still backed");
    // A follow-up prompt must bring back the full prefix before it runs attention.
    prefill(sess, n + 6, 40);
    need(sess.save_cells(after, n));
    check(before.size() == after.size(), "restore changed the number of layers");
    for (size_t i = 0; i < before.size(); ++i)
        check(before[i].k == after[i].k && before[i].v == after[i].v, "a prefix cell changed");
    check(sess.kv_by_card().at(0).bytes >= full, "second turn did not expand the prefix");
    step(sess, n + 46, tok);
    check(sess.kv_by_card().at(0).bytes < full, "second turn was not archived");
    sess.kv_trim(0);
    check(sess.kv_by_card().at(0).bytes == 0, "idle slot retained pages");
    prefill(sess, 0, 100);
    step(sess, 100, tok);
    std::puts("ok real model, follow-up, byte-exact archive, slot reuse");
    return 0;
} catch (const std::exception& e) {
    std::printf("FAIL %s\n", e.what());
    return 1;
}
