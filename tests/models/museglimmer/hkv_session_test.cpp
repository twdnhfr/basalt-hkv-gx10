// Real Muse session, synthetic prompt. The model's global cells must survive compression,
// a shifted continuation, a second prompt and a slot reset without retaining old pages.
#include "models/museglimmer/adapter.hpp"
#include "models/museglimmer/archive.hpp"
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
void batch_test(const char* pack) {
    auto adapter = models::museglimmer::make_adapter();
    model::LoadRequest req;
    req.paths = {pack};
    req.max_context = 73728;
    req.kv = "hkv";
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
    std::puts("ok two concurrent contexts vs solo controls before and after refresh");
}

// Compare the staged prefill to the previous NVMe reader, then ask two
// different questions at the same checkpoint and branch back to the first.
void stream_test(const char* pack, bool compressed) {
    constexpr int boundary = 65536 + 2048;
    constexpr int n = boundary + 13 * 2048 + 7;
    std::vector<core::ConversationKv> reference;
    std::vector<float> logits;
    uint64_t full = 0;
    for (bool streamed : {false, true}) {
        if (compressed && !streamed) continue;
        auto adapter = models::museglimmer::make_adapter();
        model::LoadRequest req;
        req.max_context = 131072;
        req.paths = {pack};
        req.sessions = 1;
        req.kv = compressed ? "hkv-stream-int8" : streamed ? "hkv-stream" : "hkv-nvme";
        req.spec = 16;
        req.draft = true;
        model::Started engine;
        need(adapter->start(req, engine));
        auto& session = *engine.sessions.front();
        need(session.prepare());
        need(session.kv_back(req.max_context));
        const auto reserved = session.kv_by_card().at(0).bytes;
        if (!streamed) full = reserved;
        else if (!compressed) check(reserved + (uint64_t) (req.max_context - 67584) * 13 * 1024 * 9 / 10 < full, "full context reserved");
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
        if (compressed) reference = std::move(image);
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
        if (!compressed) check(logits == check_logits, "single-turn logits differ after a multi-sweep prefill");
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
        if (compressed) {
            // Formerly live FP16 pages may now have crossed the INT8 boundary.
            check(rolled == branch(42, 0), "repeated rewind changed the same quantized prefix");
        } else {
            check(a == rolled, "rolling a long continuation changed the shared prefix");
        }
        need(session.save_cells(image, n));
        if (!compressed) compare();
        session.kv_trim(0);
        need(session.prepare());
        need(session.restore_cells(reference, n));
        const auto history = fixture(0, n);
        need(session.set_history(history.data(), n));
        check(a == branch(42, 0), "parked conversation restored a different prefix");
        need(session.save_cells(image, n));
        compare();
        session.kv_trim(0);
        prefill(session, 0, 64);
        step(session, 64, 954);
        model::DecodeRequest gap;
        gap.tokens = history.data();
        gap.pos = n;
        gap.n_tokens = 1;
        check(!session.decode_window(gap).ok(), "accepted a discontinuous prefix");
        std::printf("ok %s, branches, long rewind, export/import, slot reuse, bytes=%llu/%llu/%llu\n",
                    compressed ? "INT8 snapshot reconstruction" : "identical cells and first logits",
                    (unsigned long long) full, (unsigned long long) reserved, (unsigned long long) active);
    }
}

}  // namespace

int main(int argc, char** argv) try {
    int devices = 0;
    const bool batch = argc > 1 && std::strcmp(argv[1], "--batch") == 0;
    const bool compressed = argc > 1 && std::strcmp(argv[1], "--stream-int8") == 0;
    const bool streamed = compressed || (argc > 1 && std::strcmp(argv[1], "--stream") == 0);
    const char* pack = argc > 1 && !batch && !streamed ? argv[1] : std::getenv("BASALT_MUSEGLIMMER_PACK");
    if (!pack || !*pack || cudaGetDeviceCount(&devices) != cudaSuccess || !devices) return 77;
    if (batch) {
        batch_test(pack);
        return 0;
    }
    int fd = platform::open_scratch_unbuffered();
    if (fd < 0) return 77;
    platform::close_fd(fd);
    if (streamed) {
        stream_test(pack, compressed);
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
