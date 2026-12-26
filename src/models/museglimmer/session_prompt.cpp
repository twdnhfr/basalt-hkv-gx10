// src/models/museglimmer/session_prompt.cpp - a Muse Glimmer session's prompt: the chunks of the canonical grid.
#include "models/museglimmer/session_internal.hpp"

#include "basalt/vision/video.hpp"

namespace basalt::models::museglimmer {

// A prompt read in pieces of the canonical grid (each ends at the next multiple of kChunk of the absolute position): a
// piece of more rows than a decode window runs the prompt path, a shorter one decode windows, so a prompt's rows take
// the same arithmetic in one call or one call a piece. A piece read beside batch windows (r.beside, on a worker thread)
// runs on the prompt path's stream, paced, or (a decode window's rows) on the side scratch launched direct: it shares
// no scratch, stream or graph with the windows.
model::Result Session::prefill_chunk(const model::PrefillRequest& r) {
    std::optional<core::OnDevice> on;
    if (r.beside) on.emplace(m_.device());
    if (stale_ && r.pos > 0) return stale();
    if (archive_.streaming && (r.pos < 0 || r.pos > (int64_t) hist_.size() || r.beside))
        return {model::Status::Refused, "museglimmer: hkv-stream requires a contiguous solo prompt"};
    if (r.pos + r.n_tokens > m_.context()) return {model::Status::Refused, "museglimmer: the prompt runs past the context"};
    if (auto b = archive_expand(r.pos); !b.ok()) return b;
    if (model::Result b = kv_back(r.pos + r.n_tokens); !b.ok()) return b;
    hist_.resize((size_t) std::min<int64_t>(r.pos, (int64_t) hist_.size()));
    const bool followup = archive_.streaming && archive_.cold && archive_.reusable;
    if (followup) {
        archive_.question_at = r.pos;
        archive_.observed = 0;
        if (auto b = start_turn(r.pos); !b.ok()) return b;
    }
    const int anchor = followup ? archive_.first_anchor(hist_, r.tokens, r.n_tokens) : 0;
    stale_ = true;   // until the rows are in (an error or an exception leaves it set)
    std::string err;
    const cudaStream_t ps = r.beside ? sh_->prompt.beside_stream() : stream_;
    if (r.beside) cudaStreamSynchronize(stream_);   // after the session's own work
    int windows = 0;
    for (int t0 = 0; t0 < r.n_tokens;) {
        if (r.stop && r.stop()) break;
        const int64_t at = r.pos + t0;
        int n = (int) std::min<int64_t>(r.n_tokens - t0, (at / kChunk + 1) * kChunk - at);
        // A causal anchor supplies evidence before the later question rows run
        // attention. Never rank a prefix with observations from a later row.
        if (followup && archive_.pending && t0 < anchor) n = std::min({n, kRows, anchor - t0});
        if (archive_.streaming && !followup && at >= kHkvArchiveMin &&
            (archive_.cold || r.pos + r.n_tokens > kStreamLimit)) {
            if (auto b = sweep_prompt(r, t0, r.n_tokens); !b.ok()) return b;
            if (t0 < r.n_tokens) return {};  // cancelled within a sweep, stale until position zero
            continue;
        }
        if (followup && t0) {
            if (at - archive_.cold >= 2 * kHkvRecent)
                if (auto b = archive_pack(at); !b.ok()) return b;
            if (auto b = kv_back(at + n); !b.ok()) return b;
        }
        if (n > kRows) {   // the prompt path
            try {
                if (m_.cut().split()) split_prompt(r.tokens + t0, nullptr, n, at);
                else sh_->prompt.chunk(r.tokens + t0, n, at, caches_, ps, r.beside, -1, followup ? &archive_ : nullptr);
            } catch (const std::exception& e) {
                return {model::Status::Error, std::string("museglimmer: the prompt: ") + e.what()};
            }
            if (ds_) sh_->prompt.draft_commit(*ds_, n, at, ps);
            if (!check(err)) return {model::Status::Error, "museglimmer: " + err};
            if (cudaStreamSynchronize(ps) != cudaSuccess) return {model::Status::Error, "museglimmer: the prompt failed"};
            if (archive_.scores && at + n >= kHkvArchiveMin) {
                archive_.observed = std::min(n, kHkvProbeRows);
                archive_.observed_at = at + n;
            }
            hist_.insert(hist_.end(), r.tokens + t0, r.tokens + t0 + n);
            head_rows_ = 0;     // no logits for these rows
        } else if (r.beside) {   // the side scratch, launched direct (a graph holds the scratch it was captured on)
            if (!sh_->side) return {model::Status::Error, "museglimmer: a chunk beside the windows of a start without them"};
            x_ = sh_->side.get();
            const int64_t keys = stage(r.tokens + t0, n, at, nullptr);
            body(n, 0, keys, logits_);
            draft_commit(x_->draft.dacc, n, at, stream_);
            x_ = sh_.get();
            if (!check(err) || cudaStreamSynchronize(stream_) != cudaSuccess) return {model::Status::Error, "museglimmer: the prompt failed"};
            hist_.insert(hist_.end(), r.tokens + t0, r.tokens + t0 + n);
        } else {
            if (!forward(r.tokens + t0, n, at, 0, err)) return {model::Status::Error, "museglimmer: " + err};
            draft_commit(x_->draft.dacc, n, at, stream_);
            hist_.insert(hist_.end(), r.tokens + t0, r.tokens + t0 + n);
            ++windows;
        }
        if (archive_.scores && n <= kRows && at + n >= kHkvArchiveMin) {
            archive_.observed = archive_.pending ? n : (at == archive_.observed_at ? std::max(1, archive_.observed) : 1);
            archive_.observed_at = at + n;
        }
        t0 += n;
        if (followup && archive_.pending && t0 == anchor && t0 < r.n_tokens)
            if (auto b = archive_pack(r.pos + t0); !b.ok()) return b;
        if (r.progress && (n > kRows || windows % 64 == 0 || t0 == r.n_tokens)) {
            cudaStreamSynchronize(stream_);
            r.progress(t0);
        }
    }
    if (cudaStreamSynchronize(stream_) != cudaSuccess) return {model::Status::Error, "museglimmer: the prompt failed"};
    // A long continuation can introduce a second topic after the first
    // selection. Let the final committed chunk condition the next decode.
    if (followup && r.n_tokens > kHkvProbeRows) archive_.pending = true;
    stale_ = false;
    return {};
}

// ---- [vision] pictures (vision/encoder.hpp): each <|patch|> run's rows are the projector's, read in place of the tokens'
// embeddings after their norm, at plain sequential positions and under the causal mask, as a prompt's chunks are.
model::Result Session::lend_encoder() {
    vision::ImageEncoder& enc = m_.encoder();
    if (!enc.staged()) return {model::Status::NotImplemented, "museglimmer: started without --vision"};
    if (cudaStreamSynchronize(stream_) != cudaSuccess) return {model::Status::Error, "museglimmer: the session stream failed"};
    // ENC runs between calls, each of which syncs its stream: nothing reads the prompt path's buffers until they come back
    Shared* sh = sh_.get();
    const uint64_t spare = m_.card_spare();
    enc.set_lender({[sh, spare](uint64_t want, std::string& e) {
                        sh->prompt.park();
                        size_t free_b = 0, total_b = 0;
                        cudaMemGetInfo(&free_b, &total_b);
                        if (free_b >= want + spare) return true;
                        std::string ue;
                        if (!sh->prompt.unpark(ue)) basalt::log::error("basalt museglimmer", "the prompt path's buffers: %s", ue.c_str());
                        e = "no device memory for the image encoder (" + std::to_string((unsigned long long) (want >> 20)) +
                            " MiB beside the card's " + std::to_string((unsigned long long) (spare >> 20)) + " MiB spare; " +
                            std::to_string((unsigned long long) (free_b >> 20)) + " MiB free with the prompt path's buffers lent)";
                        return false;
                    },
                    [sh] {
                        std::string e;
                        if (!sh->prompt.unpark(e)) {   // no prompt may run without them: the card is out of memory it just had
                            basalt::log::error("basalt museglimmer",
                                               "the prompt path's buffers lent to the image encoder cannot come back: %s", e.c_str());
                            std::abort();
                        }
                    }});
    return {};
}

model::Result Session::encode_image(const uint8_t* data, size_t bytes, std::vector<float>& rows, int& n_rows, model::ImageGrid& grid) {
    if (model::Result r = lend_encoder(); !r.ok()) return r;
    std::string err;
    if (!m_.encoder().encode(data, bytes, rows, n_rows, err)) return {model::Status::Error, "museglimmer: " + err};
    grid = {};
    return {};
}

// A video as MuseGlimmerVideoProcessor reads it: frames sampled at `fps` (at most max_frames, an even count), decoded at
// their own size, each pair resized to the video plan and encoded as one group; a group's time is its first frame's.
model::Result Session::encode_video(const std::string& path, double fps, int max_frames,
                                    const std::function<bool(const std::vector<float>& rows, int n)>& group, int& groups,
                                    model::ImageGrid& grid, std::vector<double>& times) {
    if (model::Result r = lend_encoder(); !r.ok()) return r;
    vision::ImageEncoder& enc = m_.encoder();
    const vision::Geometry& vg = enc.geometry();
    basalt::vision::VideoOptions vo;
    const int most = std::min(max_frames, vg.video_max_frames);
    const double rate = vision::sample_rate(fps, vg);
    vo.sample = [&](int64_t total, double src_fps) { return vision::sample_frames(total, src_fps, rate, most); };
    vo.source_size = true;
    vo.max_held_pixels = 1ll << 30;   // the frames at their own size, 3 GiB of RGB at most
    basalt::vision::Video v;
    std::string err;
    if (!basalt::vision::read_video(path, vo, v, err)) return {model::Status::Error, "museglimmer: " + err};
    const int n = (int) v.indices.size();
    int per = 0;
    if (!enc.encode_frames(v.frames, n, v.canvas.w, v.canvas.h, group, per, err)) return {model::Status::Error, "museglimmer: " + err};
    groups = (n + 1) / 2;
    const vision::ImagePlan p = vision::plan_video(v.canvas.w, v.canvas.h, vg);
    grid = {p.cols, p.rows};
    times.clear();
    for (int g = 0; g < groups; ++g) times.push_back((double) v.indices[(size_t) (2 * g)] / (v.fps > 0 ? v.fps : 24.0));
    return {};
}

void Session::images_done() { m_.encoder().release(); }

model::Result Session::prefill_embeddings(const float* rows, int n_rows, int64_t pos, model::ImageGrid,
                                          const model::PrefillCallbacks&) {
    if (stale_ && pos > 0) return stale();
    if (archive_.streaming && (pos < 0 || pos > (int64_t) hist_.size()))
        return {model::Status::Refused, "museglimmer: hkv-stream requires a contiguous image prefix"};
    if (n_rows < 1) return {model::Status::Error, "museglimmer: a picture of no rows"};
    if (pos + n_rows > m_.context()) return {model::Status::Refused, "museglimmer: the prompt runs past the context"};
    if (auto b = archive_expand(pos); !b.ok()) return b;
    if (model::Result b = kv_back(pos + n_rows); !b.ok()) return b;
    m_.encoder().release();   // the prompt path's buffers back, should a request read rows without images_done
    hist_.resize((size_t) std::min<int64_t>(pos, (int64_t) hist_.size()));
    stale_ = true;   // until the rows are in
    std::string err;
    const int E = g_.n_embd;
    for (int t0 = 0; t0 < n_rows;) {   // pieces of the canonical grid, as prefill_chunk reads a prompt
        const int64_t at = pos + t0;
        const int n = (int) std::min<int64_t>(n_rows - t0, (at / kChunk + 1) * kChunk - at);
        if (archive_.streaming && at >= kHkvArchiveMin) {
            if (!archive_.cold)
                if (auto b = archive_pack(at); !b.ok()) return b;
            if (auto b = start_turn(at); !b.ok()) return b;
            if (auto b = kv_back(at + n); !b.ok()) return b;
        }
        try {
            if (m_.cut().split()) split_prompt(nullptr, rows + (size_t) t0 * E, n, at);
            else sh_->prompt.picture(rows + (size_t) t0 * E, n, at, caches_, stream_, -1, archive_.streaming ? &archive_ : nullptr);
        } catch (const std::exception& e) {
            return {model::Status::Error, std::string("museglimmer: the picture: ") + e.what()};
        }
        if (!check(err)) return {model::Status::Error, "museglimmer: " + err};
        if (archive_.streaming && at + n >= kHkvArchiveMin) {
            archive_.observed = std::min(n, kHkvProbeRows);
            archive_.observed_at = at + n;
        }
        hist_.insert(hist_.end(), (size_t) n, g_.image_token);
        t0 += n;
    }
    head_rows_ = 0;   // no logits for these rows
    if (cudaStreamSynchronize(stream_) != cudaSuccess) return {model::Status::Error, "museglimmer: the picture failed"};
    stale_ = false;
    return {};
}

}  // namespace basalt::models::museglimmer
