// tests/models/museglimmer/adapter_test.cpp - what the Muse Glimmer adapter answers (CPU only): its architecture, its
// caches, its turn and tool tokens, its card modes and its --spec checks; with a pack (argument or
// BASALT_MUSEGLIMMER_PACK), the pack's metadata and geometry. Cases follow PierpaoloPernici's community port.
#include "models/museglimmer/adapter.hpp"
#include "models/museglimmer/meta.hpp"
#include "models/museglimmer/model.hpp"

#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/program/grammar/tool_form.hpp"
#include "basalt/program/options.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>

using namespace basalt;
namespace mg = basalt::models::museglimmer;

namespace {

int g_failures = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL: %s\n", what);
        ++g_failures;
    }
}

void sweep_limits() {
    constexpr int width = 6656;
    constexpr uint64_t fixed = 773ull << 20;
    const uint64_t base = mg::sweep_bytes(1048063, mg::sweep_rows(1048063), width, 3583);
    const uint64_t whole = mg::sweep_bytes(1048063, 1048063 - 65536, width, 3583);
    const auto budget = mg::sweep_budget(base, whole, fixed, 40ull << 30);
    check(budget + fixed == (4ull << 30), "high headroom exceeds the combined KV budget");
    check(mg::sweep_budget(base, whole, fixed, 0) == base, "headroom failure must preserve load sizing");
    check(mg::sweep_budget(base, whole, fixed, 24ull << 30) == (3ull << 30), "intermediate memory budget");
    check(mg::sweep_budget(base, base, fixed, 40ull << 30) == base, "short input overallocated");
    int passes_full = 0;
    uint64_t read = 0;
    for (int64_t stop = 1048063; stop > 65536; ++passes_full) {
        const int64_t at = mg::sweep_begin(65536, stop, width, 1044480, budget);
        if (at >= stop) return check(false, "stalled adaptive sweep");
        read += (at - mg::kHkvRecent) / mg::kHkvPage * mg::kHkvPage * 13ull * mg::kHkvCellBytes;
        stop = at;
    }
    check(passes_full == 10 && read == 66903343104ull, "adaptive FP16 sweep traffic");
    for (int first : {65536, 65537, 67577}) {
        for (int64_t limit : {67584, 67591, 75783, 131071, 262144, 1048063, 1048576}) {
            for (int ring : {0, 2112}) {
                const int64_t tap = ring ? std::max<int64_t>(first, (limit - ring) / mg::kChunk * mg::kChunk) : limit;
                const int rows = std::min(mg::sweep_rows(limit), (int) (limit - first));
                const uint64_t bytes = mg::sweep_bytes(limit, rows, width, std::min<int64_t>(rows, limit - tap));
                int passes = 0;
                for (int64_t end = limit; end > first;) {
                    const int64_t at = mg::sweep_begin(first, end, width, tap, bytes);
                    check(at >= first && at < end && (at == first || at % mg::kChunk == 0), "invalid tile boundary");
                    if (at >= end || at < first) return;
                    const int64_t taps = std::max<int64_t>(0, end - std::max(at, tap));
                    check(mg::sweep_bytes(end, (int) (end - at), width, taps) <= bytes, "tile exceeds its budget");
                    int windows = 0;
                    for (int64_t p = at; p < end;) {
                        const int64_t next = std::min(end, (p / mg::kChunk + 1) * mg::kChunk);
                        windows += next - p <= mg::kRows;
                        p = next;
                    }
                    check(windows <= 1, "two short windows shared the decode scratch");
                    end = at;
                    ++passes;
                }
                if (limit == 1048063) check(passes <= 16, "unused layer workspace caused more reads");
            }
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    sweep_limits();
    const std::unique_ptr<model::ModelAdapter> a = mg::make_adapter();
    check(a != nullptr, "make_adapter() returns an adapter");
    if (!a) return 1;
    check(std::strcmp(a->arch(), mg::kArch) == 0, "the adapter answers for museglimmer");
    check(std::strcmp(a->pretokenizer().name, "museglimmer") == 0 && a->pretokenizer().ignore_merges,
          "its own split, ignoring merges as the release's tokenizer.json sets it");
    const program::GpuModes m = a->gpu_modes();
    check(m.peer == 0 && m.split == 8 && m.tensor == 0 && m.split_main_first, "a split over up to 8 cards, the main card first");
    const model::KvFormats kf = a->kv_formats();
    check(kf.size() == 8 && std::strcmp(kf[0].name, "fp16") == 0 && std::strcmp(kf[1].name, "fp8") == 0 &&
              std::strcmp(kf[2].name, "int8") == 0 && std::strcmp(kf[3].name, "nvfp4") == 0 &&
              std::strcmp(kf[4].name, "hkv") == 0 && kf[4].experimental &&
              std::strcmp(kf[5].name, "hkv-nvme") == 0 && kf[5].experimental &&
              std::strcmp(kf[6].name, "hkv-stream") == 0 && kf[6].experimental &&
              std::strcmp(kf[7].name, "hkv-stream-int8") == 0 && kf[7].experimental,
          "fp16 by default and four experimental HKV readers");
    const model::TokenNames n = a->token_names();
    check(n.eos.size() == 2 && n.eos[0] == "<|eot|>" && n.eos[1] == "<|end_of_text|>", "a reply ends on <|eot|>, not <|eom|>");
    check(n.turn == "<|start|>" && n.reply_role == "assistant" && n.system_role == "system", "the Atem turn and roles");
    check(n.image_pad == "<|patch|>" && n.video_pad == "<|video|>", "the media placeholders");
    const program::grammar::ToolForm tf = a->tool_form();
    check(tf.trigger == "<atem:function_calls>" && tf.text_end == "</atem:parameter>",
          "the Atem call form names its trigger and raw-value close");
    check(a->max_slots() > 1, "slots");
    {
        program::CommonOptions o;   // no pack: no drafter, so --spec falls back to plain decode
        o.spec = 16, o.spec_given = true;
        check(!a->finish_flags(o).has_value() && o.spec == 0, "--spec 16 without a drafter turns off");
        o.kv = "nvfp4";
        check(!a->finish_flags(o).has_value() && o.kv == "nvfp4", "--kv nvfp4 is taken");
        o.kv = "hkv";
        check(!a->finish_flags(o).has_value() && o.kv == "hkv" && o.lossy.size() == 1, "--kv hkv is opt-in and marked lossy");
        o.kv = "hkv-nvme", o.batch = 2;
        check(a->finish_flags(o).has_value(), "packed archive refuses a second slot");
        o.batch = 1;
        check(!a->finish_flags(o).has_value(), "packed archive takes a single slot");
        o.kv = "hkv-stream";
        o.lossy.clear();
        check(!a->finish_flags(o).has_value() && o.lossy.size() == 1, "streamed reader is opt-in and lossy");
        o.batch = 2;
        check(a->finish_flags(o).has_value(), "streamed archive refuses a second slot");
        o.batch = 1;
        o.kv_floor = 1024;
        check(a->finish_flags(o).has_value(), "streamed archive refuses a fixed pool");
        o.kv_floor = 0;
        o.kv = "hkv-stream-int8";
        o.lossy.clear();
        check(!a->finish_flags(o).has_value() && o.lossy.size() == 1, "INT8 archive is opt-in and lossy");
        o.batch = 2;
        check(a->finish_flags(o).has_value(), "INT8 archive refuses a second slot");
        o.batch = 1;
        o.kv = "k8v5";
        check(a->finish_flags(o).has_value(), "an unknown --kv is refused");
        o.kv = "int8", o.spec = 99;
        check(a->finish_flags(o).has_value(), "--spec past the widest window is refused");
    }
    const char* env = std::getenv("BASALT_MUSEGLIMMER_PACK");
    const std::string pack = argc > 1 ? argv[1] : env ? env : "";
    if (!pack.empty()) {
        core::ModelFile file;
        std::string err;
        if (!file.open(pack, err) || !file.load_meta(err) || !file.register_gguf_view(err)) {
            std::printf("FAIL: %s: %s\n", pack.c_str(), err.c_str());
            ++g_failures;
        } else {
            const GgufFile gg(pack);
            check(mg::validate_meta(gg).empty(), "the pack's metadata validates");
            const model::ModelDesc d = mg::describe_meta(gg);
            check(d.arch == "museglimmer" && d.n_layers == 52 && d.n_embd == 6656 && d.n_vocab == 202048,
                  "the pack's geometry: 52 layers, 6656 wide, 202048 tokens");
            const int block = gg.get("museglimmer.dflash.block_size") ? 16 : 0;
            program::CommonOptions o;
            o.model = pack;
            check(!a->finish_flags(o).has_value() && o.spec == block && a->planned_spec(o) == block,
                  "a pack with the drafter runs windows of its block (16) by default, one without plain decode");
        }
    }
    std::printf("%s\n", g_failures ? "FAILED" : "all ok");
    return g_failures ? 1 : 0;
}
