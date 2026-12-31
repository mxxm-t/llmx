#pragma once
// The help pages: the overview and each command's page, every default printed from its owner.

#include <cstddef>
#include <ostream>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>
#include "core/build_id.hpp"
#include "cli/flags.hpp"
#include "cli/model_command.hpp"
#include "inference/drafts.hpp"
#include "inference/load.hpp"
#include "inference/sampler.hpp"
#include "model/runtime.hpp"
#include "server/api.hpp"

namespace {

// Writes the overview, or `command`'s page, to `out`; false when there is no such command.
bool print_usage(const std::string& command, std::ostream& out) {
    if (!command.empty() && command != "chat" && command != "generate" &&
        command != "serve" && command != "pull" && command != "info" &&
        command != "quantize" && command != "dequantize" && command != "tokenize" &&
        command != "detokenize" && command != "logits" && command != "perplexity" && command != "route-profile" &&
        command != "bench") return false;
    const FlagScope scope = command == "bench" ? FlagScope::bench : FlagScope::non_bench;
    const auto option_label = [scope](std::string_view flag, std::string_view value = {}) {
        const auto* option = option_spelling(flag, scope);
        std::string label;
        if (option) {
            label = option->short_form;
            label += ", ";
        }
        label += flag;
        label += value;
        if (option && !option->legacy.empty()) {
            label += ", ";
            label += option->legacy;
        }
        return label;
    };
    std::ostringstream page;
    auto write_page = [&] {
        std::istringstream input(page.str());
        std::vector<std::string> lines;
        std::string line;
        std::size_t description_column = 0;
        while (std::getline(input, line)) {
            const bool option = line.rfind("  --", 0) == 0;
            const bool synopsis = command.empty() && line.rfind("  ", 0) == 0;
            const std::size_t separator = option || synopsis ? line.find("  ", 2) : std::string::npos;
            if (separator != std::string::npos) {
                const std::string_view name(line.data() + 2, separator - 2);
                std::size_t width = name.size();
                if (option) {
                    const std::size_t space = name.find(' ');
                    const auto value = space == std::string_view::npos ? std::string_view{} : name.substr(space);
                    const std::string label = option_label(name.substr(0, space), value);
                    line.replace(2, width, label);
                    width = label.size();
                }
                description_column = std::max(description_column, width + 4);
            }
            lines.push_back(std::move(line));
        }
        bool first = true;
        const auto emit_line = [&](const std::string& prefix, const std::string& body) {
            if (!first) out << '\n';
            first = false;
            out << prefix << body;
        };
        const auto emit_wrapped = [&](std::string prefix, std::string body, std::size_t continuation_width) {
            const std::string continuation(continuation_width, ' ');
            if (prefix.size() >= 80) {
                emit_line(prefix, body);
                return;
            }
            while (prefix.size() + body.size() > 80) {
                const std::size_t room = 80 - prefix.size();
                const std::size_t cut = body.rfind(' ', room);
                if (cut == std::string::npos || cut == 0) break;
                emit_line(prefix, body.substr(0, cut));
                body.erase(0, cut + 1);
                prefix = continuation;
            }
            emit_line(prefix, body);
        };
        for (std::size_t i = 0; i < lines.size(); ++i) {
            line = lines[i];
            std::size_t indent = 0;
            while (indent < line.size() && line[indent] == ' ') ++indent;
            std::string prefix = line.substr(0, indent);
            std::string body = line.substr(indent);
            const bool listed = indent == 2 && !body.empty() && (body[0] == '-' || command.empty());
            if (listed) {
                const std::size_t separator = body.find("  ");
                if (separator != std::string::npos) {
                    prefix = "  " + body.substr(0, separator);
                    prefix.append(description_column - prefix.size(), ' ');
                    body = body.substr(separator);
                    while (!body.empty() && body[0] == ' ') body.erase(body.begin());
                }
                while (i + 1 < lines.size()) {
                    const std::string& next = lines[i + 1];
                    const std::size_t next_indent = next.find_first_not_of(' ');
                    if (next_indent < 20 || next_indent == std::string::npos) break;
                    body += " " + next.substr(next_indent);
                    ++i;
                }
                emit_wrapped(prefix, std::move(body), description_column);
                continue;
            }
            if (indent >= 20 && !body.empty()) prefix.assign(29, ' ');
            if (body.empty()) emit_line({}, {});
            else emit_wrapped(std::move(prefix), std::move(body), indent == 0 ? 0 : 29);
        }
        out << '\n';
    };
    page << "llmx " << build_id::version() << " - ground-up LLM runtime\n\n";
    if (command.empty()) {
        page
            << "Usage: llmx <command> [arguments] [options]\n\n"
            << "Run a model:\n"
            << "  chat <model>  Interactive chat with follow-up turns\n"
            << "  generate <model> \"<prompt>\"  Generate from a raw text prompt\n"
            << "  serve <model>  Start the HTTP inference server\n\n"
            << "Manage models:\n"
            << "  pull <owner/repo>[:<quant>]  Download a GGUF or a safetensors directory from Hugging Face\n"
            << "  info <model>  Show metadata and tensor layouts\n"
            << "  quantize <json> <bin> <out.gguf>  Convert F32 tensors to Q8_0/Q4_0\n"
            << "  dequantize <gguf> <json> <bin>  Export tensors as F32\n\n"
            << "Inspect and measure:\n"
            << "  tokenize <model> \"<text>\"  Encode text to token IDs\n"
            << "  detokenize <model> <ids>  Decode comma/whitespace-separated IDs\n"
            << "  logits <model> \"<text>\"  Inspect next-token scores\n"
            << "  perplexity <model> \"<text>\"  Score text or a file\n"
            << "  route-profile <model> --file <path>  Count each expert's picks over a text, for --expert-profile\n"
            << "  bench  Measure kernels or a real model\n\n"
            << "A model is a GGUF file, the first shard of a GGUF set, or a Hugging Face model directory.\n"
            << "Downloads require curl 8.4+. No Python runtime is needed.\n\n"
            << "Help:     llmx <command> " << option_label("--help") << "\n"
            << "Version:  llmx " << option_label("--version") << "\n"
            << "Example:  llmx chat model.gguf --threads 6 --temp 0 -n 256\n";
        write_page();
        return true;
    }
    const infer::Sampling sampling;
    const ExecOptions defaults;
    const infer::ModelOptions caches;
    // A cache side's two types, the model's default first and marked.
    const auto cache_types = [](backend::KVType d) {
        const backend::KVType other = d == backend::KVType::f16 ? backend::KVType::f32 : backend::KVType::f16;
        return std::string(backend::kv_type_name(d)) + " (default) or " + backend::kv_type_name(other) +
               "; native, the model's declared format, where one is declared, which is then the default";
    };
    const auto image_options = [&]() {
        page << "  --mmproj PATH           Vision encoder file of the model's images, with --chat and --image\n"
             << "  --image PATH            Images, comma-separated, placed before the text of the one user message\n"
             << "  --image-max-tokens N    Most tokens of a resized image, 4k = 4096 (default: the encoder's)\n";
    };
    const auto model_options = [&](bool batch_threads) {
        page << "\nExecution options:\n"
            << "  --device D              " << defaults.device << " (default), or vulkan:N, rocm:N or cuda:N when built with them.\n"
            << "                          Several, comma separated, split the model by layers\n"
            << "                          over them in that order, fitted to their free memory\n"
            << "  --dtype T               Matmul inputs: auto (default), f16, bf16, f32 or int8.\n"
            << "                          Emulation or a wider fallback is reported per device\n"
            << "  --yarn F                Rope scaled by YaRN at factor F over the trained length;\n"
            << "                          the model context becomes F times that length\n"
            << "  --yarn-original-ctx N   The trained length --yarn scales, 32k = 32768\n"
            << "                          (default: the file's declared one, else its context)\n"
            << "  --layer-shares A,B      With several devices, their proportions of the layers\n"
            << "  --tensor-width N        Devices each layer is split across: the listed devices\n"
            << "                          form groups of N, the stages of the layer split (default: " << defaults.tensor_width << ")\n"
            << "  --threads N             CPU workers. 0 takes the fewest of the hardware threads\n"
            << "                          and the CPUs the affinity and the CPU quota allow,\n"
            << "                          at most 64 (default: " << defaults.threads << ")\n";
        if (batch_threads) page
            << "  --threads-batch N       CPU prefill workers. Default follows --threads\n";
        page
            << "  --ubatch N              Prompt tokens read in one pass. A longer prompt is read in slices (default: the widest the devices read faster, where memory allows, else " << infer::kDefaultUbatch << ", " << infer::kCachedUbatch << " or the widest that fits beside expert slots)\n"
            << "  --kv-tokens N           Tokens of conversation memory (KV cache), in whole blocks, backed at load.\n"
            << "                          A server's requests share them (default: the model context; for serve,\n"
            << "                          what the devices' free memory holds)\n"
            << "  --cache-type-k T        Key cache: " << cache_types(caches.kv_k) << "\n"
            << "  --cache-type-v T        Value cache: " << cache_types(caches.kv_v) << "\n"
            << "  --n-cpu-moe N           Keep the experts of the first N mixture-of-experts layers on the CPU (default: " << defaults.cpu_moe << ")\n"
            << "  --cpu-moe               Keep the experts of all mixture-of-experts layers on the CPU\n"
            << "  --moe-stream-from N     Copy those experts to the device for a prompt of\n"
            << "                          at least N tokens. Use 0 to disable this (default: " << defaults.moe_stream_from << ").\n"
            << "                          Generated tokens and one-token prompts stay on CPU.\n"
            << "  --expert-cache SIZE     Most device bytes for slots of those experts, over all\n"
            << "                          devices together, 4gb = 4 GiB,\n"
            << "                          as many as each device has room for, which the load\n"
            << "                          fills whole layers first: a step pulls a missing expert\n"
            << "                          from the file or host memory and runs on the device; 0 runs\n"
            << "                          them on the CPU (default: the room the devices have left\n"
            << "                          beside the KV pool, where each layer holds a token's experts;\n"
            << "                          not with --moe-stream-from).\n"
            << "  --expert-profile PATH   Routing profile (llmx route-profile) whose most picked experts\n"
            << "                          of those layers fill their devices' room from the load\n"
            << "                          (default: the model's own .routes file beside it, if any).\n"
            << "  --route-head PATH       Route head file whose forecasts of the experts a later layer\n"
            << "                          picks the expert tier reads ahead; refused without\n"
            << "                          expert slots or for another model (default: none).\n"
            << "  --expert-host SIZE      Most host memory for the experts the slots read from\n"
            << "                          the file, which the host keeps as it reads them, the most\n"
            << "                          pulled first (default: what the host may still take, less\n"
            << "                          a twentieth of it, at most 4 GiB, and a server's\n"
            << "                          --host-cache-bytes).\n"
            << "  --lookup-storage S      Bounded lookup tables: auto, device, file or host (default: " << infer::lookup_storage_name(defaults.lookup_storage) << ").\n"
            << "                          Device keeps the whole table on the devices, giving up KV room if it must.\n"
            << "                          File reads each pass's rows from the model file.\n"
            << "                          Host holds the whole table in host memory and copies each pass's rows from it.\n"
            << "                          Auto tries host memory, then device memory, then the file. If all devices use host\n"
            << "                          memory in place, auto tries device first. Independent of --load-mode.\n"
            << "  --load-mode M           How weights are read: auto, mapped or direct (default: " << infer::load_mode_name(defaults.load_mode) << ")\n"
            << "  --kernels K             default or generic: generic runs the generic kernels on every device in place of the\n"
            << "                          kernel plan's faster kernels, the reference; both give the same bits (default: default)\n"
            << "  --numerics WHICH        exact or relaxed: exact (default) keeps the reference sum order bit for bit;\n"
            << "                          relaxed enables reordered prompt tiles with their own frozen HF budget and,\n"
            << "                          on an R9700 under Vulkan, routed Q4_K and all Q6_K prompts and 128-wide\n"
            << "                          prompt attention over an f16 cache on the matrix unit;\n"
            << "                          another Vulkan device has no relaxed path and says so\n"
            << "\nA count of tokens may end in k (1024) or m (1048576), as in 32k.\n";
    };
    if (command == "chat" || command == "generate") {
        const bool chat = command == "chat";
        page << (chat ? "Interactive chat with retained conversation history.\n\n"
                     : "Generate from raw text, or with --chat from one user message in the chat template.\n\n")
            << "Usage: llmx " << command << " <model.gguf>"
            << (chat ? " [options]\n" : " \"<prompt>\" [options]\n       llmx generate <model.gguf> --file <path> [options]\n")
            << "\nGeneration options:\n";
        if (!chat) page
            << "  --file PATH             UTF-8 prompt file, immediately after the model\n"
            << "  --chat                  Send the prompt as one user message through the model's chat template\n";
        page
            << "  --chat-template-file PATH  Chat template file that replaces the model's own" << (chat ? "" : ", with --chat") << "\n";
        if (!chat) image_options();
        page
            << "  --max-tokens N          Maximum generated tokens per turn (default: " << sampling.max_tokens << ")\n"
            << "  --stop TEXT             Stop when generated text contains TEXT. Repeat for more texts\n"
            << "  --ignore-eos            Never end at the end-of-text token. Run to -n or --stop\n";
        if (chat) page
            << "  --system TEXT           System message (default: " << kChatSystem << ")\n";
        page
            << "  --verbose               Show the prompt token count, its slices, progress and execution details" << (chat ? "" : ", and the generated ids") << "\n"
            << "\nSampling options:\n"
            << "  --temp F                Temperature. 0 is greedy (default: " << sampling.temp << ")\n"
            << "  --top-k N                Top-k sampling (default: " << sampling.top_k << ")\n"
            << "  --top-p F                Nucleus sampling (default: " << sampling.top_p << ")\n"
            << "  --penalty F             Repetition penalty (default: " << sampling.penalty << ")\n"
            << "  --presence-penalty F    Subtracted from the score of every token already generated, -2 to 2 (default: " << sampling.presence_penalty << ")\n"
            << "  --frequency-penalty F   Subtracted from a generated token's score once for each time, -2 to 2 (default: " << sampling.frequency_penalty << ")\n"
            << "  --min-p F               Drop tokens less likely than F times the likeliest, after --top-k and --top-p (default: " << sampling.min_p << ")\n"
            << "  --seed N                RNG seed. 0 keeps the fixed default state\n"
            << "\nSpeculative decoding (the output is the same either way):\n"
            << "  --drafter D             Propose several tokens and check them in one pass: off, or sources\n"
            << "                          tried in the order given, comma-separated: lookup (the tokens that\n"
            << "                          followed the last ones earlier), embedded (the MTP block the file\n"
            << "                          carries) or a drafter file beside the model (its MTP blocks or a\n"
            << "                          draft model). One that runs a model comes last: embedded alone, or\n"
            << "                          lookup,embedded to take the reply's own history first (default: off)\n"
            << "  --draft-max N           Most drafted tokens a draft holds, checked up to " << infer::spec::kVerifyRows - 1 << " a pass, 1 to "
            << infer::spec::kMaxDrafts << " (default: " << infer::spec::Drafts{}.draft_max << "); needs --drafter\n";
        model_options(true);
        if (chat) page << "\nEnter one message per line. Press Ctrl+C or end of input to exit.\n";
        page << "\nExample: llmx " << command << " model.gguf"
            << (chat ? "" : " \"The capital of France is\"") << " --temp 0 -n 256\n";
    } else if (command == "serve") {
        const server::Config cfg;
        page << "Serve concurrent requests with streaming and prefix reuse.\n\n"
            << "Usage: llmx serve <model.gguf> [options]\n\n"
            << "Server:\n"
            << "  --host H                Listen address (default: " << cfg.host << ")\n"
            << "  --port N                Listen port. 0 picks a free one (default: " << cfg.port << ")\n"
            << "  --api-key-file PATH     Admit requests that send Authorization: Bearer KEY with a key of PATH, one a\n"
            << "                          line of at least " << server::kMinKeyChars << " characters, blank lines and # comments skipped\n"
            << "  --no-auth               Serve every client, with a warning; bodies must then be application/json.\n"
            << "                          One of the two is required; /v1/live needs no key either way\n"
            << "  --ctx-size N            Tokens one request may hold, prompt and reply, at most the\n"
            << "                          model's context (default: model context)\n"
            << "  --timing                Time the rounds and each device's work for /v1/health. This slows serving\n"
            << "\nLimits:\n"
            << "  --max-seqs N            Requests served at once (default: " << cfg.max_seqs << ")\n"
            << "  --max-queue N           Requests waiting for a place, paused ones not counted. More get a 503, as do\n"
            << "                          connections not yet admitted past the seats, the queue and " << server::kConnectionReserve << " more (default: " << cfg.max_queue << ")\n"
            << "  --passes N              Batches the devices work on at once. Above 1 needs the model\n"
            << "                          split over several devices (default: one more than the stages of a layer\n"
            << "                          split, else 1, and 1 where an uneven split's expert cache misses experts)\n"
            << "\nPrefix cache (keeps conversations so a follow-up skips re-reading its prompt).\n"
            << "A SIZE is a number of bytes, or a number followed by b, k, m, g or t (also kb, kib and so on),\n"
            << "powers of 1024 in any case: 4g, 4GiB and 4096mb are 4294967296 bytes. A fraction needs a suffix, as in 1.5g.\n"
            << "  --host-cache-bytes SIZE  Host memory for a lookup table's hot rows and the prefixes the devices\n"
            << "                          evict, the rows taking first, at most half. A value of 0 keeps neither\n"
            << "                          (default: half the free host memory, the prefixes taking room for\n"
            << "                          --max-seqs full histories, none when every cache is on the CPU)\n"
            << "  --disk-cache-bytes SIZE  Disk for what the host cache drops. Needs a host cache (default: 0, none).\n"
            << "                          The other --disk-cache flags need it\n"
            << "  --disk-cache-dir PATH   Where the disk cache lives (default: <home>/" << hub::cache_in_home << "/kv)\n"
            << "  --disk-cache-floor SIZE  Free space the disk keeps after every write\n"
            << "                          (default: the larger of 16 GiB and a twentieth of the disk)\n"
            << "  --disk-cache-keep       Write what memory holds to disk while idle and at a clean exit, and keep it\n"
            << "                          for the next server. The exit writes for as long as the disk takes it\n"
            << "                          and gives up after " << server::kDiskFlush.count() << " s with no write running; a second signal ends it\n"
            << "  --disk-cache-max-age TIME  Delete entries unused for longer than TIME: seconds, or a number\n"
            << "                          followed by s, m, h or d. Use 0 for no limit (default: " << (server::DiskOptions{}.max_age / 3600) << "h)\n"
            << "  --disk-cache-adopt WHICH  Which kept entries a server takes over: exact, those of its own build,\n"
            << "                          or proved, also another build's of the same model and placement, each\n"
            << "                          compared at its first use with what this build computes and deleted where\n"
            << "                          it differs (default: exact). The comparison covers a conversation's first\n"
            << "                          block and its last stretch, not the rows between\n"
            << "  --context-overflow HOW  What to do when a prompt does not fit: refuse with a 413 and its numbers\n"
            << "                          (default), or shift, which drops the oldest turns to half the context,\n"
            << "                          also as a reply without max_tokens reaches it, so the reply goes on.\n"
            << "                          Use shift for chat front ends that do not manage their own context\n"
            << "  --state-checkpoints N   Saved conversation states for models with recurrent layers (Qwen 3.5),\n"
            << "                          so a follow-up turn skips re-reading its prompt (default: fitted, up to --max-seqs);\n"
            << "                          a count above 0 is refused on a model without them\n"
            << "\nSpeculative decoding (replies are the same either way):\n"
            << "  --drafter D             Propose several tokens and check them in one pass, where measured to help:\n"
            << "                          off, or sources tried in the order given, comma-separated: lookup (the\n"
            << "                          tokens that followed the last ones earlier), embedded (the MTP block the\n"
            << "                          file carries) or a file of MTP blocks beside the model. One that runs a\n"
            << "                          model comes last: embedded alone, or lookup,embedded (default: off)\n"
            << "  --draft-max N           Most drafted tokens a draft holds, checked up to " << infer::spec::kVerifyRows - 1 << " a pass, 1 to "
            << infer::spec::kMaxDrafts << " (default: " << infer::spec::Drafts{}.draft_max << "); needs --drafter\n"
            << "\nImages (on the chat routes, as image_url parts holding data: URLs of PNG or JPEG):\n"
            << "  --mmproj PATH           Vision encoder file of the model's images\n"
            << "  --image-max-tokens N    Most tokens of a resized image, 4k = 4096 (default: the encoder's)\n"
            << "\nChat template:\n"
            << "  --chat-template-file PATH  Chat template file that replaces the model's own on the chat routes\n";
        model_options(false);
        page << "\nRoutes:\n"
            << "  POST /v1/generate             POST /v1/chat\n"
            << "  POST /v1/completions          POST /v1/chat/completions\n"
            << "  POST /v1/tokenize             POST /v1/detokenize\n"
            << "  GET  /v1/health               GET  /v1/live\n"
            << "  GET  /v1/models\n\n"
            << "Sampling settings belong in each request's JSON body.\n\n"
            << "Examples:\n"
            << "  llmx serve model.gguf --device vulkan:0 --port 8080\n"
            << "  llmx serve model.gguf --device vulkan:0,vulkan:1 --disk-cache-bytes 100gib --disk-cache-keep\n"
            << "  llmx serve model.gguf --device vulkan:0 --drafter lookup --draft-max 4\n";
    } else if (command == "pull") {
        const hub::PullOptions pull;
        page << "Download and verify a GGUF model or complete shard set, or without a quant a safetensors model directory.\n\n"
            << "Usage: llmx pull <owner/repo>:<quant> [options]\n"
            << "       llmx pull <owner/repo> [options]\n\n"
            << "Options:\n"
            << "  --revision REF          Branch, tag or commit SHA (default: " << pull.revision << ")\n"
            << "  --file NAME             Choose a file when several match the quant\n"
            << "  --cache-dir PATH        Cache root (default: <home>/" << hub::cache_in_home << ")\n"
            << "  --parallel N            Streams per file, 1.." << hub::max_parallel_streams << " (default: " << pull.parallel << ")\n\n"
            << "Requires curl 8.4+. HF_TOKEN supplies gated-repo credentials.\n"
            << "The verified local path goes to stdout. Progress goes to stderr.\n\n"
            << "Examples:\n"
            << "  llmx pull Qwen/Qwen3-0.6B-GGUF:Q8_0 --parallel 4\n"
            << "  llmx pull Qwen/Qwen3-0.6B\n";
    } else if (command == "logits" || command == "perplexity") {
        const bool ppl = command == "perplexity";
        page << (ppl ? "Score next-token likelihoods over text or bounded windows.\n\n"
                    : "Print the highest next-token logits after a prompt.\n\n")
            << "Usage: llmx " << command << " <model.gguf> \"<text>\" [options]\n"
            << "       llmx " << command << " <model.gguf> --file <path> [options]\n"
            << (ppl ? "\nScoring options:\n" : "\nOptions:\n")
            << "  --file PATH             UTF-8 input file, immediately after the model\n";
        if (ppl) page
            << "  --ctx-size N            Window tokens (default: model context)\n"
            << "  --chunks N              Maximum windows (default: all)\n"
            << "  --per-token             Score through decode. Default uses batched passes\n"
            << "  --verbose               Show scoring phase, actual worker count and each window's NLL\n";
        else page
            << "  --chat                  Read the text as one user message through the model's chat template\n"
            << "  --chat-template-file PATH  Chat template file that replaces the model's own, with --chat\n"
            << "  --top N                 Number of logits to print (default: " << kLogitsTop << ")\n"
            << "  --then-ids PATH         Append these token IDs, comma or whitespace separated\n"
            << "  --last N                Print each of the last N positions, one per line\n"
            << "  --per-token             Read every token through decode steps. Default uses batched passes\n"
            << "  --verbose               Show the reading phase's worker count and a split's plan\n";
        if (!ppl) image_options();
        model_options(ppl);
        page << "\nExample: llmx " << command << " model.gguf "
            << (ppl ? "--file corpus.txt --ctx-size 512 --chunks 4\n"
                    : "\"The capital of France is\" --top 10\n");
    } else if (command == "route-profile") {
        page << "Count how often each expert of each routed layer is picked, and by how many texts.\n"
            << "A text ends at the model's end token, or after " << infer::kRouteText << " tokens.\n\n"
            << "Usage: llmx route-profile <model.gguf> \"<text>\" [options]\n"
            << "       llmx route-profile <model.gguf> --file <path> [options]\n"
            << "\nOptions:\n"
            << "  --file PATH             UTF-8 input file, immediately after the model\n"
            << "  --out PATH              The profile's file (default: the model's path with .routes)\n"
            << "  --ctx-size N            Tokens a window, each read from an empty history (default: " << infer::kRouteWindow << ")\n"
            << "  --verbose               Show the worker count and a split's plan\n";
        model_options(true);
        page << "\nExample: llmx route-profile model.gguf --file corpus.txt\n";
    } else if (command == "bench") {
        const BenchNumbers bench;
        page << "Measure synthetic kernels or a real model after warm-up: pp and tg run generate's path.\n\n"
            << "Usage: llmx bench [options]\n"
            << "       llmx bench --model <model.gguf> [options]\n\n"
            << "Benchmark options:\n"
            << "  --prompt-tokens N                   Prompt tokens (default: " << bench.prompt << ")\n"
            << "  --decode-tokens N                   Decode tokens (default: " << bench.decode << ")\n"
            << "  --size N                Synthetic matrix width, multiple of 32 (default: " << bench.size << ")\n"
            << "  --iters N               Synthetic kernel repetitions (default: " << bench.iters << ")\n"
            << "  --model PATH            Benchmark this model instead of synthetic weights\n"
            << "  --repeats N                   Real-model repetitions (default: " << bench.repeats << ")\n"
            << "  --seqs N                Concurrent replies for batched decode (default: " << bench.seqs << ")\n"
            << "  --depth N               History of N tokens, filled untimed, that each test runs after (default: " << bench.depth << ").\n"
            << "                          It counts toward --moe-stream-from's prompt length.\n"
            << "  --phases LIST           Run only these phases of a model bench: pp, tg, tg-forced,\n"
            << "                          rollback, draft-phase (default: all)\n"
            << "  --profile               Real-model kernel timing on Vulkan, ROCm and CUDA devices, and statistics on Vulkan\n"
            << "  --file PATH             Prompt text: its first --depth tokens are the history, then\n"
            << "                          the next --prompt-tokens tokens, or the rest, are the prompt\n"
            << "  --drafter D             Draft the tg reply as generate drafts (default: off); with\n"
            << "                          embedded or MTP blocks, also time a rollback and a draft's phases\n"
            << "  --draft-max N           Most drafts per verify, 1 to " << infer::spec::kMaxDrafts << " (default: " << infer::spec::Drafts{}.draft_max << ")\n"
            << "  --verbose               Each timed repetition's graph runs launched and built\n";
        model_options(false);
        page << "\nExecution options other than --device and --threads apply only with --model.\n"
            << "Example: llmx bench --model model.gguf --prompt-tokens 512 --decode-tokens 128 --repeats 3\n";
    } else if (command == "quantize") {
        page << "Convert raw F32 tensors into a quantized GGUF file.\n\n"
            << "Usage: llmx quantize <model.json> <model.bin> <out.gguf> [q8_0|q4_0]\n\n"
            << "Default quant: " << kQuantType << ". Input row widths must be divisible by 32.\n"
            << "The JSON describes tensor names and shapes. The binary contains F32 values.\n"
            << "Example: llmx quantize model.json model.bin model.gguf q8_0\n";
    } else if (command == "dequantize") {
        page << "Export supported GGUF tensors as JSON metadata and F32 values.\n\n"
            << "Usage: llmx dequantize <in.gguf> <out.json> <out.bin>\n\n"
            << "Example: llmx dequantize model.gguf model.json model.bin\n";
    } else if (command == "info") {
        page << "Show GGUF metadata, tensor types and dimensions.\n\n"
            << "Usage: llmx info <model.gguf>\n\n"
            << "For a sharded model, pass its first shard; a Hugging Face model directory shows as the GGUF file it reads as.\n"
            << "Example: llmx info model.gguf\n";
    } else if (command == "tokenize") {
        page << "Encode text with the model's tokenizer.\n\n"
            << "Usage: llmx tokenize <model.gguf> \"<text>\"\n\n"
            << "Example: llmx tokenize model.gguf \"hello world\"\n";
    } else {
        page << "Decode comma- or whitespace-separated token IDs.\n\n"
            << "Usage: llmx detokenize <model.gguf> <ids>\n\n"
            << "Example: llmx detokenize model.gguf \"1,2,3\"\n";
    }
    page << '\n' << option_label("--help") << " shows this page. Full reference: docs/CLI.md\n";
    write_page();
    return true;
}

} // namespace
