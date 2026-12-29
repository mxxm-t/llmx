#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <iterator>
#include <map>
#include <string>
#include <utility>
#include <vector>
#include "core/json.hpp"
#include "core/sha.hpp"
#include "format/gguf.hpp"
#include "inference/chat.hpp"
#include "tokenizer/tokenizer.hpp"

// Checks chat templates against the HF reference renderer's output in a fixture tools/gen_chat_baseline.py writes (tests/data/baseline_chat_template.json or a --scan of GGUF files), and the renderer's own limits.
// A model's chat goldens given after it are rendered too, each under its fixture's template, and every failure is printed before the exit status says whether there was one (docs/src/inference-chat.md).

using chat::jj::Value;

const jmini::Value& field(const jmini::Value& value, const char* name) {
    const auto* item = value.get(name);
    if (!item) throw std::runtime_error(std::string("missing fixture field: ") + name);
    return *item;
}

std::vector<chat::Message> messages_of(const jmini::Value& list) {
    std::vector<chat::Message> messages;
    for (const auto& message : list.arr) {
        chat::Message m{ field(message, "role").str, field(message, "content").str, std::nullopt };
        if (const auto* reasoning = message.get("reasoning_content")) m.reasoning_content = reasoning->str;
        messages.push_back(std::move(m));
    }
    return messages;
}

// Whether every message is one chat::Message holds: a string role and content, and a string reasoning_content where there is one.
bool plain(const jmini::Value& list) {
    for (const auto& message : list.arr)
        for (const auto& kv : message.obj)
            if (!kv.second.isString() || (kv.first != "role" && kv.first != "content" && kv.first != "reasoning_content")) return false;
    return true;
}

// A case's render: through chat::Message where it holds the messages, and otherwise, with tools or tool calls or content parts, from the fixture's JSON into the variables chat::context sets.
// The template variables a client sets, such as enable_thinking, come with the case where it names them.
std::string render_case(const chat::ChatFormat& format, const jmini::Value& c) {
    const jmini::Value& messages = field(c, "messages");
    const bool generate = field(c, "generate").b;
    const auto* tools = c.get("tools");
    std::vector<chat::TemplateVar> vars;
    if (const auto* given = c.get("vars"))
        for (const auto& kv : given->obj) vars.emplace_back(kv.first, chat::template_value(kv.second));
    if (!tools && plain(messages)) return format.render(messages_of(messages), generate, vars);
    format.require();
    Value context = chat::context({}, generate, format.bos, format.eos, vars);
    context.obj->set("messages", chat::template_value(messages));
    if (tools) context.obj->set("tools", chat::template_value(*tools));
    return format.program->render(context);
}

struct Tally {
    size_t cases = 0, failures = 0;
    void fail(const std::string& what) { ++failures; std::cerr << "FAIL " << what << "\n"; }
};

// The reference's failures whose message the renderer gives too: the template's own raise, undefined values, and Python's type and division errors.
// A recursion limit or a failure Python raises beyond what the renderer holds only has to fail.
bool same_message(const std::string& type) {
    return type == "TemplateError" || type == "TemplateRuntimeError" || type == "UndefinedError" || type == "TypeError" || type == "ZeroDivisionError";
}

// One render against the reference's: the text it gave, or the failure it raised.
void check_render(const std::string& where, const std::function<std::string()>& render, const jmini::Value& reference, Tally& tally) {
    ++tally.cases;
    const auto* expected = reference.get("expected");
    try {
        const std::string actual = render();
        if (!expected) tally.fail(where + ": renders where the reference raises " + field(reference, "error_type").str + ": " + field(reference, "error").str);
        else if (actual != expected->str) tally.fail(where + ": renders\n" + actual + "\nwhere the reference renders\n" + expected->str);
    } catch (const chat::TemplateError& e) {
        if (expected) { tally.fail(where + ": fails with \"" + e.what() + "\" where the reference renders"); return; }
        const std::string& type = field(reference, "error_type").str;
        if (same_message(type) && e.what() != field(reference, "error").str)
            tally.fail(where + ": fails with \"" + e.what() + "\" where the reference raises " + type + ": " + field(reference, "error").str);
    }
}

void check_render(const std::string& where, const std::function<std::string()>& render, const std::string& expected, Tally& tally) {
    jmini::Value reference;
    reference.t = jmini::Value::T::Object;
    reference.obj.emplace_back("expected", jmini::Value{ jmini::Value::T::String, false, 0, false, expected, {}, {} });
    check_render(where, render, reference, tally);
}

void check_cases(const std::string& name, const chat::ChatFormat& format, const jmini::Value& cases, Tally& tally) {
    for (const auto& c : cases.arr)
        check_render(name + " / " + field(c, "name").str, [&] { return render_case(format, c); }, c, tally);
}

std::string read_file(const std::filesystem::path& path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) throw std::runtime_error("cannot open " + path.string());
    return { std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>() };
}

// A call as the test expects it: its function's name and its arguments.
struct Call {
    std::string name, arguments;
    bool operator==(const Call& o) const { return name == o.name && arguments == o.arguments; }
};

std::string calls_text(const std::vector<Call>& calls) {
    std::string out;
    for (const Call& c : calls) out += "[" + c.name + " " + c.arguments + "]";
    return out;
}

// The end of sentence DeepSeek-V4.1's template writes after a reply.
const char* const deepseek_eos = "<\xef\xbd\x9c" "end\xe2\x96\x81of\xe2\x96\x81sentence" "\xef\xbd\x9c>";

// DeepSeek's encoding cases of a model directory, read as encoding.py's load_cases reads them, against the text it writes (docs/src/inference-chat.md, Checks).
size_t check_encoding_cases(const std::filesystem::path& dir, const std::map<std::string, std::string>& sources, Tally& tally) {
    const std::string source = read_file(dir / "chat_template.jinja");
    core::Sha sha(true);
    sha.update(source.data(), source.size());
    if (!sources.count(sha.hex())) throw std::runtime_error(dir.string() + ": its template is in no fixture read before it");
    const chat::ChatFormat format = chat::chat_format(source, "", "");
    ++tally.cases;
    if (!format.program) { tally.fail(dir.string() + ": refused: " + format.refusal); return 0; }
    size_t n = 0;
    for (;; ++n) {
        const std::filesystem::path input = dir / "encoding" / "tests" / ("test_input_" + std::to_string(n + 1) + ".json");
        if (!std::filesystem::exists(input)) break;
        const std::string text = read_file(input), expected = read_file(dir / "encoding" / "tests" / ("test_output_" + std::to_string(n + 1) + ".txt"));
        jmini::Value c = jmini::Parser(text).parse();
        if (c.isArray()) {
            jmini::Value wrapped;
            wrapped.t = jmini::Value::T::Object;
            wrapped.obj.emplace_back("messages", std::move(c));
            c = std::move(wrapped);
        }
        jmini::Value messages = field(c, "messages");
        if (const auto* tools = c.get("tools")) messages.arr.at(0).obj.emplace_back("tools", *tools);
        // Each message's calls as the case gives them, a name and arguments as JSON text, which encoding.py's parse gives back.
        std::vector<std::vector<Call>> given(messages.arr.size());
        for (size_t i = 0; i < messages.arr.size(); ++i)
            if (const auto* calls = messages.arr[i].get("tool_calls"))
                for (const auto& call : calls->arr) given[i].push_back({ field(field(call, "function"), "name").str, field(field(call, "function"), "arguments").str });
        // chat::arguments_value's rule, on the JSON: a text that holds an object is that object.
        for (auto& m : messages.arr)
            for (auto& kv : m.obj)
                if (kv.first == "tool_calls")
                    for (auto& call : kv.second.arr)
                        for (auto& f : call.obj)
                            if (f.first == "function")
                                for (auto& a : f.second.obj)
                                    if (a.first == "arguments" && a.second.isString()) {
                                        try {
                                            jmini::Value parsed = jmini::parse(a.second.str);
                                            if (parsed.isObject()) a.second = std::move(parsed);
                                        } catch (const std::runtime_error&) {}
                                    }
        Value context = chat::context({}, true, "", "", {});
        context.obj->set("messages", chat::template_value(messages));
        const auto* mode = c.get("thinking_mode");
        context.obj->set("thinking_mode", Value::str(mode && mode->isString() ? mode->str : "chat"));
        if (const auto* effort = c.get("reasoning_effort"); effort && effort->t != jmini::Value::T::Null) context.obj->set("reasoning_effort", chat::template_value(*effort));
        const std::string where = input.string();
        check_render(where, [&] { return format.program->render(context); }, expected, tally);
        // Each turn of calls, cut from the render as the model writes it, reads back as the case's calls, and its turn read back renders the same bytes (encoding.py's parse and re-encode).
        const Value all = chat::template_value(messages);
        const auto render_to = [&](size_t count, bool prompt, const Value* last) {
            std::vector<Value> list(all.seq->begin(), all.seq->begin() + (std::ptrdiff_t)count);
            if (last) list.back() = *last;
            Value upto = chat::context({}, prompt, "", "", {});
            upto.obj->set("messages", Value::list(std::move(list)));
            for (const char* var : { "thinking_mode", "reasoning_effort" })
                if (const Value* v = context.obj->find(var)) upto.obj->set(var, *v);
            return format.program->render(upto);
        };
        for (size_t i = 0; i < given.size(); ++i) {
            if (given[i].empty()) continue;
            ++tally.cases;
            const std::string at = where + " / the calls of message " + std::to_string(i);
            try {
                const std::string prompt = render_to(i, true, nullptr), whole = render_to(i + 1, false, nullptr);
                const size_t end = whole.rfind(deepseek_eos);
                if (whole.compare(0, prompt.size(), prompt) != 0 || end == std::string::npos || end < prompt.size()) { tally.fail(at + ": the turn's render does not begin with the prompt"); continue; }
                bool open = true;
                const chat::Message back = chat::reply_message(format, chat::opens_reasoning(prompt), format.tool_format, {}, false, whole.substr(prompt.size(), end - prompt.size()), true, &open);
                std::vector<Call> got;
                for (const chat::ToolCall& call : back.tool_calls) got.push_back({ call.name, call.arguments.str });
                if (open || !(got == given[i])) { tally.fail(at + ": read back as calls " + calls_text(got) + " where the case gives " + calls_text(given[i])); continue; }
                const Value turn = (*chat::context({ back }, false, "", "", {}).obj->find("messages")->seq)[0];
                const std::string again = render_to(i + 1, false, &turn);
                if (again != whole) tally.fail(at + ": read back, it renders\n" + again + "\nwhere the turn renders\n" + whole);
            } catch (const chat::TemplateError& e) {
                tally.fail(at + ": fails with \"" + e.what() + "\"");
            }
        }
        // A conversation chat::Message holds, read as the server reads it, with its images as parts under the loader's FlatParts for deepseek41's -vl files.
        std::vector<chat::Message> held;
        for (const auto& m : messages.arr) {
            if (std::any_of(m.obj.begin(), m.obj.end(), [](const auto& kv) { return kv.first != "role" && kv.first != "content" && kv.first != "reasoning_content"; })) {
                held.clear();
                break;
            }
            chat::Message message{ field(m, "role").str, std::string(), std::nullopt };
            const auto& content = field(m, "content");
            if (content.isString()) message.content = content.str;
            for (const auto& part : content.arr) {
                const bool image = field(part, "type").str == "image_url";
                message.parts.push_back({ image, image ? std::string() : field(part, "text").str });
                if (!image) message.content += field(part, "text").str;
            }
            if (const auto* reasoning = m.get("reasoning_content")) message.reasoning_content = reasoning->str;
            held.push_back(std::move(message));
        }
        if (held.empty()) continue;
        chat::ChatFormat vl = format;
        vl.flat = chat::FlatParts{ "\n\n", "<\xef\xbd\x9c" "deepseek_image\xef\xbd\x9c>" };
        std::vector<chat::TemplateVar> vars = { { "thinking_mode", *context.obj->find("thinking_mode") } };
        if (const Value* effort = context.obj->find("reasoning_effort")) vars.emplace_back("reasoning_effort", *effort);
        check_render(where + " as chat::Message", [&] { return vl.render(held, true, vars); }, expected, tally);
    }
    if (!n) throw std::runtime_error(dir.string() + ": no encoding cases");
    // An image's text typed in a message: the template's own raise as the reference gives it on the JSON, and the renderer's refusal under FlatParts before the template runs.
    const std::string image = "<\xef\xbd\x9c" "deepseek_image\xef\xbd\x9c>";
    const auto failure = [](const std::string& message) {
        jmini::Value reference;
        reference.t = jmini::Value::T::Object;
        reference.obj.emplace_back("error_type", jmini::Value{ jmini::Value::T::String, false, 0, false, "TemplateError", {}, {} });
        reference.obj.emplace_back("error", jmini::Value{ jmini::Value::T::String, false, 0, false, message, {}, {} });
        return reference;
    };
    const std::pair<std::string, std::string> typed[] = {
        { "[{\"role\": \"user\", \"content\": \"look " + image + "\"}]", "Message content contains image special token " + image + ". Images should be provided as image content blocks." },
        { "[{\"role\": \"user\", \"content\": [{\"type\": \"text\", \"text\": \"look " + image + "\"}, {\"type\": \"image_url\", \"image_url\": {\"url\": \"x\"}}]}]",
          "Text block contains image placeholder " + image + ". Images should be separate content blocks." },
    };
    for (const auto& [json, message] : typed) {
        Value context = chat::context({}, true, "", "", {});
        context.obj->set("messages", chat::template_value(jmini::parse(json)));
        context.obj->set("thinking_mode", Value::str("chat"));
        check_render(dir.string() + ": typed image text " + json, [&] { return format.program->render(context); }, failure(message), tally);
    }
    chat::ChatFormat vl = format;
    vl.flat = chat::FlatParts{ "\n\n", image };
    chat::Message typed_message{ "user", "look " + image, std::nullopt };
    typed_message.parts = { { false, "look " + image }, { true, std::string() } };
    check_render(dir.string() + ": typed image text as chat::Message", [&] { return vl.render({ typed_message }, true, { { "thinking_mode", Value::str("chat") } }); },
                 failure("the text holds " + image + ", which only an image part gives"), tally);
    return n;
}

// A conversation as a client sends it to the server's chat routes, read into chat::Message as the server reads it: content null beside calls as "", each call's arguments as given, and `tool_call_id` and `name`.
std::vector<chat::Message> client_messages(const chat::ChatFormat& format, const jmini::Value& list) {
    std::vector<chat::Message> messages;
    for (const auto& message : list.arr) {
        const auto* content = message.get("content");
        const std::string text = content && content->isString() ? content->str : std::string();
        const auto* reasoning = message.get("reasoning_content");
        if (reasoning) messages.push_back({ field(message, "role").str, text, reasoning->str });
        else if (field(message, "role").str == "assistant") messages.push_back(format.assistant(text));
        else messages.push_back({ field(message, "role").str, text, std::nullopt });
        if (content && content->isArray())
            for (const auto& part : content->arr) {
                const bool image = field(part, "type").str != "text";
                messages.back().parts.push_back({ image, image ? std::string() : field(part, "text").str });
                messages.back().content += messages.back().parts.back().text;
            }
        if (const auto* calls = message.get("tool_calls"))
            for (const auto& c : calls->arr) {
                const auto& function = field(c, "function");
                messages.back().tool_calls.push_back({ field(c, "id").str, field(function, "name").str, field(function, "arguments") });
            }
        if (const auto* id = message.get("tool_call_id")) messages.back().tool_call_id = id->str;
        if (const auto* name = message.get("name")) messages.back().name = name->str;
    }
    return messages;
}

// The conversations a client sends with tool calls, through chat::context's own reading of the calls, against the reference's render of them as the server hands them on.
void check_server_cases(const std::string& name, const chat::ChatFormat& format, const jmini::Value& cases, Tally& tally) {
    for (const auto& c : cases.arr)
        check_render(name + " / " + field(c, "name").str,
                     [&] { return format.render(client_messages(format, field(c, "messages")), field(c, "generate").b); }, c, tally);
}

// The two-turn conversation of the fixture with each reply kept as chat and the server keep it, through ChatFormat::assistant.
void check_turns(const std::string& name, const chat::ChatFormat& format, const jmini::Value& fixture, const jmini::Value& t, Tally& tally) {
    const auto keeps = [](bool split) { return std::string(split ? "split" : "whole"); };
    if (format.split_turns != field(t, "split_turns").b)
        tally.fail(name + ": keeps an assistant turn " + keeps(format.split_turns) + " where Jinja's parse of the template keeps it " + keeps(!format.split_turns));
    const auto& reference = field(t, "reference_keeps");
    if (reference.isString() && reference.str != keeps(format.split_turns))
        tally.fail(name + ": keeps an assistant turn " + keeps(format.split_turns) + " where the reference's renders keep it " + reference.str);
    const auto before = messages_of(field(fixture, "turn_before"));
    const auto after = messages_of(field(fixture, "turn_after"));
    check_render(name + " / first turn", [&] { return format.render(before, true); }, field(t, "first"), tally);
    // A template whose replies are segments gives each turn as the reply its model writes.
    const auto* own = t.get("turn_texts");
    const auto& texts = (own ? *own : field(fixture, "turn_texts")).arr;
    const auto& turns = field(t, "turns").arr;
    if (texts.size() != turns.size()) throw std::runtime_error(name + ": the fixture's turns do not match its texts");
    for (size_t k = 0; k < texts.size(); ++k) {
        std::vector<chat::Message> messages = before;
        messages.push_back(format.assistant(texts[k].str));
        messages.insert(messages.end(), after.begin(), after.end());
        check_render(name + " / turn \"" + texts[k].str + "\"", [&] { return format.render(messages, true); }, turns[k], tally);
    }
}

// Under a template of segments or bracket calls, each reply its model writes, of reasoning, text and calls, read back by ChatFormat::assistant and continued, renders as the reference renders the turn it was cut from and what follows.
// The replies are read whole and through the compatible route's reply_message, its reasoning dropped as a client drops it; any other template records none.
void check_segment_replies(const std::string& name, const chat::ChatFormat& format, const jmini::Value& t, Tally& tally) {
    ++tally.cases;
    const auto* replies = t.get("replies");
    const bool tagged = format.segments || format.brackets;
    if (!replies == tagged) return tally.fail(name + ": reads its replies " + (tagged ? "by" : "without") + " tags where the fixture records otherwise");
    if (!replies) return;
    for (const auto& c : replies->arr) {
        const std::vector<chat::Message> before = client_messages(format, field(c, "before")), after = client_messages(format, field(c, "after"));
        const std::string& reply = field(c, "reply").str;
        const std::string read = format.tagged(reply);
        std::vector<chat::Message> messages = before;
        messages.push_back(format.assistant(reply));
        messages.insert(messages.end(), after.begin(), after.end());
        check_render(name + " / reply " + field(c, "name").str, [&] { return format.render(messages, true); }, c, tally);
        ++tally.cases;
        messages[before.size()] = chat::reply_message(format, false, format.tool_format, {}, false, read, true);
        check_render(name + " / compatible reply " + field(c, "name").str, [&] { return format.render(messages, true); }, c, tally);
        if (field(c, "name").str == "call") {
            ++tally.cases;
            const chat::Message literal = chat::reply_message(format, false, chat::ToolFormat::none, {}, false, reply, true);
            if (literal.content != reply || !literal.tool_calls.empty()) tally.fail(name + ": tools disabled must keep the literal call in history");
        }
        const chat::Message whole = format.assistant(reply), sent = chat::reply_message(format, false, format.tool_format, {}, false, read, false);
        const chat::Message kept = chat::reply_message(format, false, format.tool_format, {}, false, read, true);
        const std::string where = name + " / reply " + field(c, "name").str + ": the compatible route reads ";
        if (sent.content != whole.content || sent.reasoning_content || sent.tool_calls.size() != whole.tool_calls.size())
            tally.fail(where + "content \"" + sent.content + "\" and " + std::to_string(sent.tool_calls.size()) + " calls where the turn holds \"" + whole.content + "\" and " + std::to_string(whole.tool_calls.size()));
        // Sent back, the reasoning stays in reasoning_content where the template reads that field.
        const bool reads = format.program && format.program->reads("reasoning_content");
        if (kept.content != whole.content || kept.tool_calls.size() != whole.tool_calls.size() || (reads ? kept.reasoning_content != whole.reasoning_content : bool(kept.reasoning_content)))
            tally.fail(where + "reasoning \"" + kept.reasoning_content.value_or("(none)") + "\" with the reasoning sent back where the turn holds \"" + whole.reasoning_content.value_or("(none)") + "\"");
    }
}

// A template that must render or fail as the renderer's own limits say, never end the process: `renders` whether it renders, else it must fail with a message holding `failure`.
void check_limit(const std::string& what, const std::string& source, bool renders, const std::string& failure, Tally& tally) {
    ++tally.cases;
    const chat::ChatFormat format = chat::chat_format(source, "", "");
    if (!format.program) {
        if (renders || format.refusal.find(failure) == std::string::npos) tally.fail(what + ": refused: " + format.refusal);
        return;
    }
    try {
        format.render({ { "user", "x", std::nullopt } }, false);
        if (!renders) tally.fail(what + ": renders where it must fail with " + failure);
    } catch (const chat::TemplateError& e) {
        if (renders || std::string(e.what()).find(failure) == std::string::npos) tally.fail(what + ": fails with \"" + e.what() + "\"");
    }
}

// A template that must render `expected`, as Jinja 3.1.6 renders it.
void check_output(const std::string& what, const std::string& source, const std::string& expected, Tally& tally) {
    ++tally.cases;
    const chat::ChatFormat format = chat::chat_format(source, "", "");
    if (!format.program) return tally.fail(what + ": refused: " + format.refusal);
    try {
        const std::string got = format.render({ { "user", "x", std::nullopt } }, false);
        if (got != expected) tally.fail(what + ": renders \"" + got + "\" where Jinja renders \"" + expected + "\"");
    } catch (const chat::TemplateError& e) {
        tally.fail(what + ": fails with \"" + e.what() + "\"");
    }
}

// A message given as parts under ChatFormat::flat: its texts joined by the join and an image as its text, as DeepSeek-V4.1's encoding.py process_image_messages renders them; without flat, parts with no image render as the content's text.
// A text that holds the image's text is refused wherever it is, as encoding.py refuses it.
void check_flat_parts(Tally& tally) {
    const std::string source = "{%- for m in messages -%}[{{ m['role'] }}]{{ m['content'] }}{%- endfor -%}";
    chat::ChatFormat format = chat::chat_format(source, "", "");
    chat::Message text_parts{ "user", "ab", std::nullopt };
    text_parts.parts = { { false, "a" }, { false, "b" } };
    chat::Message image_parts{ "user", "ab", std::nullopt };
    image_parts.parts = { { true, "" }, { false, "a" }, { true, "" }, { false, "b" } };
    const auto expect = [&](const std::string& what, const std::vector<chat::Message>& messages, const std::string& want) {
        ++tally.cases;
        try {
            const std::string got = format.render(messages, false);
            if (got != want) tally.fail(what + ": renders \"" + got + "\" where \"" + want + "\" is expected");
        } catch (const chat::TemplateError& e) {
            tally.fail(what + ": fails with \"" + e.what() + "\"");
        }
    };
    const auto refused = [&](const std::string& what, const std::vector<chat::Message>& messages) {
        ++tally.cases;
        try {
            format.render(messages, false);
            tally.fail(what + ": renders where the image's text is refused");
        } catch (const chat::TemplateError&) {}
    };
    expect("text parts without flat", { text_parts }, "[user]ab");
    format.flat = chat::FlatParts{ "\n\n", "<IMG>" };
    expect("text parts under flat", { text_parts }, "[user]a\n\nb");
    expect("image and text parts under flat", { image_parts }, "[user]<IMG>\n\na\n\n<IMG>\n\nb");
    expect("a string content under flat", { { "user", "ab", std::nullopt } }, "[user]ab");
    refused("the image's text in a string content", { { "user", "x<IMG>y", std::nullopt } });
    chat::Message typed = image_parts;
    typed.parts[1].text = "<IMG>";
    refused("the image's text in a text part", { typed });
    refused("the image's text in reasoning", { { "assistant", "x", std::string("<IMG>") } });
    ++tally.cases;
    try {
        format.refuse_image_text("a raw <IMG> prompt");
        tally.fail("a raw prompt holding the image's text is taken");
    } catch (const chat::TemplateError&) {}
}

// A reply split into its reasoning and content, inside a <think> the template opened (`opened`) or the reply opens, or as `segments`: the whole text and every cut at a byte or a pair of bytes give the same parts.
void check_reply_split(const std::string& what, bool opened, const std::string& text, const std::string& reasoning, const std::string& content, Tally& tally,
                       const chat::Segments* segments = nullptr, const chat::Brackets* brackets = nullptr) {
    auto split = [=](const std::vector<std::string>& pieces) {
        chat::ReplySplit splitter(opened, segments, brackets);
        chat::ReplySplit::Parts all;
        for (const std::string& piece : pieces) {
            const chat::ReplySplit::Parts p = splitter.feed(piece);
            all.reasoning += p.reasoning;
            all.content += p.content;
        }
        const chat::ReplySplit::Parts p = splitter.finish();
        all.reasoning += p.reasoning;
        all.content += p.content;
        return all;
    };
    std::vector<std::vector<std::string>> cuts = { { text } };
    for (size_t i = 0; i <= text.size(); ++i) {
        cuts.push_back({ text.substr(0, i), text.substr(i) });
        for (size_t j = i; j <= text.size(); ++j) cuts.push_back({ text.substr(0, i), text.substr(i, j - i), text.substr(j) });
    }
    std::vector<std::string> bytes;
    for (char c : text) bytes.push_back(std::string(1, c));
    cuts.push_back(bytes);
    for (const auto& pieces : cuts) {
        ++tally.cases;
        const chat::ReplySplit::Parts got = split(pieces);
        if (got.reasoning != reasoning || got.content != content)
            return tally.fail(what + ": split into reasoning \"" + got.reasoning + "\" and content \"" + got.content + "\" from " + std::to_string(pieces.size()) + " pieces");
    }
}

// A reply's content split into its text and its tool calls in `format`: the whole text at once and cut at every byte and every pair of bytes give the same content and calls, and each call's name comes with its first piece.
void check_tool_split(const std::string& what, chat::ToolFormat format, const chat::ToolTypes& typed, const std::string& text, const std::string& content,
                      const std::vector<Call>& calls, Tally& tally, bool single = false) {
    auto split = [&](const std::vector<std::string>& pieces, std::string& got, std::vector<Call>& found) {
        chat::ToolCallSplit splitter(format, typed, single);
        std::vector<chat::ToolCallDelta> deltas;
        for (const std::string& piece : pieces) {
            const chat::ToolCallSplit::Parts p = splitter.feed(piece);
            got += p.content;
            deltas.insert(deltas.end(), p.calls.begin(), p.calls.end());
        }
        const chat::ToolCallSplit::Parts p = splitter.finish();
        got += p.content;
        deltas.insert(deltas.end(), p.calls.begin(), p.calls.end());
        bool named = splitter.calls() == calls.size() && !splitter.open() && splitter.done() == (single && !calls.empty());
        for (const chat::ToolCallDelta& d : deltas) {
            if (d.index == found.size()) {
                named = named && !d.name.empty();
                found.push_back({ d.name, std::string() });
            } else {
                named = named && d.index + 1 == found.size() && d.name.empty();
            }
            if (d.index < found.size()) found[d.index].arguments += d.arguments;
        }
        return named;
    };
    std::vector<std::vector<std::string>> cuts = { { text } };
    for (size_t i = 0; i <= text.size(); ++i) {
        cuts.push_back({ text.substr(0, i), text.substr(i) });
        for (size_t j = i; j <= text.size(); j += 3) cuts.push_back({ text.substr(0, i), text.substr(i, j - i), text.substr(j) });
    }
    std::vector<std::string> bytes;
    for (char c : text) bytes.push_back(std::string(1, c));
    cuts.push_back(bytes);
    for (const auto& pieces : cuts) {
        ++tally.cases;
        std::string got;
        std::vector<Call> found;
        const bool named = split(pieces, got, found);
        if (got != content || !(found == calls) || !named)
            return tally.fail(what + ": split into content \"" + got + "\" and calls " + calls_text(found) + " from " + std::to_string(pieces.size()) +
                              " pieces, where the content is \"" + content + "\" and the calls " + calls_text(calls) + (named ? "" : ", or a call's name came late"));
    }
}

// How chat::tool_params writes each parameter of a schema: text where it admits only strings, JSON where it admits no string, structured where it admits both or names no type, read through anyOf, references, enum, const, items and properties.
void check_tool_params(Tally& tally) {
    using V = chat::ToolValue;
    const jmini::Value parameters = jmini::parse(R"({"type": "object", "properties": {
        "s": {"type": "string"}, "sn": {"type": ["string", "null"]}, "e": {"enum": ["a", "b"]}, "cs": {"const": "x"},
        "i": {"type": "integer"}, "in": {"type": ["integer", "null"]}, "b": {"type": "boolean"}, "cn": {"const": 3},
        "an": {"anyOf": [{"type": "array", "items": {"type": "string"}}, {"type": "null"}]}, "one": {"oneOf": [{"type": "object"}, {"type": "number"}]},
        "all": {"allOf": [{"$ref": "#/$defs/Item"}]}, "ref": {"$ref": "#/$defs/Tasks"}, "old": {"$ref": "#/definitions/Tasks"},
        "items": {"items": {"type": "object"}}, "props": {"properties": {"a": {"type": "string"}}},
        "sa": {"type": ["string", "array"]}, "as": {"anyOf": [{"type": "string"}, {"type": "object"}]}, "none": {"description": "no type"},
        "missing": {"$ref": "#/$defs/Missing"}, "loop": {"$ref": "#/$defs/Loop"}},
        "$defs": {"Tasks": {"type": "array", "items": {"$ref": "#/$defs/Item"}}, "Item": {"type": "object"}, "Loop": {"$ref": "#/$defs/Loop"}},
        "definitions": {"Tasks": {"type": "array"}}})");
    const std::map<std::string, V> expected = {
        { "s", V::text }, { "sn", V::text }, { "e", V::text }, { "cs", V::text },
        { "i", V::json }, { "in", V::json }, { "b", V::json }, { "cn", V::json }, { "an", V::json }, { "one", V::json },
        { "all", V::json }, { "ref", V::json }, { "old", V::json }, { "items", V::json }, { "props", V::json },
        { "sa", V::structured }, { "as", V::structured }, { "none", V::structured }, { "missing", V::structured }, { "loop", V::structured } };
    static const char* const names[] = { "text", "json", "structured" };
    ++tally.cases;
    const std::map<std::string, V> got = chat::tool_params(parameters);
    for (const auto& [key, v] : expected) {
        const auto at = got.find(key);
        if (at == got.end()) tally.fail("tool_params: no value for " + key);
        else if (at->second != v) tally.fail("tool_params: " + key + " is written as " + names[(int)at->second] + " where it is " + names[(int)v]);
    }
    if (got.size() != expected.size()) tally.fail("tool_params: " + std::to_string(got.size()) + " parameters where the schema declares " + std::to_string(expected.size()));
    ++tally.cases;
    if (!chat::tool_params(jmini::parse(R"({"type": "object"})")).empty()) tally.fail("tool_params: parameters for a schema without properties");
    // Parameters given as a reference into their own $defs, as a client building them from a model class writes them, are read through it, and the properties' references resolve against the same root.
    ++tally.cases;
    const std::map<std::string, V> root = chat::tool_params(jmini::parse(R"({"$ref": "#/$defs/Args", "$defs": {"Args": {"$ref": "#/$defs/Inner"},
        "Inner": {"type": "object", "properties": {"code": {"type": "string"}, "n": {"type": "integer"}, "tasks": {"$ref": "#/$defs/Tasks"}}, "required": ["code"]},
        "Tasks": {"type": "array"}}})"));
    if (root != std::map<std::string, V>{ { "code", V::text }, { "n", V::json }, { "tasks", V::json } })
        tally.fail("tool_params: " + std::to_string(root.size()) + " parameters, or not as their types give them, for parameters that refer into their root's $defs");
}

void check_tool_splits(Tally& tally) {
    using chat::ToolFormat;
    const chat::ToolTypes typed = { { "get_weather", { { "city", chat::ToolValue::text }, { "days", chat::ToolValue::json } } } };
    const std::string paris = "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}\n</tool_call>";
    check_tool_split("a JSON call alone", ToolFormat::json, typed, paris, "", { { "get_weather", "{\"city\": \"Paris\"}" } }, tally);
    check_tool_split("text and two JSON calls", ToolFormat::json, typed, "Let me check.\n" + paris + "\n<tool_call>\n{\"name\": \"noop\", \"arguments\": {}}\n</tool_call>",
                     "Let me check.", { { "get_weather", "{\"city\": \"Paris\"}" }, { "noop", "{}" } }, tally);
    check_tool_split("text after a JSON call", ToolFormat::json, typed, paris + "\n\nDone.", "Done.", { { "get_weather", "{\"city\": \"Paris\"}" } }, tally);
    check_tool_split("nested arguments", ToolFormat::json, typed, "<tool_call>{\"name\":\"f\",\"arguments\":{\"a\": {\"b\": [1, {\"c\": \"}\"}]}}}</tool_call>", "",
                     { { "f", "{\"a\": {\"b\": [1, {\"c\": \"}\"}]}}" } }, tally);
    check_tool_split("an escaped name", ToolFormat::json, typed, "<tool_call>\n{\"name\": \"a\\\"b\", \"arguments\": {}}\n</tool_call>", "", { { "a\"b", "{}" } }, tally);
    check_tool_split("an opening that is no call", ToolFormat::json, typed, "Look: <tool_call>\nnot json\n</tool_call> end", "Look: <tool_call>\nnot json\n</tool_call> end", {}, tally);
    check_tool_split("arguments first", ToolFormat::json, typed, "<tool_call>{\"arguments\": {}, \"name\": \"f\"}</tool_call>", "<tool_call>{\"arguments\": {}, \"name\": \"f\"}</tool_call>", {}, tally);
    check_tool_split("a call with arguments that are not JSON", ToolFormat::json, typed, "<tool_call>\n{\"name\": \"f\", \"arguments\": {\"a\": }\n</tool_call>", "", { { "f", "{\"a\":" } }, tally);
    check_tool_split("a JSON call cut short", ToolFormat::json, typed, "<tool_call>\n{\"name\": \"f\", \"arguments\": {\"a\": 1", "", { { "f", "{\"a\": 1" } }, tally);
    check_tool_split("an opening cut short", ToolFormat::json, typed, "x <tool_call>\n{\"na", "x <tool_call>\n{\"na", {}, tally);
    check_tool_split("text that only looks like an opening", ToolFormat::json, typed, "a < b <tool_c\n", "a < b <tool_c\n", {}, tally);
    check_tool_split("a reply without calls", ToolFormat::json, typed, "Plain reply.\n\n", "Plain reply.\n\n", {}, tally);
    // With one call a reply (parallel_tool_calls false), the reply ends at the first call's close: what follows it is not read.
    check_tool_split("two JSON calls, one a reply", ToolFormat::json, typed, "Let me check.\n" + paris + "\n<tool_call>\n{\"name\": \"noop\", \"arguments\": {}}\n</tool_call>\nDone.",
                     "Let me check.", { { "get_weather", "{\"city\": \"Paris\"}" } }, tally, true);
    check_tool_split("a reply without calls, one a reply", ToolFormat::json, typed, "Plain <tool_c reply.", "Plain <tool_c reply.", {}, tally, true);

    const std::string fn = "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n<parameter=days>\n3\n</parameter>\n</function>\n</tool_call>";
    check_tool_split("a function call", ToolFormat::xml, typed, fn, "", { { "get_weather", "{\"city\": \"Paris\", \"days\": 3}" } }, tally);
    check_tool_split("text and two function calls", ToolFormat::xml, typed, "Checking.\n\n" + fn + "\n<tool_call>\n<function=noop>\n</function>\n</tool_call>", "Checking.",
                     { { "get_weather", "{\"city\": \"Paris\", \"days\": 3}" }, { "noop", "{}" } }, tally);
    check_tool_split("a value of several lines", ToolFormat::xml, typed, "<tool_call>\n<function=f>\n<parameter=text>\na \"b\"\n\nc\\d\n</parameter>\n</function>\n</tool_call>", "",
                     { { "f", "{\"text\": \"a \\\"b\\\"\\u000a\\u000ac\\\\d\"}" } }, tally);
    check_tool_split("a typed value that is not JSON", ToolFormat::xml, typed, "<tool_call>\n<function=get_weather>\n<parameter=days>\nthree\n</parameter>\n</function>\n</tool_call>", "",
                     { { "get_weather", "{\"days\": \"three\"}" } }, tally);
    check_tool_split("a number for a tool the request leaves out", ToolFormat::xml, typed, "<tool_call>\n<function=f>\n<parameter=n>\n3\n</parameter>\n</function>\n</tool_call>", "",
                     { { "f", "{\"n\": \"3\"}" } }, tally);
    // A value's carriage returns are its own: only the newline after the parameter's tag and the one before its closing tag are the format's.
    check_tool_split("a value with carriage returns", ToolFormat::xml, typed,
                     "<tool_call>\n<function=get_weather>\n<parameter=city>\n\r\na\r\nb\n\r\n\n</parameter>\n</function>\n</tool_call>", "",
                     { { "get_weather", "{\"city\": \"\\u000d\\u000aa\\u000d\\u000ab\\u000a\\u000d\\u000a\"}" } }, tally);
    // Typed through parameters that refer into their root's $defs: a string that reads as a number stays a string, and a number is written as one.
    const chat::ToolTypes rooted = { { "lookup", chat::tool_params(jmini::parse(
        R"({"$ref": "#/$defs/Args", "$defs": {"Args": {"type": "object", "properties": {"code": {"type": "string"}, "n": {"type": "integer"}}}}})")) } };
    check_tool_split("parameters that refer into their root's $defs", ToolFormat::xml, rooted,
                     "<tool_call>\n<function=lookup>\n<parameter=code>\n[123]\n</parameter>\n<parameter=n>\n42\n</parameter>\n</function>\n</tool_call>", "",
                     { { "lookup", "{\"code\": \"[123]\", \"n\": 42}" } }, tally);
    // A tool the request leaves out, as a client that gives large tools' schemas on request does: an object or an array is written as JSON, other text as a string.
    check_tool_split("an array for a tool the request leaves out", ToolFormat::xml, typed,
                     "<tool_call>\n<function=create_tasks>\n<parameter=tasks>\n[{\"content\": \"a\"}]\n</parameter>\n<parameter=note>\n[a]\n</parameter>\n</function>\n</tool_call>", "",
                     { { "create_tasks", "{\"tasks\": [{\"content\": \"a\"}], \"note\": \"[a]\"}" } }, tally);
    check_tool_split("a function opening that is no call", ToolFormat::xml, typed, "<tool_call>\nhello\n</tool_call>", "<tool_call>\nhello\n</tool_call>", {}, tally);
    check_tool_split("a function call cut inside a parameter", ToolFormat::xml, typed, "<tool_call>\n<function=f>\n<parameter=a>\n1\n</parameter>\n<parameter=b>\nx", "",
                     { { "f", "{\"a\": \"1\"}" } }, tally);
    check_tool_split("a function call without its closing tag", ToolFormat::xml, typed, "<tool_call>\n<function=f>\n<parameter=a>\n1\n</parameter>\n</tool_call>", "",
                     { { "f", "{\"a\": \"1\"}" } }, tally);
    check_tool_split("two function calls, one a reply", ToolFormat::xml, typed, fn + "\n<tool_call>\n<function=noop>\n</function>\n</tool_call>", "",
                     { { "get_weather", "{\"city\": \"Paris\", \"days\": 3}" } }, tally, true);
    check_tool_split("text inside a call", ToolFormat::xml, typed, "<tool_call>\n<function=f>\njunk\n<parameter=a>\n1\n</parameter>\n</function>\n</tool_call>", "",
                     { { "f", "{\"a\": \"1\"}" } }, tally);

    // Call segments, as ReplySplit passes them on: the name the model gives, the call tag, and the JSON object's name and "args".
    const std::string open = "<|message_model|>", end = "<|end_message|>", tag = "<|content_invoke_tool_json|>";
    const std::string seg = open + "get_weather" + tag + "{\"name\":\"get_weather\",\"args\":{\"city\":\"Paris\",\"days\":3}}" + end;
    const std::string noop = open + "noop" + tag + "{\"name\":\"noop\",\"args\":{}}" + end;
    check_tool_split("a call segment", ToolFormat::segment, typed, seg, "", { { "get_weather", "{\"city\":\"Paris\",\"days\":3}" } }, tally);
    check_tool_split("text and two call segments", ToolFormat::segment, typed, "Let me check." + seg + noop, "Let me check.",
                     { { "get_weather", "{\"city\":\"Paris\",\"days\":3}" }, { "noop", "{}" } }, tally);
    check_tool_split("a call segment without a name before its tag", ToolFormat::segment, typed, open + tag + "{\"name\": \"f\", \"args\": {\"a\": [1, \"}\"]}}" + end, "",
                     { { "f", "{\"a\": [1, \"}\"]}" } }, tally);
    check_tool_split("a segment that is no call", ToolFormat::segment, typed, "a " + open + "x<|content_text|>y" + end, "a " + open + "x<|content_text|>y" + end, {}, tally);
    check_tool_split("a call segment under another key", ToolFormat::segment, typed, open + "f" + tag + "{\"name\":\"f\",\"arguments\":{}}" + end,
                     open + "f" + tag + "{\"name\":\"f\",\"arguments\":{}}" + end, {}, tally);
    check_tool_split("a call segment cut short", ToolFormat::segment, typed, open + "f" + tag + "{\"name\":\"f\",\"args\":{\"a\":1", "", { { "f", "{\"a\":1" } }, tally);
    check_tool_split("two call segments, one a reply", ToolFormat::segment, typed, seg + noop, "", { { "get_weather", "{\"city\":\"Paris\",\"days\":3}" } }, tally, true);

    // DeepSeek-V4.1's DSML calls as its encoding.py writes and parses them: one calls block of invokes, each value a string where marked string="true" and JSON otherwise.
    const std::string M = "\xef\xbd\x9c" "DSML" "\xef\xbd\x9c";
    const auto invoke = [&](const std::string& name, const std::string& params) { return "<" + M + " invoke name=\"" + name + "\">\n" + params + "\n</" + M + " invoke>"; };
    const auto param = [&](const std::string& key, bool text, const std::string& v) {
        return "<" + M + " parameter name=\"" + key + "\" string=\"" + (text ? "true" : "false") + "\">" + v + "</" + M + " parameter>";
    };
    const auto block = [&](const std::string& invokes) { return "\n\n<" + M + " calls>\n" + invokes + "\n</" + M + " calls>"; };
    const std::string weather = invoke("get_weather", param("city", true, "Paris") + "\n" + param("days", false, "3")), dnoop = invoke("noop", "");
    const Call paris_call = { "get_weather", "{\"city\": \"Paris\", \"days\": 3}" }, noop_call = { "noop", "{}" };
    check_tool_split("a DSML call", ToolFormat::dsml, typed, block(weather), "", { paris_call }, tally);
    check_tool_split("text and two DSML calls in one block", ToolFormat::dsml, typed, "Let me check." + block(weather + "\n" + dnoop), "Let me check.", { paris_call, noop_call }, tally);
    check_tool_split("text after a DSML block", ToolFormat::dsml, typed, block(weather) + "\n\nDone.", "Done.", { paris_call }, tally);
    check_tool_split("DSML values of every kind", ToolFormat::dsml, typed,
                     block(invoke("f", param("s", true, "a \"b\"\n\nc\\d") + "\n" + param("n", true, "3") + "\n" + param("o", false, "{\"a\": [1, 2]}") + "\n" + param("b", false, "true") + "\n" +
                                       param("z", false, "null") + "\n" + param("x", false, "-1.5") + "\n" + param("w", false, "three"))),
                     "", { { "f", "{\"s\": \"a \\\"b\\\"\\u000a\\u000ac\\\\d\", \"n\": \"3\", \"o\": {\"a\": [1, 2]}, \"b\": true, \"z\": null, \"x\": -1.5, \"w\": \"three\"}" } }, tally);
    check_tool_split("a namespaced DSML call", ToolFormat::dsml, typed, block(invoke("search::lookup", param("query", true, "value"))), "", { { "search::lookup", "{\"query\": \"value\"}" } }, tally);
    check_tool_split("a DSML opening that is no call", ToolFormat::dsml, typed, "Look: <" + M + " calls>\nhello\n</" + M + " calls> end", "Look: <" + M + " calls>\nhello\n</" + M + " calls> end", {}, tally);
    check_tool_split("an unspaced DSML block", ToolFormat::dsml, typed, "\n\n<" + M + "tool_calls>\n<" + M + "invoke name=\"f\">\n</" + M + "invoke>\n</" + M + "tool_calls>",
                     "\n\n<" + M + "tool_calls>\n<" + M + "invoke name=\"f\">\n</" + M + "invoke>\n</" + M + "tool_calls>", {}, tally);
    check_tool_split("a DSML opening cut short", ToolFormat::dsml, typed, "x <" + M + " calls>\n<" + M + " inv", "x <" + M + " calls>\n<" + M + " inv", {}, tally);
    check_tool_split("a DSML call cut inside a parameter", ToolFormat::dsml, typed,
                     "<" + M + " calls>\n<" + M + " invoke name=\"f\">\n" + param("a", false, "1") + "\n<" + M + " parameter name=\"b\" string=\"true\">x", "", { { "f", "{\"a\": 1}" } }, tally);
    check_tool_split("a DSML block cut after a call", ToolFormat::dsml, typed, "<" + M + " calls>\n" + weather + "\n", "", { paris_call }, tally);
    check_tool_split("a DSML call without its closing tag", ToolFormat::dsml, typed, "<" + M + " calls>\n<" + M + " invoke name=\"f\">\n" + param("a", false, "1") + "\n</" + M + " calls>", "",
                     { { "f", "{\"a\": 1}" } }, tally);
    check_tool_split("text inside a DSML block", ToolFormat::dsml, typed, block(invoke("f", "junk\n" + param("a", false, "1")) + "\nmore\n" + dnoop), "",
                     { { "f", "{\"a\": 1}" }, noop_call }, tally);
    // Bracket calls, their tags' tokens marked as ChatFormat::tag has them.
    const chat::Brackets& b = chat::bracket_tags();
    const std::string bweather = b.call + "get_weather" + b.args + "{\"city\": \"Paris\", \"days\": 3}", bnoop = b.call + "noop" + b.args + "{}";
    const std::string spelled = "[TOOL_CALLS]noop[ARGS]{}";
    check_tool_split("a bracket call", ToolFormat::bracket, typed, bweather, "", { paris_call }, tally);
    check_tool_split("text and two bracket calls", ToolFormat::bracket, typed, "Let me check.\n" + bweather + bnoop, "Let me check.\n", { paris_call, noop_call }, tally);
    check_tool_split("a bracket call spelled as text", ToolFormat::bracket, typed, "Write " + spelled + ".", "Write " + spelled + ".", {}, tally);
    check_tool_split("tags and brackets inside a bracket call's strings", ToolFormat::bracket, typed, b.call + "f" + b.args + "{\"a\": \"}\\\"]" + spelled + "\", \"b\": [{}, \"\\\\\"]}" + bnoop, "",
                     { { "f", "{\"a\": \"}\\\"]" + spelled + "\", \"b\": [{}, \"\\\\\"]}" }, noop_call }, tally);
    check_tool_split("text after a bracket call", ToolFormat::bracket, typed, bnoop + "\nDone.", "Done.", { noop_call }, tally);
    check_tool_split("a bracket call cut inside its arguments", ToolFormat::bracket, typed, b.call + "f" + b.args + "{\"a\": \"x", "", { { "f", "{\"a\": \"x" } }, tally);
    check_tool_split("a bracket call cut inside its name", ToolFormat::bracket, typed, "x " + b.call + "get_w", "x [TOOL_CALLS]get_w", {}, tally);
    check_tool_split("a bracket call without its arguments' tag", ToolFormat::bracket, typed, b.call + "[{\"name\": \"f\"}]" + bnoop, "[TOOL_CALLS][{\"name\": \"f\"}]", { noop_call }, tally);
    check_tool_split("a bracket call without a name", ToolFormat::bracket, typed, b.call + b.args + "{}", "[TOOL_CALLS][ARGS]{}", {}, tally);
    check_tool_split("bracket arguments that are no object", ToolFormat::bracket, typed, b.call + "f" + b.args + "none" + bnoop, "", { { "f", "none" }, noop_call }, tally);
    check_tool_split("two bracket calls, one a reply", ToolFormat::bracket, typed, bweather + bnoop, "", { paris_call }, tally, true);
    check_tool_split("two DSML calls, one a reply", ToolFormat::dsml, typed, block(weather + "\n" + dnoop) + "\nDone.", "", { paris_call }, tally, true);
}

// A tokenizer of one token a byte and the Qwen templates' special tokens, <|im_end|> its end of text.
bpe::Tokenizer qwen_byte_tokenizer() {
    gguf::GGUFModel m;
    gguf::MetaValue tokens, types, eos;
    tokens.vtype = types.vtype = gguf::V_ARRAY;
    tokens.u = gguf::V_STRING;
    types.u = gguf::V_UINT32;
    const auto bytes = bpe::build_byte_encoder();
    const auto add = [&](const std::string& t, uint64_t type) {
        gguf::MetaValue v, k;
        v.vtype = gguf::V_STRING;
        v.s = t;
        k.vtype = gguf::V_UINT32;
        k.u = type;
        tokens.arr.push_back(v);
        types.arr.push_back(k);
    };
    for (int b = 0; b < 256; ++b) add(bytes.at((uint8_t)b), 1);
    add("<|im_start|>", 3);
    add("<|im_end|>", 3);
    eos.vtype = gguf::V_UINT32;
    eos.u = 257;
    m.kv.push_back({ "tokenizer.ggml.tokens", tokens });
    m.kv.push_back({ "tokenizer.ggml.token_type", types });
    m.kv.push_back({ "tokenizer.ggml.eos_token_id", eos });
    return bpe::Tokenizer(m);
}

// Under a pinned template: chat_format reads the tool-call format Jinja's parse gives, a turn of calls read back as a reply and sent back renders the same bytes, and the next turn begins a tool result's ids.
// The end tokens place each message's end where its render ends, trailing whitespace aside, wherever that render begins the prompt.
void check_tool_template(const std::string& name, const chat::ChatFormat& format, const jmini::Value& t, const bpe::Tokenizer& tok, Tally& tally) {
    static const char* const names[] = { "none", "json", "xml", "segment", "dsml", "bracket" };
    ++tally.cases;
    if (names[(int)format.tool_format] != field(t, "tool_format").str)
        tally.fail(name + ": reads the tool-call format " + names[(int)format.tool_format] + " where the fixture records " + field(t, "tool_format").str);
    const auto args = [](const std::string& text) {
        jmini::Value v;
        v.t = jmini::Value::T::String;
        v.str = text;
        return v;
    };
    const chat::ToolTypes typed = { { "get_weather", { { "city", chat::ToolValue::text }, { "days", chat::ToolValue::json } } } };
    if (format.tool_format != chat::ToolFormat::none)
        for (const std::string& content : { std::string(), std::string("Let me check.") }) {
            ++tally.cases;
            const std::vector<chat::Message> ask = { { "user", "Weather in Paris?", std::nullopt } };
            chat::Message turn{ "assistant", content, std::nullopt };
            turn.tool_calls = { { "call_1", "get_weather", args("{\"city\": \"Paris\", \"days\": 3, \"note\": \"a\\r\\nb\\r\\n\"}") }, { "call_2", "noop", args("{}") } };
            const std::string where = name + " / a turn of calls" + (content.empty() ? "" : " after text");
            try {
                const std::string prompt = format.render(ask, true), whole = format.render({ ask[0], turn }, false);
                // The reply ends at the end token: Qwen's, the one a segment template writes after a reply, or DeepSeek's after a DSML template's.
                const size_t end = whole.rfind(format.segments ? "<|content_model_end_sampling|>" : format.tool_format == chat::ToolFormat::dsml ? deepseek_eos : "<|im_end|>");
                if (whole.compare(0, prompt.size(), prompt) != 0 || end == std::string::npos || end < prompt.size()) {
                    tally.fail(where + ": the turn's render does not begin with the prompt");
                    continue;
                }
                bool open = true;
                const chat::Message back = chat::reply_message(format, format.opens_reasoning(prompt), format.tool_format, typed, false, format.tagged(whole.substr(prompt.size(), end - prompt.size())), true, &open);
                const std::string again = format.render({ ask[0], back }, false);
                if (open || back.tool_calls.size() != 2 || again != whole)
                    tally.fail(where + ": read back as " + std::to_string(back.tool_calls.size()) + " calls and content \"" + back.content + "\", it renders\n" + again + "\nwhere the turn renders\n" + whole);
                ++tally.cases;
                std::vector<chat::Message> after = { ask[0], back, { "tool", "21", std::nullopt } };
                const std::vector<uint32_t> next = chat::stable_prefix(format, tok, { ask[0], back }, false), full = tok.encode(format.render(after, true));
                if (next.empty() || next.size() > full.size() || !std::equal(next.begin(), next.end(), full.begin()))
                    tally.fail(where + ": the next turn's " + std::to_string(next.size()) + " ids do not begin a tool result's render");
            } catch (const chat::TemplateError& e) {
                tally.fail(where + ": fails with \"" + e.what() + "\"");
            }
        }
    for (const bool system : { false, true }) {
        std::vector<chat::Message> c = { { "user", "a", std::nullopt }, { "assistant", "b", std::nullopt }, { "user", "c", std::nullopt } };
        if (system) c.insert(c.begin(), { "system", "s", std::nullopt });
        const std::string where = name + " / the end tokens of a conversation " + (system ? "with" : "without") + " a system message";
        ++tally.cases;
        const std::string prompt = format.render(c, true);
        const std::vector<uint32_t> ids = tok.encode(prompt);
        std::vector<size_t> points, bytes;
        size_t at = 0;
        for (size_t i = 0; i < ids.size(); ++i) {
            if (tok.is_eos(ids[i])) points.push_back(i + 1);
            bytes.push_back(at += tok.decode({ ids[i] }).size());
        }
        const size_t own = chat::own_end_tokens(format, tok, c, {});
        // End tokens that do not number the messages, none as under Inkling-2-Mini's template or one per reply as under Mistral 5's, leave the ends to the renders (the server's MessageEnds), which must end on a token.
        // A template that writes an end token after every message must number them all.
        const size_t replies = (size_t)std::count_if(c.begin(), c.end(), [](const chat::Message& m) { return m.role == "assistant"; });
        const bool renders = points.empty() || points.size() == replies + own;
        if (!renders && points.size() != c.size() + own) {
            tally.fail(where + ": " + std::to_string(points.size()) + " end tokens for " + std::to_string(c.size()) + " messages and " + std::to_string(own) + " of the template's own");
            continue;
        }
        size_t compared = 0;
        for (size_t k = 1; k <= c.size(); ++k) {
            std::string part;
            try { part = format.render(std::vector<chat::Message>(c.begin(), c.begin() + (std::ptrdiff_t)k), false); }
            catch (const chat::TemplateError&) { continue; }
            if (prompt.compare(0, part.size(), part) != 0) continue;
            ++compared;
            size_t len = part.size();
            while (len > 0 && (part[len - 1] == '\n' || part[len - 1] == ' ')) --len;
            const size_t rows = (size_t)(std::upper_bound(bytes.begin(), bytes.end(), len) - bytes.begin());
            if (renders) {
                if (!std::binary_search(bytes.begin(), bytes.end(), len)) tally.fail(where + ": message " + std::to_string(k) + "'s render ends inside a token");
            } else if (rows != points[own + k - 1]) tally.fail(where + ": message " + std::to_string(k) + " ends at row " + std::to_string(points[own + k - 1]) + " by the end tokens and " + std::to_string(rows) + " by its render");
        }
        if (!compared) tally.fail(where + ": no render of the conversation up to a message begins its prompt");
    }
}

std::string repeated(const std::string& s, size_t n) {
    std::string out;
    for (size_t k = 0; k < n; ++k) out += s;
    return out;
}

// A conversation ending in an assistant turn under the Qwen3 template of the official repositories (the tokenizer_config.json of Qwen/Qwen3-0.6B, 8B and 14B), which finds the last user turn through `messages[::-1]`.
// The assistant turn after that user turn keeps its reasoning, as transformers 5.17.0 renders it; the old renderer dropped it, and the fixture holds the same case under the template's SHA-256 pin.
const char* const qwen3_repositories =
    "{%- if tools %}\n"
    "    {{- '<|im_start|>system\\n' }}\n"
    "    {%- if messages[0].role == 'system' %}\n"
    "        {{- messages[0].content + '\\n\\n' }}\n"
    "    {%- endif %}\n"
    "    {{- \"# Tools\\n\\nYou may call one or more functions to assist with the user query.\\n\\nYou are provided with function signatures within <tools></tools> XML tags:\\n<tools>\" }}\n"
    "    {%- for tool in tools %}\n"
    "        {{- \"\\n\" }}\n"
    "        {{- tool | tojson }}\n"
    "    {%- endfor %}\n"
    "    {{- \"\\n</tools>\\n\\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\\n<tool_call>\\n{\\\"name\\\": <function-name>, \\\"arguments\\\": <args-json-object>}\\n</tool_call><|im_end|>\\n\" }}\n"
    "{%- else %}\n"
    "    {%- if messages[0].role == 'system' %}\n"
    "        {{- '<|im_start|>system\\n' + messages[0].content + '<|im_end|>\\n' }}\n"
    "    {%- endif %}\n"
    "{%- endif %}\n"
    "{%- set ns = namespace(multi_step_tool=true, last_query_index=messages|length - 1) %}\n"
    "{%- for message in messages[::-1] %}\n"
    "    {%- set index = (messages|length - 1) - loop.index0 %}\n"
    "    {%- if ns.multi_step_tool and message.role == \"user\" and message.content is string and not(message.content.startswith('<tool_response>') and message.content.endswith('</tool_response>')) %}\n"
    "        {%- set ns.multi_step_tool = false %}\n"
    "        {%- set ns.last_query_index = index %}\n"
    "    {%- endif %}\n"
    "{%- endfor %}\n"
    "{%- for message in messages %}\n"
    "    {%- if message.content is string %}\n"
    "        {%- set content = message.content %}\n"
    "    {%- else %}\n"
    "        {%- set content = '' %}\n"
    "    {%- endif %}\n"
    "    {%- if (message.role == \"user\") or (message.role == \"system\" and not loop.first) %}\n"
    "        {{- '<|im_start|>' + message.role + '\\n' + content + '<|im_end|>' + '\\n' }}\n"
    "    {%- elif message.role == \"assistant\" %}\n"
    "        {%- set reasoning_content = '' %}\n"
    "        {%- if message.reasoning_content is string %}\n"
    "            {%- set reasoning_content = message.reasoning_content %}\n"
    "        {%- else %}\n"
    "            {%- if '</think>' in content %}\n"
    "                {%- set reasoning_content = content.split('</think>')[0].rstrip('\\n').split('<think>')[-1].lstrip('\\n') %}\n"
    "                {%- set content = content.split('</think>')[-1].lstrip('\\n') %}\n"
    "            {%- endif %}\n"
    "        {%- endif %}\n"
    "        {%- if loop.index0 > ns.last_query_index %}\n"
    "            {%- if loop.last or (not loop.last and reasoning_content) %}\n"
    "                {{- '<|im_start|>' + message.role + '\\n<think>\\n' + reasoning_content.strip('\\n') + '\\n</think>\\n\\n' + content.lstrip('\\n') }}\n"
    "            {%- else %}\n"
    "                {{- '<|im_start|>' + message.role + '\\n' + content }}\n"
    "            {%- endif %}\n"
    "        {%- else %}\n"
    "            {{- '<|im_start|>' + message.role + '\\n' + content }}\n"
    "        {%- endif %}\n"
    "        {%- if message.tool_calls %}\n"
    "            {%- for tool_call in message.tool_calls %}\n"
    "                {%- if (loop.first and content) or (not loop.first) %}\n"
    "                    {{- '\\n' }}\n"
    "                {%- endif %}\n"
    "                {%- if tool_call.function %}\n"
    "                    {%- set tool_call = tool_call.function %}\n"
    "                {%- endif %}\n"
    "                {{- '<tool_call>\\n{\"name\": \"' }}\n"
    "                {{- tool_call.name }}\n"
    "                {{- '\", \"arguments\": ' }}\n"
    "                {%- if tool_call.arguments is string %}\n"
    "                    {{- tool_call.arguments }}\n"
    "                {%- else %}\n"
    "                    {{- tool_call.arguments | tojson }}\n"
    "                {%- endif %}\n"
    "                {{- '}\\n</tool_call>' }}\n"
    "            {%- endfor %}\n"
    "        {%- endif %}\n"
    "        {{- '<|im_end|>\\n' }}\n"
    "    {%- elif message.role == \"tool\" %}\n"
    "        {%- if loop.first or (messages[loop.index0 - 1].role != \"tool\") %}\n"
    "            {{- '<|im_start|>user' }}\n"
    "        {%- endif %}\n"
    "        {{- '\\n<tool_response>\\n' }}\n"
    "        {{- content }}\n"
    "        {{- '\\n</tool_response>' }}\n"
    "        {%- if loop.last or (messages[loop.index0 + 1].role != \"tool\") %}\n"
    "            {{- '<|im_end|>\\n' }}\n"
    "        {%- endif %}\n"
    "    {%- endif %}\n"
    "{%- endfor %}\n"
    "{%- if add_generation_prompt %}\n"
    "    {{- '<|im_start|>assistant\\n' }}\n"
    "    {%- if enable_thinking is defined and enable_thinking is false %}\n"
    "        {{- '<think>\\n\\n</think>\\n\\n' }}\n"
    "    {%- endif %}\n"
    "{%- endif %}";
const char* const qwen3_repositories_expected =
    "<|im_start|>system\nYou are helpful.<|im_end|>\n<|im_start|>user\nRemember violet.<|im_end|>\n<|im_start|>assistant\n<think>\nReason.\n</think>\n\nAnswer.<|im_end|>\n";

// How much of a prompt a follow-up turn begins with (chat::stable_prefix), over a tokenizer of one token a byte below 128: the ids of the conversation rendered without the generation prompt where they prefix the prompt's, else 0.
void check_stable_prefix(Tally& tally) {
    gguf::GGUFModel m;
    gguf::MetaValue tokens;
    tokens.vtype = gguf::V_ARRAY;
    tokens.u = gguf::V_STRING;
    const auto bytes = bpe::build_byte_encoder();
    for (int b = 0; b < 128; ++b) {
        gguf::MetaValue t;
        t.vtype = gguf::V_STRING;
        t.s = bytes.at((uint8_t)b);
        tokens.arr.push_back(t);
    }
    m.kv.push_back({ "tokenizer.ggml.tokens", tokens });
    const bpe::Tokenizer tok(m);
    const std::vector<chat::Message> messages = { { "user", "Hello there.", std::nullopt }, { "assistant", "Hi.", std::nullopt }, { "user", "Go on.", std::nullopt } };
    const std::string turns = "{% for m in messages %}<{{ m.role }}>{{ m.content }}\n{% endfor %}";
    const chat::ChatFormat plain = chat::chat_format(turns + "{% if add_generation_prompt %}<assistant>\n{% endif %}", "", "");
    const std::vector<uint32_t> prompt = tok.encode(plain.render(messages, true));
    const size_t stable = tok.encode(plain.render(messages, false)).size();
    ++tally.cases;
    if (stable >= prompt.size() || chat::stable_prefix(plain, tok, messages, prompt) != stable)
        tally.fail("the stable prefix of a conversation is not its render without the generation prompt");
    ++tally.cases;
    const std::vector<uint32_t> other(prompt.begin(), prompt.begin() + 5);
    if (chat::stable_prefix(plain, tok, messages, other) != 5) tally.fail("the stable prefix runs past the prompt it prefixes");
    const chat::ChatFormat refusing =
        chat::chat_format("{% if not add_generation_prompt %}{{ raise_exception('a generation prompt is required') }}{% endif %}" + turns + "<assistant>\n", "", "");
    ++tally.cases;
    if (chat::stable_prefix(refusing, tok, messages, prompt) != 0) tally.fail("a template refusing the render without the generation prompt gives a stable prefix");
    ++tally.cases;
    if (chat::stable_prefix(plain, tok, { { "user", "caf\xc3\xa9", std::nullopt } }, prompt) != 0) tally.fail("a text the tokenizer refuses gives a stable prefix");

    // The rows that say whose conversation a prompt is (chat::lasting) begin its next message's prompt, also where the reply's thought is left out of it, and not that of a longer first message.
    const std::string open = "{% for m in messages %}<{{ m.role }}>{{ m.content }}{% endfor %}{% if add_generation_prompt %}<assistant>[{% endif %}";
    for (const std::string& text : { turns + "{% if add_generation_prompt %}<assistant>\n{% endif %}", open }) {
        const chat::ChatFormat f = chat::chat_format(text, "", "");
        const auto lasting = [&](const std::vector<chat::Message>& m) {
            std::vector<uint32_t> ids = tok.encode(f.render(m, true));
            ids.resize(chat::lasting(m, chat::stable_prefix(f, tok, m, ids), ids.size()));
            return ids;
        };
        const auto begins = [&](const std::vector<uint32_t>& a, const std::vector<chat::Message>& m) {
            const std::vector<uint32_t> b = tok.encode(f.render(m, true));
            return a.size() <= b.size() && std::equal(a.begin(), a.end(), b.begin());
        };
        const std::vector<chat::Message> hi = { { "system", "Be brief.", std::nullopt }, { "user", "hi", std::nullopt } };
        std::vector<chat::Message> longer = hi, next = hi;
        longer.back().content = "hi there";
        next.push_back({ "assistant", "Hello.", std::string("A greeting.") }), next.push_back({ "user", "Go on.", std::nullopt });
        const std::vector<uint32_t> ids = lasting(hi);
        ++tally.cases;
        if (ids.empty() || !begins(ids, next)) tally.fail("a conversation's next message does not begin with the rows that name it");
        ++tally.cases;
        if (begins(ids, longer)) tally.fail("a longer first message is taken for the next message of a shorter one's conversation");
        ++tally.cases;
        if (!lasting({ hi[0] }).empty()) tally.fail("a system prompt alone names a conversation");
        next.back() = { "tool", "42", std::nullopt };
        ++tally.cases;
        if (lasting(next) != tok.encode(f.render(next, false))) tally.fail("a tool result's conversation is named by more or less than its messages");
    }

    // After a reply, the ids a next turn begins with: up to the next user turn's text, or up to the reply's end while it is written, and without the reasoning where the template renders it only for the last turn.
    std::vector<chat::Message> replied = messages;
    replied.push_back({ "assistant", "Sure thing.", std::string("Thinking.") });
    const std::string before = "<user>Hello there.\n<assistant>Hi.\n<user>Go on.\n<assistant>Sure thing.";
    ++tally.cases;
    if (chat::stable_prefix(plain, tok, replied, false) != tok.encode(before + "\n<user>")) tally.fail("a next turn after a whole reply does not begin where its user turn does");
    ++tally.cases;
    if (chat::stable_prefix(plain, tok, replied, true) != tok.encode(before)) tally.fail("a next turn after a reply being written runs past what is written");
    const chat::ChatFormat reasoning = chat::chat_format(
        "{% for m in messages %}<{{ m.role }}>{% if loop.last and m.reasoning_content %}[{{ m.reasoning_content }}]{% endif %}{{ m.content }}\n{% endfor %}"
        "{% if add_generation_prompt %}<assistant>\n{% endif %}", "", "");
    ++tally.cases;
    if (chat::stable_prefix(reasoning, tok, replied, false) != tok.encode(before + "\n<user>"))
        tally.fail("a next turn keeps the reasoning a template renders only for the last turn");
    replied.back().content = "caf\xc3\xa9";
    ++tally.cases;
    if (!chat::stable_prefix(plain, tok, replied, false).empty()) tally.fail("a reply the tokenizer refuses gives a next turn");
}

// The tokenizer of a fixture holding part of a vocabulary by id, its token types and merges; an id it does not hold is an unused token no text gives.
bpe::Tokenizer fixture_tokenizer(const jmini::Value& fixture) {
    gguf::GGUFModel m;
    gguf::MetaValue tokens, types, merges;
    tokens.vtype = types.vtype = merges.vtype = gguf::V_ARRAY;
    tokens.u = merges.u = gguf::V_STRING;
    types.u = gguf::V_UINT32;
    size_t n = 0;
    for (const auto& kv : field(fixture, "tokens").obj) n = std::max(n, size_t(std::stoul(kv.first)) + 1);
    tokens.arr.resize(n);
    types.arr.resize(n);
    for (size_t i = 0; i < n; ++i) {
        tokens.arr[i].vtype = gguf::V_STRING;
        tokens.arr[i].s = "\x01unused" + std::to_string(i);
        types.arr[i].vtype = gguf::V_UINT32;
        types.arr[i].u = 5;
    }
    for (const auto& kv : field(fixture, "tokens").obj) {
        tokens.arr[std::stoul(kv.first)].s = kv.second.str;
        types.arr[std::stoul(kv.first)].u = 1;
    }
    for (const auto& kv : field(fixture, "token_types").obj) types.arr[std::stoul(kv.first)].u = uint64_t(kv.second.num);
    for (const auto& merge : field(fixture, "merges").arr) {
        gguf::MetaValue v;
        v.vtype = gguf::V_STRING;
        v.s = merge.str;
        merges.arr.push_back(v);
    }
    gguf::MetaValue model, pre;
    model.vtype = pre.vtype = gguf::V_STRING;
    model.s = "gpt2";
    pre.s = fixture.get("pre") ? field(fixture, "pre").str : "joyai-llm";
    m.kv.push_back({ "tokenizer.ggml.model", model });
    m.kv.push_back({ "tokenizer.ggml.pre", pre });
    m.kv.push_back({ "tokenizer.ggml.tokens", tokens });
    m.kv.push_back({ "tokenizer.ggml.token_type", types });
    m.kv.push_back({ "tokenizer.ggml.merges", merges });
    return bpe::Tokenizer(m);
}

// How many of `ids` a fixture types as control or user-defined tokens.
size_t control_ids(const jmini::Value& fixture, const std::vector<uint32_t>& ids) {
    return (size_t)std::count_if(ids.begin(), ids.end(), [&](uint32_t id) { return field(fixture, "token_types").get(std::to_string(id)) != nullptr; });
}

// The ids of replies as the model's reference reads them, its tags as tokens or only spelled: fed token by token as the server feeds them, and kept as chat keeps them.
void check_reply_ids(const std::string& where, const chat::ChatFormat& format, const bpe::Tokenizer& tok, const jmini::Value& replies, Tally& tally) {
    for (const auto& c : replies.arr) {
        std::vector<uint32_t> ids;
        for (const auto& id : field(c, "ids").arr) ids.push_back(uint32_t(id.num));
        const auto& reasoning = field(c, "reasoning_content");
        std::vector<Call> calls;
        for (const auto& call : field(c, "calls").arr) calls.push_back({ field(call, "name").str, field(call, "arguments").str });
        const auto same = [&](const std::string& how, const chat::Message& m) {
            ++tally.cases;
            std::vector<Call> found;
            for (const chat::ToolCall& call : m.tool_calls) found.push_back({ call.name, call.arguments.str });
            if (m.content != field(c, "content").str || !(found == calls) || m.reasoning_content.value_or("(none)") != (reasoning.isString() ? reasoning.str : "(none)"))
                tally.fail(where + " / reply " + field(c, "name").str + ", " + how + ": content \"" + m.content + "\", reasoning \"" + m.reasoning_content.value_or("(none)") + "\" and calls " + calls_text(found));
        };
        same("kept", format.assistant(tok, ids));
        for (const bool tools : { true, false }) {
            chat::ReplySplit split = format.split(false);
            chat::ToolCallSplit caller(tools ? format.tool_format : chat::ToolFormat::none, {}, false);
            chat::Message m{ "assistant", "", std::nullopt };
            std::string thought, text;
            bool called = false, late = false;   // late: a think token after a call's, which is reasoning only where the call is text
            const auto take = [&](const chat::ReplySplit::Parts& parts, bool last) {
                thought += parts.reasoning;
                if (!tools) { m.content += parts.content; return; }
                chat::ToolCallSplit::Parts t = caller.feed(parts.content);
                m.content += t.content;
                chat::gather_calls(m.tool_calls, t.calls);
                if (!last) return;
                t = caller.finish();
                m.content += t.content;
                chat::gather_calls(m.tool_calls, t.calls);
            };
            for (uint32_t id : ids) {
                const std::string piece = tok.decode({ id });
                late |= called && format.tag(tok, id, false);
                called |= piece == "[TOOL_CALLS]";
                text += piece;
                take(split.feed(format.tag(tok, id, tools) ? chat::kTagToken + piece : piece), false);
            }
            take(split.finish(), true);
            if (split.reasoned()) m.reasoning_content = thought;
            if (tools) { same("streamed", m); continue; }
            // Without tools a call's tags are the text the model wrote, and no mark is left in it.
            if (late) continue;
            ++tally.cases;
            if (!m.tool_calls.empty() || text.size() < m.content.size() || text.compare(text.size() - m.content.size(), std::string::npos, m.content) != 0)
                tally.fail(where + " / reply " + field(c, "name").str + ", without tools: content \"" + m.content + "\"");
        }
    }
}

// The reference encoder's ids, and HF's for the whole string where given, for conversations whose request text holds control-token text (tests/data/deepseek41_control_text.json, tools/gen_baseline.py control-text-deepseek41).
// Each renders under the fixture's template as encoding.py writes it and gives encoding.py's ids with the fixture's kept texts as the loader's LiteralText, and HF's without them.
void check_control_text(const std::string& where, const jmini::Value& fixture, Tally& tally) {
    const bpe::Tokenizer tok = fixture_tokenizer(fixture);
    const chat::ChatFormat whole_string = chat::chat_format(field(fixture, "template").str, field(fixture, "bos_token").str, field(fixture, "eos_token").str);
    if (!whole_string.program) { tally.fail(where + ": refused: " + whole_string.refusal); return; }
    chat::LiteralText literal{tok.specials, {}};
    for (const auto& text : field(fixture, "kept").arr) literal.kept.push_back(text.str);
    chat::ChatFormat format = whole_string;
    format.literal = std::make_shared<const chat::LiteralText>(literal);
    const auto want = [](const jmini::Value& list) {
        std::vector<uint32_t> ids;
        for (const auto& id : list.arr) ids.push_back(uint32_t(id.num));
        return ids;
    };
    for (const auto& c : field(fixture, "cases").arr) {
        const std::string name = where + " / " + field(c, "name").str;
        const std::vector<uint32_t> ids = want(field(c, "ids"));
        tally.cases += 2;
        try {
            const std::vector<chat::Message> messages = client_messages(format, field(c, "messages"));
            const chat::Prompt prompt = format.prompt(messages, true);
            const std::string& text = prompt.text;
            if (text != field(c, "text").str) { tally.fail(name + ": renders\n" + text + "\nwhere the reference writes\n" + field(c, "text").str); continue; }
            ++tally.cases;
            if (whole_string.render(messages, true) != text) tally.fail(name + ": the render's text differs without LiteralText");
            const std::vector<uint32_t> got = format.encode(tok, messages, true);
            if (got != ids)
                tally.fail(name + ": " + std::to_string(got.size()) + " ids, " + std::to_string(control_ids(fixture, got)) + " of them control, where the reference gives " +
                           std::to_string(ids.size()) + ", " + std::to_string(control_ids(fixture, ids)) + " control");
            if (const auto* whole = c.get("whole_string_ids"); whole && tok.encode(text) != want(*whole)) tally.fail(name + ": the whole string's ids are not HF's");
        } catch (const std::exception& e) {
            tally.fail(name + ": " + e.what());
        }
    }
    if (const auto* replies = fixture.get("replies")) check_reply_ids(where, format, tok, *replies, tally);
    if (literal.kept.empty()) return;
    // A variable's control text is plain, a kept one too; the assistant's own text keeps it, and a request text holding a marker is refused.
    chat::ChatFormat probe = chat::chat_format("{{ x }}|{{ messages[0].content }}", "", "");
    probe.literal = format.literal;
    const std::string grounding = literal.kept.at(0);
    const std::vector<chat::TemplateVar> vars{{"x", chat::jj::Value::str(grounding)}};
    tally.cases += 3;
    try {
        const chat::Prompt p = probe.prompt({{"assistant", grounding, std::nullopt}}, false, vars);
        const std::vector<std::pair<size_t, size_t>> want{{0, grounding.size()}};
        if (p.text != grounding + "|" + grounding || p.literal != want) tally.fail(where + ": a variable's kept text is not plain, or the assistant's is not kept");
    } catch (const std::exception& e) {
        tally.fail(where + ": " + e.what());
    }
    try {
        (void)probe.prompt({{"user", "a \xef\xb7\x90 b", std::nullopt}}, false, vars);
        tally.fail(where + ": a request text holding U+FDD0 is not refused");
    } catch (const chat::TemplateError&) {
    }
    probe.literal = nullptr;
    if (!probe.prompt({{"user", grounding, std::nullopt}}, false, vars).literal.empty()) tally.fail(where + ": a format without LiteralText gives plain ranges");
}

int main(int argc, char** argv) {
    try {
        if (argc < 2) throw std::runtime_error("usage: llmx-chat-template-test FIXTURE.json...");
        Tally tally;
        const bpe::Tokenizer qwen_bytes = qwen_byte_tokenizer();
        size_t templates = 0, features = 0, refused = 0, splits = 0, goldens = 0, encodings = 0;
        std::map<std::string, std::string> sources;   // the templates read so far, by SHA-256
        for (int arg = 1; arg < argc; ++arg) {
            if (std::filesystem::is_directory(argv[arg])) {
                encodings += check_encoding_cases(argv[arg], sources, tally);
                continue;
            }
            std::ifstream input(argv[arg], std::ios::binary);
            if (!input) throw std::runtime_error(std::string("cannot open ") + argv[arg]);
            const std::string text{ std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>() };
            const auto fixture = jmini::Parser(text).parse();
            const std::string& bos = field(fixture, "bos_token").str;
            const std::string& eos = field(fixture, "eos_token").str;
            if (fixture.get("kept")) { check_control_text(argv[arg], fixture, tally); continue; }

            // A model's chat goldens: each case's messages rendered under the file's template, against the reference's render.
            if (const auto* pinned = fixture.get("template_sha256")) {
                const auto source = sources.find(pinned->str);
                if (source == sources.end()) throw std::runtime_error(std::string(argv[arg]) + ": its template is in no fixture read before it");
                const chat::ChatFormat format = chat::chat_format(source->second, bos, eos);
                for (const auto& c : field(fixture, "cases").arr) {
                    ++goldens;
                    ++tally.cases;
                    const std::string where = std::string(argv[arg]) + " / " + field(c, "name").str, &expected = field(c, "text").str;
                    try {
                        const std::string actual = render_case(format, c);
                        if (actual != expected) tally.fail(where + ": renders\n" + actual + "\nwhere the reference renders\n" + expected);
                    } catch (const chat::TemplateError& e) {
                        tally.fail(where + ": fails with \"" + e.what() + "\" where the reference renders");
                    }
                }
                continue;
            }
            for (const auto& t : field(fixture, "templates").arr) {
                ++templates;
                const std::string& name = field(t, "name").str;
                const std::string& source = field(t, "template").str;
                core::Sha sha(true);
                sha.update(source.data(), source.size());
                if (sha.hex() != field(t, "sha256").str) { tally.fail(name + ": the template does not match its SHA-256 pin"); continue; }
                sources[sha.hex()] = source;
                const chat::ChatFormat format = chat::chat_format(source, bos, eos);
                if (!format.program) { tally.fail(name + ": refused: " + format.refusal); continue; }
                check_cases(name, format, field(t, "cases"), tally);
                check_server_cases(name, format, field(t, "server_cases"), tally);
                check_tool_template(name, format, t, qwen_bytes, tally);
                check_turns(name, format, fixture, t, tally);
                check_segment_replies(name, format, t, tally);
            }
            if (const auto* list = fixture.get("features"))
                for (const auto& f : list->arr) {
                    ++features;
                    const std::string name = "feature " + field(f, "name").str;
                    const chat::ChatFormat format = chat::chat_format(field(f, "template").str, bos, eos);
                    if (!format.program) { tally.fail(name + ": refused: " + format.refusal); continue; }
                    check_cases(name, format, field(f, "cases"), tally);
                }
            if (const auto* list = fixture.get("refused"))
                for (const auto& r : list->arr) {
                    ++refused;
                    const chat::ChatFormat format = chat::chat_format(field(r, "template").str, bos, eos);
                    if (format.program) tally.fail("refusal " + field(r, "name").str + ": parsed, though it holds " + field(r, "why").str);
                }
            if (const auto* list = fixture.get("splits"))
                for (const auto& s : list->arr) {
                    ++splits;
                    const chat::Message turn = chat::assistant_turn(field(s, "text").str);
                    const auto& reasoning = field(s, "reasoning_content");
                    const bool none = reasoning.t == jmini::Value::T::Null;
                    if (turn.role != "assistant" || turn.content != field(s, "content").str || turn.reasoning_content.has_value() == none ||
                        (!none && *turn.reasoning_content != reasoning.str))
                        tally.fail("split of \"" + field(s, "text").str + "\": reply \"" + turn.content + "\", reasoning " +
                                   (turn.reasoning_content ? "\"" + *turn.reasoning_content + "\"" : std::string("none")));
                }
        }
        // A date format the C runtime does not take renders as that runtime writes it or fails the render, as Python's strftime does on the same platform, and never ends the process, as the MSVC runtime does without a handler of the thread's own.
        {
            const chat::ChatFormat format = chat::chat_format("{{ strftime_now('%Q %-d %Ez') }}", "", "");
            try { format.render({ { "user", "x", std::nullopt } }, false); } catch (const chat::TemplateError&) {}
        }
        check_stable_prefix(tally);
        check_flat_parts(tally);
        check_tool_params(tally);
        check_tool_splits(tally);
        {
            ++tally.cases;
            const chat::ChatFormat format = chat::chat_format(qwen3_repositories, "", "<|im_end|>");
            const std::vector<chat::Message> ending = { { "system", "You are helpful.", std::nullopt }, { "user", "Remember violet.", std::nullopt },
                                                        { "assistant", "<think>Reason.</think>\n\nAnswer.", std::nullopt } };
            const std::string shipped = format.render(ending, false);
            if (shipped != qwen3_repositories_expected)
                tally.fail("the Qwen3 template of the official repositories renders a conversation ending in an assistant turn as\n" + shipped +
                           "\nwhere transformers renders\n" + qwen3_repositories_expected);
        }
        // Templates that would take the host stack past its end, or build values no render can free or print, are refused or fail where Python has no such limit.
        check_limit("a sum of 200000 terms", "{{ 1" + repeated(" + 1", 199999) + " }}", false, "nested too deeply", tally);
        check_limit("200000 attributes", "{{ x" + repeated(".y", 200000) + " }}", false, "nested too deeply", tally);
        check_limit("200000 filters", "{{ x" + repeated("|trim", 200000) + " }}", false, "nested too deeply", tally);
        check_limit("a map naming map 5000 times", "{{ 'a'|map(" + repeated("'map', ", 5000) + "'upper') }}", false,
                    "maximum recursion depth exceeded", tally);
        check_limit("a macro recursing 99 deep through ten statements a level",
                    "{% macro f(n) %}" + repeated("{% for i in [1] %}{% if true %}", 5) + "{% if n > 0 %}{{ f(n - 1) }}{% endif %}" +
                    repeated("{% endif %}{% endfor %}", 5) + "{% endmacro %}{{ f(99) }}", false, "maximum recursion depth exceeded", tally);
        check_limit("a macro recursing 20 deep", "{% macro f(n) %}{% if n > 0 %}{{ f(n - 1) }}{% endif %}{% endmacro %}{{ f(20) }}", true, "", tally);
        check_limit("a list nested 1000 deep", "{% set ns = namespace(v=[]) %}{% for i in range(1000) %}{% set ns.v = [ns.v] %}{% endfor %}", false,
                    "a value nested more than 100 deep is not supported", tally);
        check_limit("a namespace holding itself", "{% set ns = namespace(a=1) %}{% set ns.me = ns %}{{ ns }}", false,
                    "a namespace holding a namespace is not supported", tally);
        check_limit("a chain of namespaces", "{% set ns = namespace(a=1) %}{% set outer = namespace(inner=ns) %}", false,
                    "a namespace holding a namespace is not supported", tally);
        check_limit("a namespace in a list in a namespace", "{% set ns = namespace(a=1) %}{% set ns.all = [ns] %}", false,
                    "a namespace holding a namespace is not supported", tally);
        // A filter or test given more positional arguments than it reads fails, as Jinja fails it, rather than drop them; join's second, Jinja's attribute, fails where Jinja would render other text.
        check_limit("upper given an argument", "{{ 'a'|upper(1) }}", false, "upper() takes at most 0 arguments", tally);
        check_limit("first given an argument", "{{ [1]|first(1) }}", false, "first() takes at most 0 arguments", tally);
        check_limit("eq given two arguments", "{{ [1, 2]|select('eq', 1, 2)|list }}", false, "eq() takes at most 1 arguments", tally);
        check_limit("odd given an argument", "{{ [1, 2]|select('odd', 1)|list }}", false, "odd() takes at most 0 arguments", tally);
        check_limit("join given an attribute", "{{ ['a', 'b']|join(', ', 'x') }}", false, "join's attribute argument is not supported", tally);
        check_limit("float given two arguments", "{{ '1'|float(0, 1) }}", false, "float() takes at most 1 arguments", tally);
        // Python's float reads digits and spaces of any script, so text beyond ASCII fails rather than read differently.
        check_limit("float of an Arabic-Indic digit", "{{ '\\u0661'|float }}", false, "float of text beyond ASCII is not supported", tally);
        check_limit("float of a no-break space", "{{ '1\\u00a0'|float }}", false, "float of text beyond ASCII is not supported", tally);
        // The tests Jinja names by operator, reached by string through the select filters.
        check_output("the operator-named tests",
                     "{{ [1, 2, 1, 3]|select('==', 1)|list }}{{ [1, 2, 3]|reject('<', 2)|list }}{{ [1, 2, 3]|select('>=', 2)|list }}"
                     "{{ [1, 2]|select('!=', 1)|list }}{{ [1, 2, 3]|select('<=', 2)|list }}{{ [1, 2, 3]|select('>', 2)|list }}",
                     "[1, 1][2, 3][2, 3][2][1, 2][3]", tally);
        // A reply the template opened inside <think>: the reasoning before the first </think> and the reply after it, the newlines around the reasoning and those opening the reply dropped, however the text arrives.
        check_reply_split("a reasoned reply", true, "Plan it.\n</think>\n\nHello!", "Plan it.", "Hello!", tally);
        check_reply_split("newlines around the reasoning", true, "\n\nline one\n\nline two\n\n</think>\n\nA\nB\n", "line one\n\nline two", "A\nB\n", tally);
        check_reply_split("a reply cut off while it reasons", true, "still thinking <\n", "still thinking <", "", tally);
        check_reply_split("a partial closing tag that is not one", true, "a </thin> b </think>c", "a </thin> b ", "c", tally);
        check_reply_split("a second </think> in the reply", true, "r</think>x</think>y", "r", "x</think>y", tally);
        check_reply_split("no reasoning", true, "</think>\n\nonly the reply", "", "only the reply", tally);
        // A reply that opens its own <think>, as Qwen3's do, splits the same way; one that does not is all content, byte for byte.
        check_reply_split("a reply that opens <think>", false, "<think>\nPlan it.\n</think>\n\nHello!", "Plan it.", "Hello!", tally);
        check_reply_split("<think> after newlines", false, "\n<think>x</think>y", "x", "y", tally);
        check_reply_split("a reply without <think>", false, "\nHello </think> <think>!", "", "\nHello </think> <think>!", tally);
        check_reply_split("a partial <think> that is not one", false, "<thin", "", "<thin", tally);
        check_reply_split("<think> not at the start", false, "a<think>b</think>c", "", "a<think>b</think>c", tally);
        // Segments: reasoning bodies are the reasoning and text bodies the content, a call segment stays whole for ToolCallSplit, and text outside a segment or in a head without a content tag is content as written.
        const chat::Segments* seg = &chat::tagged_segments();
        const std::string think = "<|message_model|><|content_thinking|>", say = "<|message_model|><|content_text|>", end = "<|end_message|>";
        const std::string call = "<|message_model|>get_weather<|content_invoke_tool_json|>{\"name\":\"get_weather\",\"args\":{\"city\":\"Paris\"}}" + end;
        check_reply_split("segments of reasoning and text", false, think + "Plan it.\n" + end + say + "Hello!\n" + end, "Plan it.\n", "Hello!\n", tally, seg);
        check_reply_split("a text segment alone", false, say + " a <think>b</think> " + end, "", " a <think>b</think> ", tally, seg);
        check_reply_split("two reasoning segments", false, think + "a" + end + think + "b" + end + say + "c" + end, "ab", "c", tally, seg);
        check_reply_split("text and a call segment", false, think + "r" + end + say + "Let me check." + end + call, "r", "Let me check." + call, tally, seg);
        check_reply_split("segments cut off while reasoning", true, think + "still <|end_mes", "still <|end_mes", "", tally, seg);
        check_reply_split("a head without a content tag", false, "<|message_model|>junk" + end + "x", "", "<|message_model|>junk" + end + "x", tally, seg);
        check_reply_split("text outside a segment", false, "plain <|message_mo", "", "plain <|message_mo", tally, seg);
        // Brackets: reasoning between its tag tokens wherever they stand, whole; a call's tokens pass on to ToolCallSplit and end open reasoning, and text spelled like a tag is text.
        const chat::Brackets& b = chat::bracket_tags();
        const std::string bcall = b.call + "f" + b.args + "{}";
        check_reply_split("bracket reasoning and text", false, b.think + "Plan it.\n" + b.think_end + "\nHello!", "Plan it.\n", "\nHello!", tally, nullptr, &b);
        check_reply_split("text without bracket tokens", true, "a [THINK]b[/THINK] </think>", "", "a [THINK]b[/THINK] </think>", tally, nullptr, &b);
        check_reply_split("bracket reasoning twice and a call", false, b.think + "a" + b.think_end + "t" + b.think + "b" + b.think_end + bcall, "ab", "t" + bcall, tally, nullptr, &b);
        check_reply_split("a call inside open bracket reasoning", false, b.think + "a" + bcall, "a", bcall, tally, nullptr, &b);
        check_reply_split("a think token inside a bracket call's arguments", false, b.call + "f" + b.args + "{\"a\": " + b.think + "1" + b.think_end + "}", "", b.call + "f" + b.args + "{\"a\": 1}", tally, nullptr, &b);
        check_reply_split("bracket reasoning cut off", false, b.think + "a [/THIN", "a [/THIN", "", tally, nullptr, &b);
        check_reply_split("bracket tokens out of place", false, b.think_end + b.think + "a" + b.think + b.args, "a[THINK][ARGS]", "[/THINK]", tally, nullptr, &b);
        {
            const std::string calls = "{{ '[TOOL_CALLS]' + name + '[ARGS]' }}", thinks = "{{ '[THINK]' + r + '[/THINK]' }}";
            const chat::ChatFormat both = chat::chat_format(thinks + calls, "", ""), only = chat::chat_format(thinks, "", ""), ids = chat::chat_format("{{ '[TOOL_CALLS]f[CALL_ID]i[ARGS]' }}", "", "");
            tally.cases += 2;
            if (both.tool_format != chat::ToolFormat::bracket || !both.brackets || both.opens_reasoning("<think>\n[THINK]")) tally.fail("a template writing bracket calls and reasoning");
            if (only.tool_format != chat::ToolFormat::none || !only.brackets || only.assistant("[THINK]a[/THINK][ARGS]").content != "[ARGS]") tally.fail("a template writing bracket reasoning alone");
            if (ids.tool_format != chat::ToolFormat::none || ids.brackets) tally.fail("a template writing call ids between a call's tags");
            const std::vector<std::pair<std::string, bool>> unsettled = { { "", true }, { b.think + "a", true }, { b.think + "a" + b.think_end, false }, { "a [THINK]", false }, { bcall, false } };
            for (const auto& [text, want] : unsettled) {
                ++tally.cases;
                if (both.reply_unsettled(false, text) != want) tally.fail("reply_unsettled of \"" + text + "\" under brackets");
            }
        }
        {
            // A segment template opens no reasoning in its prompt, and a reply being written settles only inside an open text segment.
            const chat::ChatFormat f = chat::chat_format("{{ '<|message_model|><|content_thinking|>' }}", "", "");
            const std::vector<std::pair<std::string, bool>> unsettled = { { "", true }, { think + "a", true }, { think + "a" + end, true }, { say + "a", false },
                                                                         { say + "a" + end, true }, { call.substr(0, 30), true }, { think + "a" + end + say, false } };
            ++tally.cases;
            if (!f.segments || f.tool_format != chat::ToolFormat::none || f.opens_reasoning("<think>\n")) tally.fail("a template writing segments without their call tag");
            for (const auto& [text, want] : unsettled) {
                ++tally.cases;
                if (f.reply_unsettled(false, text) != want) tally.fail("reply_unsettled of \"" + text + "\" under segments");
            }
        }
        // A prompt leaves the reply inside <think> when its last <think> is not closed.
        for (const auto& [prompt, open] : std::vector<std::pair<std::string, bool>>{
                 { "<|im_start|>assistant\n<think>\n", true }, { "<|im_start|>assistant\n<think>\n\n</think>\n\n", false },
                 { "<|im_start|>assistant\n", false }, { "<think>a</think><|im_start|>assistant\n<think>\n", true } }) {
            ++tally.cases;
            if (chat::opens_reasoning(prompt) != open) tally.fail("opens_reasoning of \"" + prompt + "\"");
        }
        std::cout << templates << " templates and " << features << " feature templates over " << tally.cases << " cases, "
                  << refused << " refusals, " << splits << " splits, " << goldens << " model chat goldens and " << encodings
                  << " encoding cases against the HF reference renderer and the models' own encoders: " << tally.failures << " failed\n";
        if (!templates && !features) throw std::runtime_error("no templates in the fixture");
        return tally.failures ? 1 : 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
