#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "core/json.hpp"
#include "core/utf8.hpp"
#include "format/gguf.hpp"
#include "inference/jinja.hpp"
#include "tokenizer/tokenizer.hpp"

// Chat formats: a GGUF file's `tokenizer.chat_template` rendered over a conversation through jinja.hpp, and the replies a model writes split into reasoning, text and tool calls (docs/src/inference-chat.md).
// A template outside the part of Jinja that docs/src/inference-jinja.md lists is refused when it is parsed, and only `chat` and `serve` raise the refusal.

namespace chat {

// A call an assistant turn makes, as a client sends it back: the function's name, its arguments as a JSON text or an object, and its id where one was given.
struct ToolCall {
    std::string id, name;
    jmini::Value arguments;
};

// A part of a message's content given as parts: an image, or a text.
struct ContentPart {
    bool image = false;
    std::string text;
};

// One turn of a conversation.
// `reasoning_content` is an assistant turn's reasoning, held apart from its reply as clients pass it, and absent when the turn has none.
struct Message {
    std::string role;
    std::string content;
    std::optional<std::string> reasoning_content;
    std::vector<ToolCall> tool_calls{};                     // an assistant turn's calls
    std::optional<std::string> tool_call_id{}, name{};      // the call a tool result answers, and a name the client gave the message
    std::vector<ContentPart> parts{};                       // the content as parts, which the template reads in place of `content` where any are given
};

// An assistant turn split as the Qwen templates split one: the reply after the last </think> without the newlines that open it, and the reasoning before the first </think>, after the last <think> there, trimmed likewise.
// A text without </think> is all reply; this is the one owner of the split, which ChatFormat::assistant applies where the template needs it, for chat's replies and the server's assistant messages alike.
inline Message assistant_turn(const std::string& text) {
    Message m{ "assistant", text, std::nullopt };
    const size_t first = text.find("</think>");
    if (first == std::string::npos) return m;
    std::string reasoning = text.substr(0, first);
    reasoning.erase(reasoning.find_last_not_of('\n') + 1);
    const size_t open = reasoning.rfind("<think>");
    if (open != std::string::npos) reasoning.erase(0, open + 7);
    reasoning.erase(0, std::min(reasoning.find_first_not_of('\n'), reasoning.size()));
    std::string reply = text.substr(text.rfind("</think>") + 8);
    reply.erase(0, std::min(reply.find_first_not_of('\n'), reply.size()));
    m.content = std::move(reply);
    m.reasoning_content = std::move(reasoning);
    return m;
}

// Whether a rendered prompt leaves the reply inside an open <think>, as the Qwen 3.5 templates open one after the assistant's header: its last <think> has no </think> after it.
inline bool opens_reasoning(const std::string& prompt) {
    const size_t open = prompt.rfind("<think>");
    return open != std::string::npos && prompt.find("</think>", open) == std::string::npos;
}

// The length of the longest end of `s` that begins `tag`, shorter than `tag`: what a split holds back until the next piece shows whether a tag starts there.
inline size_t partial_tag(const std::string& s, const std::string& tag) {
    for (size_t k = std::min(s.size(), tag.size() - 1); k > 0; --k)
        if (s.compare(s.size() - k, k, tag, 0, k) == 0) return k;
    return 0;
}

// A reply written as tagged segments, each `open`, a name the model may give, a content tag and a body up to `close`: the tag `reasoning` for reasoning, `text` for text and `call` for a tool call (docs/src/inference-chat.md).
struct Segments {
    std::string open, close, reasoning, text, call;
};
// The segment grammar a template writes where it writes its open and reasoning tags (chat_format); Inkling-2's, whose model writes its whole reply this way after no generation prompt.
inline const Segments& tagged_segments() {
    static const Segments s{ "<|message_model|>", "<|end_message|>", "<|content_thinking|>", "<|content_text|>", "<|content_invoke_tool_json|>" };
    return s;
}

// The byte ChatFormat::tag has written before the text of a reply's tag token; UTF-8 has no such byte, so text merely spelled like a tag carries none.
inline constexpr char kTagToken = '\xff';

// The tags, tokens of their own, that set off a reply's reasoning, between `think` and `think_end`, and a call, as `call`, its name, `args` and its arguments (docs/src/inference-chat.md).
struct Brackets {
    std::string think, think_end, call, args;
    std::array<const std::string*, 4> all() const { return { &think, &think_end, &call, &args }; }
};
inline const Brackets& bracket_tags() {
    static const std::string token(1, kTagToken);
    static const Brackets b{ token + "[THINK]", token + "[/THINK]", token + "[TOOL_CALLS]", token + "[ARGS]" };
    return b;
}

// A reply split into reasoning and content as it arrives in pieces: the reasoning is the text inside <think> up to the first </think>, the content the rest, newlines around the reasoning dropped as assistant_turn drops them.
// The <think> is open from the start when the template opened it (`opened`, see opens_reasoning) or when the reply begins with it, any other reply all content; `segments` or `brackets` split it by their tags instead.
class ReplySplit {
public:
    struct Parts {
        std::string reasoning, content;
    };
    ReplySplit(bool opened, const Segments* segments, const Brackets* brackets = nullptr)
        : segments_(segments), brackets_(brackets), state_(segments || brackets ? State::between : opened ? State::reasoning : State::start) {}

    Parts feed(const std::string& piece) {
        Parts out;
        if (segments_) segment(out, piece, false);
        else if (brackets_) bracket(out, piece, false);
        else take(out, piece);
        return out;
    }
    Parts finish() {
        Parts out;
        if (segments_ || brackets_) {
            segments_ ? segment(out, std::string(), true) : bracket(out, std::string(), true);
            return out;
        }
        if (state_ == State::start) out.content += held_;
        if (state_ == State::reasoning) reason(out, held_, true);
        held_.clear();
        return out;
    }
    // Whether the reply has reasoning: the template opened it, the reply opened it itself, or it wrote reasoning in its segments or brackets.
    bool reasoned() const { return segments_ || brackets_ ? tag_reasoned_ : state_ == State::reasoning || state_ == State::reply; }

private:
    enum class State { start, reasoning, reply, plain, between, head, call };
    const Segments* segments_;
    const Brackets* brackets_;
    State state_;
    std::string held_;
    bool reasoning_started_ = false, reply_started_ = false, tag_reasoned_ = false, called_ = false;

    // Segments: `between` outside one, `head` after its open tag until its content tag, then `reasoning`, `reply` or `call` up to its close.
    void segment(Parts& out, const std::string& piece, bool last) {
        const Segments& s = *segments_;
        held_ += piece;
        for (;;) {
            if (state_ == State::between) {
                const size_t at = held_.find(s.open);
                const size_t cut = at != std::string::npos ? at : last ? held_.size() : held_.size() - partial_tag(held_, s.open);
                out.content += held_.substr(0, cut);
                held_.erase(0, at != std::string::npos ? at + s.open.size() : cut);
                if (at == std::string::npos) return;
                state_ = State::head;
                continue;
            }
            if (state_ == State::head) {
                size_t at = std::string::npos;
                const std::string* tag = nullptr;
                for (const std::string* t : { &s.reasoning, &s.text, &s.call })
                    if (const size_t p = held_.find(*t); p < at) { at = p; tag = t; }
                const size_t close = held_.find(s.close);
                if (!tag || close < at) {
                    if (!last && close == std::string::npos) return;
                    // A head that ends without a content tag is text, as the model wrote it.
                    out.content += s.open;
                    state_ = State::between;
                    continue;
                }
                if (tag == &s.call) out.content += s.open + held_.substr(0, at + tag->size());
                tag_reasoned_ |= tag == &s.reasoning;
                state_ = tag == &s.reasoning ? State::reasoning : tag == &s.text ? State::reply : State::call;
                held_.erase(0, at + tag->size());
                continue;
            }
            const size_t at = held_.find(s.close);
            const size_t cut = at != std::string::npos ? at : last ? held_.size() : held_.size() - partial_tag(held_, s.close);
            (state_ == State::reasoning ? out.reasoning : out.content) += held_.substr(0, cut);
            if (state_ == State::call && at != std::string::npos) out.content += s.close;
            held_.erase(0, at != std::string::npos ? at + s.close.size() : cut);
            if (at == std::string::npos) return;
            state_ = State::between;
        }
    }

    // Brackets: `reasoning` from a think token to its closing one or a call's, `between` elsewhere, where a call's tokens stay for ToolCallSplit; a tag token out of place is its text.
    // From the first call on a think token is dropped, as the publisher's reader has it, so one inside a call's arguments does not cut them.
    void bracket(Parts& out, const std::string& piece, bool last) {
        held_ += piece;
        for (;;) {
            const size_t at = std::min(held_.find(kTagToken), held_.size());
            (state_ == State::reasoning ? out.reasoning : out.content) += held_.substr(0, at);
            held_.erase(0, at);
            if (held_.empty()) return;
            const std::string* tag = nullptr;
            for (const std::string* t : brackets_->all()) {
                if (!last && held_.size() < t->size() && t->compare(0, held_.size(), held_) == 0) return;
                if (held_.compare(0, t->size(), *t) == 0) tag = t;
            }
            if (tag == &brackets_->call || (tag == &brackets_->args && state_ == State::between)) {
                out.content += *tag;
                held_.erase(0, tag->size());
                state_ = State::between;
                called_ |= tag == &brackets_->call;
            } else if (called_ && (tag == &brackets_->think || tag == &brackets_->think_end)) {
                held_.erase(0, tag->size());
            } else if (tag == (state_ == State::reasoning ? &brackets_->think_end : &brackets_->think)) {
                held_.erase(0, tag->size());
                state_ = state_ == State::reasoning ? State::between : State::reasoning;
                tag_reasoned_ = true;
            } else {
                held_.erase(0, 1);
            }
        }
    }

    void take(Parts& out, const std::string& piece) {
        switch (state_) {
        case State::plain:
            out.content += piece;
            return;
        case State::reply:
            reply(out, piece);
            return;
        case State::start: {
            held_ += piece;
            static const std::string open = "<think>";
            const size_t lead = std::min(held_.find_first_not_of('\n'), held_.size());
            const size_t n = held_.size() - lead;
            if (n < open.size() && held_.compare(lead, n, open, 0, n) == 0) return;
            if (held_.compare(lead, open.size(), open) == 0) {
                const std::string rest = held_.substr(lead + open.size());
                held_.clear();
                state_ = State::reasoning;
                take(out, rest);
            } else {
                out.content += held_;
                held_.clear();
                state_ = State::plain;
            }
            return;
        }
        case State::reasoning: {
            held_ += piece;
            static const std::string close = "</think>";
            const size_t end = held_.find(close);
            if (end != std::string::npos) {
                reason(out, held_.substr(0, end), true);
                const std::string rest = held_.substr(end + close.size());
                held_.clear();
                state_ = State::reply;
                reply(out, rest);
                return;
            }
            size_t cut = held_.size() - partial_tag(held_, close);
            while (cut > 0 && held_[cut - 1] == '\n') --cut;
            reason(out, held_.substr(0, cut), false);
            held_.erase(0, cut);
            return;
        }
        default:  // the states segment() and bracket() alone reach
            return;
        }
    }
    void reason(Parts& out, std::string s, bool last) {
        if (!reasoning_started_) {
            s.erase(0, std::min(s.find_first_not_of('\n'), s.size()));
            reasoning_started_ = !s.empty();
        }
        if (last) s.erase(s.find_last_not_of('\n') + 1);
        out.reasoning += s;
    }
    void reply(Parts& out, std::string s) {
        if (!reply_started_) {
            s.erase(0, std::min(s.find_first_not_of('\n'), s.size()));
            reply_started_ = !s.empty();
        }
        out.content += s;
    }
};

// The tool-call format a chat template writes, read from its text: JSON or a function in <tool_call>, a call segment (Segments), a DSML calls block (Dsml), a bracket call (Brackets), or none (docs/SERVER.md, Tool calls).
enum class ToolFormat { none, json, xml, segment, dsml, bracket };

// DeepSeek-V4.1's DSML tags, each "<" or "</" with the marker U+FF5C DSML U+FF5C and a spaced name, as its encoding.py writes them: one calls block holding an invoke per call and a parameter per argument.
struct Dsml {
    std::string calls, calls_end, invoke, invoke_end, param, param_end;
};
inline const Dsml& dsml_tags() {
    static const std::string m = "\xef\xbd\x9c" "DSML" "\xef\xbd\x9c";
    static const Dsml d{ "<" + m + " calls>", "</" + m + " calls>", "<" + m + " invoke name=\"", "</" + m + " invoke>", "<" + m + " parameter name=\"", "</" + m + " parameter>" };
    return d;
}

// How a parameter's value in the function format is written: as a string; as JSON where it is JSON; as JSON where it is a JSON object or array, else as a string (docs/SERVER.md, Tool calls).
enum class ToolValue { text, json, structured };

// For each tool by name, how each parameter its schema declares is written; a tool or a parameter the request does not declare is `structured`.
using ToolTypes = std::map<std::string, std::map<std::string, ToolValue>>;

// The schema a `$ref` names in the parameters' $defs or definitions, or none.
inline const jmini::Value* schema_ref(const jmini::Value& schema, const jmini::Value& parameters) {
    const jmini::Value* ref = schema.get("$ref");
    if (!ref || !ref->isString()) return nullptr;
    for (const char* at : {"$defs", "definitions"}) {
        const std::string prefix = std::string("#/") + at + "/";
        const jmini::Value* defs = parameters.get(at);
        if (defs && ref->str.compare(0, prefix.size(), prefix) == 0)
            if (const jmini::Value* target = defs->get(ref->str.substr(prefix.size()))) return target;
    }
    return nullptr;
}

// The JSON types a schema admits, through its type, enum, const, anyOf, oneOf, allOf, a reference into the parameters' $defs or definitions, properties and items; none where it names none.
inline void schema_types(const jmini::Value& schema, const jmini::Value& parameters, std::set<std::string>& out, int depth = 0) {
    if (!schema.isObject() || depth > 32) return;
    using T = jmini::Value::T;
    static_assert((int)T::Null == 0 && (int)T::Bool == 1 && (int)T::Number == 2 && (int)T::String == 3 && (int)T::Array == 4 && (int)T::Object == 5, "kinds follows jmini's value order");
    static const char* const kinds[] = {"null", "boolean", "number", "string", "array", "object"};
    if (const jmini::Value* type = schema.get("type")) {
        if (type->isString()) out.insert(type->str);
        if (type->isArray())
            for (const jmini::Value& t : type->arr)
                if (t.isString()) out.insert(t.str);
        return;
    }
    if (const jmini::Value* c = schema.get("const")) { out.insert(kinds[(int)c->t]); return; }
    if (const jmini::Value* e = schema.get("enum"); e && e->isArray() && !e->arr.empty()) {
        for (const jmini::Value& v : e->arr) out.insert(kinds[(int)v.t]);
        return;
    }
    for (const char* key : {"anyOf", "oneOf", "allOf"})
        if (const jmini::Value* list = schema.get(key); list && list->isArray())
            for (const jmini::Value& s : list->arr) schema_types(s, parameters, out, depth + 1);
    if (const jmini::Value* target = schema_ref(schema, parameters)) schema_types(*target, parameters, out, depth + 1);
    if (out.empty() && schema.get("properties")) out.insert("object");
    if (out.empty() && schema.get("items")) out.insert("array");
}

// How each parameter a tool's `parameters` schema declares is written: text where it admits only strings (and null), JSON where it admits no string, and structured where it admits strings and another type or names no type.
// Parameters given as a reference into their own $defs are read through it, and every reference resolves against the same root.
inline std::map<std::string, ToolValue> tool_params(const jmini::Value& parameters) {
    std::map<std::string, ToolValue> out;
    const jmini::Value* object = &parameters;
    for (int depth = 0; depth < 32 && !object->get("properties"); ++depth) {
        const jmini::Value* target = schema_ref(*object, parameters);
        if (!target) break;
        object = target;
    }
    const jmini::Value* properties = object->get("properties");
    if (!properties || !properties->isObject()) return out;
    for (const auto& [key, schema] : properties->obj) {
        std::set<std::string> types;
        schema_types(schema, parameters, types);
        types.erase("null");
        ToolValue v = ToolValue::structured;
        if (types.size() == 1 && types.count("string")) v = ToolValue::text;
        else if (!types.empty() && !types.count("string")) v = ToolValue::json;
        out[key] = v;
    }
    return out;
}

// A piece of a reply's tool call: its index among the reply's calls, the function's name on the call's first piece, and the next part of its arguments.
struct ToolCallDelta {
    size_t index = 0;
    std::string name, arguments;
};

// A reply's content split into its text and its tool calls as it arrives in pieces, in the template's format, after ReplySplit (docs/SERVER.md, Tool calls).
// A block is a call once its opening parses, its arguments the model's text in the JSON formats (a call segment's under "args") and built from its parameters in the function format; an opening that never parses stays content.
class ToolCallSplit {
public:
    struct Parts {
        std::string content;
        std::vector<ToolCallDelta> calls;
    };
    // With `single`, one call a reply (parallel_tool_calls false): the reply ends at the first call's close, and nothing after it is read.
    ToolCallSplit(ToolFormat format, ToolTypes typed, bool single)
        : format_(format), typed_(std::move(typed)), single_(single),
          open_tag_(format == ToolFormat::segment ? tagged_segments().open : format == ToolFormat::dsml ? dsml_tags().calls : format == ToolFormat::bracket ? bracket_tags().call : "<tool_call>"),
          close_tag_(format == ToolFormat::segment ? tagged_segments().close : format == ToolFormat::dsml ? dsml_tags().calls_end : format == ToolFormat::bracket ? bracket_tags().call : "</tool_call>") {}

    Parts feed(const std::string& piece) {
        Parts out;
        buf_ += piece;
        step(out, false);
        return out;
    }
    // The rest, where the reply ended: an opening that never parsed is content, and a call cut short ends with the arguments it has.
    Parts finish() {
        Parts out;
        step(out, true);
        return out;
    }
    size_t calls() const { return calls_; }
    // Whether the text so far ends inside a call.
    bool open() const { return state_ != State::text && state_ != State::done; }
    // Whether the reply has ended at its one call's close.
    bool done() const { return state_ == State::done; }

private:
    enum class State { text, head, json_args, xml_params, xml_close, dsml_calls, dsml_params, bracket_args, done };
    ToolFormat format_;
    ToolTypes typed_;
    bool single_;
    const std::string open_tag_, close_tag_;
    State state_ = State::text;
    std::string buf_, space_, name_;
    size_t calls_ = 0, params_ = 0;
    bool after_call_ = false;
    // Where a bracket call's arguments stand in their JSON: the objects and arrays open, and whether inside a string and after its backslash.
    size_t depth_ = 0;
    bool quoted_ = false, escaped_ = false;

    static bool space(char c) { return c == ' ' || c == '\n' || c == '\r' || c == '\t'; }
    static bool starts(const std::string& s, const std::string& with) { return s.compare(0, with.size(), with) == 0; }
    static void trim_end(std::string& s) {
        while (!s.empty() && space(s.back())) s.pop_back();
    }

    void text(Parts& out, std::string s) {
        if (after_call_) {
            size_t i = 0;
            while (i < s.size() && space(s[i])) ++i;
            s.erase(0, i);
            after_call_ = s.empty();
        }
        if (format_ == ToolFormat::bracket) s.erase(std::remove(s.begin(), s.end(), kTagToken), s.end());
        out.content += s;
    }
    void arguments(Parts& out, const std::string& s) {
        if (s.empty()) return;
        if (!out.calls.empty() && out.calls.back().index == calls_ - 1) out.calls.back().arguments += s;
        else out.calls.push_back({calls_ - 1, std::string(), s});
    }
    void start(Parts& out, std::string name) {
        name_ = name;
        out.calls.push_back({calls_++, std::move(name), std::string()});
        space_.clear();
        params_ = 0;
        depth_ = 0;
        quoted_ = escaped_ = false;
    }
    void end() {
        state_ = single_ ? State::done : State::text;
        after_call_ = true;
    }
    // An opening that does not parse: the text it took, and the whitespace before it, go back to the content.
    void refuse(Parts& out) {
        text(out, space_ + open_tag_);
        space_.clear();
        state_ = State::text;
    }
    // 1 where `s` opens a JSON call whose arguments are under `key`, with its name and the bytes the opening took, 0 where it may still, -1 where it cannot.
    static int json_head(const std::string& s, const std::string& key, std::string& name, size_t& used) {
        size_t i = 0;
        const auto ws = [&] { while (i < s.size() && space(s[i])) ++i; return i < s.size(); };
        const auto literal = [&](const std::string& l) {
            if (!ws()) return 0;
            const size_t n = std::min(l.size(), s.size() - i);
            if (s.compare(i, n, l, 0, n) != 0) return -1;
            if (n < l.size()) return 0;
            i += n;
            return 1;
        };
        int r;
        if ((r = literal("{")) < 1 || (r = literal("\"name\"")) < 1 || (r = literal(":")) < 1) return r;
        if (!ws()) return 0;
        if (s[i] != '"') return -1;
        size_t j = i + 1;
        while (j < s.size() && s[j] != '"') j += s[j] == '\\' ? 2 : 1;
        if (j >= s.size()) return 0;
        try {
            const jmini::Value v = jmini::parse(s.substr(i, j + 1 - i));
            if (!v.isString() || v.str.empty()) return -1;
            name = v.str;
        } catch (const std::runtime_error&) {
            return -1;
        }
        i = j + 1;
        if ((r = literal(",")) < 1 || (r = literal(key)) < 1 || (r = literal(":")) < 1) return r;
        if (!ws()) return 0;
        used = i;
        return 1;
    }
    // 1 where `s` begins with a DSML invoke's opening, with its name and the bytes it took, 0 where it may still, -1 where it cannot.
    static int dsml_invoke(const std::string& s, std::string& name, size_t& used) {
        const std::string& tag = dsml_tags().invoke;
        const size_t n = std::min(tag.size(), s.size());
        if (s.compare(0, n, tag, 0, n) != 0) return -1;
        if (n < tag.size()) return 0;
        const size_t quote = s.find_first_of("\"<\n", n);
        if (quote == std::string::npos) return 0;
        if (s[quote] != '"' || quote == n) return -1;
        if (quote + 1 == s.size()) return 0;
        if (s[quote + 1] != '>') return -1;
        name = s.substr(n, quote - n);
        used = quote + 2;
        return 1;
    }
    // Takes the next byte of a bracket call's arguments; returns whether it closes the object or array they are.
    bool closes(char c) {
        if (quoted_) {
            if (escaped_) escaped_ = false;
            else if (c == '\\') escaped_ = true;
            else quoted_ = c != '"';
            return false;
        }
        if (c == '"') quoted_ = true;
        if (c == '{' || c == '[') ++depth_;
        return (c == '}' || c == ']') && depth_ > 0 && --depth_ == 0;
    }
    // A parameter's value as JSON, as its ToolValue gives it.
    std::string value(const std::string& key, const std::string& v) const {
        ToolValue kind = ToolValue::structured;
        if (const auto tool = typed_.find(name_); tool != typed_.end())
            if (const auto param = tool->second.find(key); param != tool->second.end()) kind = param->second;
        return as_json(kind, v);
    }
    static std::string as_json(ToolValue kind, const std::string& v) {
        if (kind != ToolValue::text) {
            size_t b = 0, e = v.size();
            while (b < e && space(v[b])) ++b;
            while (e > b && space(v[e - 1])) --e;
            const std::string trimmed = v.substr(b, e - b);
            try {
                const jmini::Value parsed = jmini::parse(trimmed);
                if (kind == ToolValue::json || parsed.isObject() || parsed.isArray()) return trimmed;
            } catch (const std::runtime_error&) {
            }
        }
        return jmini::quote(v);
    }

    void step(Parts& out, bool last) {
        const std::string &open_tag = open_tag_, &close_tag = close_tag_;
        static const std::string fn = "<function=", param = "<parameter=", param_end = "</parameter>", fn_end = "</function>";
        for (;;) {
            if (state_ == State::done) {
                buf_.clear();
                return;
            }
            if (state_ == State::text) {
                const size_t at = buf_.find(open_tag);
                if (at != std::string::npos) {
                    std::string before = buf_.substr(0, at);
                    const size_t kept = before.size();
                    if (format_ != ToolFormat::bracket) trim_end(before);
                    space_ = buf_.substr(before.size(), kept - before.size());
                    text(out, before);
                    buf_.erase(0, at + open_tag.size());
                    state_ = State::head;
                    continue;
                }
                size_t cut = last ? buf_.size() : buf_.size() - partial_tag(buf_, open_tag);
                if (!last && format_ != ToolFormat::bracket)
                    while (cut > 0 && space(buf_[cut - 1])) --cut;
                text(out, buf_.substr(0, cut));
                buf_.erase(0, cut);
                return;
            }
            if (state_ == State::head) {
                int r = -1;
                size_t used = 0;
                std::string name;
                if (format_ == ToolFormat::json) {
                    r = json_head(buf_, "\"arguments\"", name, used);
                } else if (format_ == ToolFormat::segment) {
                    // The name the model gives runs to the call tag, the first '<' after the open tag.
                    const std::string& tag = tagged_segments().call;
                    const size_t lt = buf_.find('<');
                    const size_t n = lt == std::string::npos ? 0 : std::min(tag.size(), buf_.size() - lt);
                    if (lt == std::string::npos) r = 0;
                    else if (buf_.compare(lt, n, tag, 0, n) != 0) r = -1;
                    else if (n < tag.size()) r = 0;
                    else if ((r = json_head(buf_.substr(lt + n), "\"args\"", name, used)) == 1) used += lt + n;
                } else if (format_ == ToolFormat::bracket) {
                    // The name runs to the arguments' token, the first tag after the call's.
                    const std::string& tag = bracket_tags().args;
                    const size_t at = buf_.find(kTagToken);
                    const size_t n = at == std::string::npos ? 0 : std::min(tag.size(), buf_.size() - at);
                    if (n == 0) r = 0;
                    else if (buf_.compare(at, n, tag, 0, n) == 0) r = n < tag.size() ? 0 : 1;
                    if (r == 1) {
                        size_t b = 0;
                        while (b < at && space(buf_[b])) ++b;
                        name = buf_.substr(b, at - b);
                        trim_end(name);
                        used = at + n;
                        if (name.empty()) r = -1;
                    }
                } else if (format_ == ToolFormat::dsml) {
                    size_t i = 0;
                    while (i < buf_.size() && space(buf_[i])) ++i;
                    if (i == buf_.size()) r = 0;
                    else if ((r = dsml_invoke(buf_.substr(i), name, used)) == 1) used += i;
                } else {
                    size_t i = 0;
                    while (i < buf_.size() && space(buf_[i])) ++i;
                    const size_t n = std::min(fn.size(), buf_.size() - i);
                    if (i == buf_.size()) r = 0;
                    else if (buf_.compare(i, n, fn, 0, n) != 0) r = -1;
                    else if (n < fn.size()) r = 0;
                    else {
                        const size_t close = buf_.find_first_of(">\n<", i + fn.size());
                        if (close == std::string::npos) r = 0;
                        else if (buf_[close] != '>' || close == i + fn.size()) r = -1;
                        else { name = buf_.substr(i + fn.size(), close - i - fn.size()); used = close + 1; r = 1; }
                    }
                }
                if (r == 0 && (last || buf_.find(close_tag) != std::string::npos)) r = -1;
                if (r < 0) { refuse(out); continue; }
                if (r == 0) return;
                start(out, name);
                buf_.erase(0, used);
                state_ = format_ == ToolFormat::xml ? State::xml_params : format_ == ToolFormat::dsml ? State::dsml_params : format_ == ToolFormat::bracket ? State::bracket_args : State::json_args;
                continue;
            }
            if (state_ == State::dsml_calls || state_ == State::dsml_params) {
                const Dsml& d = dsml_tags();
                size_t i = 0;
                while (i < buf_.size() && space(buf_[i])) ++i;
                buf_.erase(0, i);
                const bool params = state_ == State::dsml_params;
                const auto close_object = [&] { if (params) arguments(out, params_ ? "}" : "{}"); };
                const auto begins = [&](const std::string& tag) { return buf_.size() < tag.size() && tag.compare(0, buf_.size(), buf_) == 0; };
                if (starts(buf_, close_tag)) { close_object(); buf_.erase(0, close_tag.size()); end(); continue; }
                if (params && starts(buf_, d.invoke_end)) {
                    close_object();
                    buf_.erase(0, d.invoke_end.size());
                    if (single_) end();
                    else state_ = State::dsml_calls;
                    continue;
                }
                if (params && starts(buf_, d.param)) {
                    // A value runs to the parameter's closing tag: a string where the model marks it string="true", else JSON where its text is JSON.
                    const size_t quote = buf_.find('"', d.param.size()), gt = quote == std::string::npos ? quote : buf_.find('>', quote);
                    const size_t stop = gt == std::string::npos ? gt : buf_.find(d.param_end, gt);
                    if (stop == std::string::npos) {
                        if (!last) return;
                        close_object();
                        buf_.clear();
                        end();
                        continue;
                    }
                    const std::string key = buf_.substr(d.param.size(), quote - d.param.size()), v = buf_.substr(gt + 1, stop - gt - 1);
                    const bool text = buf_.compare(quote, gt - quote, "\" string=\"true\"") == 0;
                    arguments(out, (params_++ ? ", " : "{") + jmini::quote(key) + ": " + as_json(text ? ToolValue::text : ToolValue::json, v));
                    buf_.erase(0, stop + d.param_end.size());
                    continue;
                }
                if (!params) {
                    std::string name;
                    size_t used = 0;
                    const int r = buf_.empty() ? 0 : dsml_invoke(buf_, name, used);
                    if (r == 1) { start(out, name); buf_.erase(0, used); state_ = State::dsml_params; continue; }
                    if (r == 0) {
                        if (!last) return;
                        buf_.clear();
                        end();
                        continue;
                    }
                }
                if (buf_.empty() || begins(close_tag) || (params && (begins(d.param) || begins(d.invoke_end)))) {
                    if (!last) return;
                    close_object();
                    buf_.clear();
                    end();
                    continue;
                }
                // Text the format has no place for inside the block is passed over, up to the next tag.
                const size_t next = buf_.find('<', 1);
                buf_.erase(0, next == std::string::npos ? buf_.size() : next);
                continue;
            }
            if (state_ == State::bracket_args) {
                // The arguments end where their object closes or the next call begins.
                size_t n = 0;
                bool closed = false;
                while (n < buf_.size() && buf_[n] != kTagToken && !closed) closed = closes(buf_[n++]);
                arguments(out, buf_.substr(0, n));
                buf_.erase(0, n);
                if (closed || starts(buf_, close_tag) || (last && buf_.empty())) { end(); continue; }
                if (!last && close_tag.compare(0, buf_.size(), buf_) == 0) return;
                buf_.erase(0, 1);
                continue;
            }
            if (state_ == State::json_args) {
                const size_t at = buf_.find(close_tag);
                if (at != std::string::npos || last) {
                    std::string args = buf_.substr(0, at == std::string::npos ? buf_.size() : at);
                    trim_end(args);
                    if (!args.empty() && args.back() == '}') args.pop_back();
                    trim_end(args);
                    arguments(out, args);
                    buf_.erase(0, at == std::string::npos ? buf_.size() : at + close_tag.size());
                    end();
                    continue;
                }
                size_t cut = buf_.size() - partial_tag(buf_, close_tag);
                while (cut > 0 && space(buf_[cut - 1])) --cut;
                if (cut > 0 && buf_[cut - 1] == '}') {
                    --cut;
                    while (cut > 0 && space(buf_[cut - 1])) --cut;
                }
                arguments(out, buf_.substr(0, cut));
                buf_.erase(0, cut);
                return;
            }
            if (state_ == State::xml_params) {
                size_t i = 0;
                while (i < buf_.size() && space(buf_[i])) ++i;
                buf_.erase(0, i);
                const auto close_object = [&] { arguments(out, params_ ? "}" : "{}"); };
                if (starts(buf_, param)) {
                    const size_t gt = buf_.find('>', param.size()), stop = gt == std::string::npos ? std::string::npos : buf_.find(param_end, gt);
                    if (stop == std::string::npos) {
                        if (!last) return;
                        close_object();
                        buf_.clear();
                        end();
                        continue;
                    }
                    const std::string key = buf_.substr(param.size(), gt - param.size());
                    std::string v = buf_.substr(gt + 1, stop - gt - 1);
                    if (!v.empty() && v.front() == '\n') v.erase(0, 1);
                    if (!v.empty() && v.back() == '\n') v.pop_back();
                    arguments(out, (params_++ ? ", " : "{") + jmini::quote(key) + ": " + value(key, v));
                    buf_.erase(0, stop + param_end.size());
                    continue;
                }
                if (starts(buf_, fn_end)) { close_object(); buf_.erase(0, fn_end.size()); state_ = State::xml_close; continue; }
                if (starts(buf_, close_tag)) { close_object(); buf_.erase(0, close_tag.size()); end(); continue; }
                const bool partial_tag = !buf_.empty() && (param.compare(0, buf_.size(), buf_) == 0 || fn_end.compare(0, buf_.size(), buf_) == 0 ||
                                                           close_tag.compare(0, buf_.size(), buf_) == 0);
                if (buf_.empty() || partial_tag) {
                    if (!last) return;
                    close_object();
                    buf_.clear();
                    end();
                    continue;
                }
                // Text the format has no place for inside a call is passed over, up to the next tag.
                const size_t next = buf_.find('<', 1);
                buf_.erase(0, next == std::string::npos ? buf_.size() : next);
                continue;
            }
            // xml_close: the call's closing tag after its function's.
            size_t i = 0;
            while (i < buf_.size() && space(buf_[i])) ++i;
            if (starts(buf_.substr(i), close_tag)) { buf_.erase(0, i + close_tag.size()); end(); continue; }
            if (!last && (i == buf_.size() || close_tag.compare(0, buf_.size() - i, buf_, i, buf_.size() - i) == 0)) return;
            end();
            if (last && i == buf_.size()) { buf_.clear(); return; }
        }
    }
};

// A reply's calls, gathered from their pieces into the calls as a client sends them back: the name from a call's first piece, its arguments as JSON text.
inline void gather_calls(std::vector<ToolCall>& calls, const std::vector<ToolCallDelta>& pieces) {
    for (const ToolCallDelta& d : pieces) {
        if (d.index >= calls.size()) {
            calls.resize(d.index + 1);
            calls[d.index].arguments.t = jmini::Value::T::String;
        }
        if (!d.name.empty()) calls[d.index].name = d.name;
        calls[d.index].arguments.str += d.arguments;
    }
}

// A template variable a request sets beside the conversation, as `enable_thinking` switches the Qwen templates' reasoning.
using TemplateVar = std::pair<std::string, jj::Value>;

// A JSON value as the template reads it, as Python's json module reads it: a number written whole is an int and any other a float, and an object keeps its keys in order, a repeated key's last value in its first place.
// A whole number of 2^53 or more, which a double may not hold exactly as Python's int does, is refused.
inline jj::Value template_value(const jmini::Value& v) {
    using jj::Value;
    switch (v.t) {
        case jmini::Value::T::Null: return Value::none();
        case jmini::Value::T::Bool: return Value::boolean(v.b);
        case jmini::Value::T::Number:
            if (!v.whole) return Value::number(v.num);
            if (std::fabs(v.num) >= 9007199254740992.0) throw TemplateError("a whole number of 2^53 or more cannot be given to the template exactly");
            return Value::integer((int64_t)v.num);
        case jmini::Value::T::String: return Value::str(v.str);
        case jmini::Value::T::Array: {
            std::vector<Value> items;
            for (const auto& x : v.arr) items.push_back(template_value(x));
            return Value::list(std::move(items));
        }
        case jmini::Value::T::Object: {
            auto o = std::make_shared<jj::Object>();
            for (const auto& kv : v.obj) o->set(kv.first, template_value(kv.second));
            return Value::dict(o);
        }
    }
    return Value::none();
}

// A call's arguments as the template reads them: a text that holds a JSON object as that object, since the newer Qwen templates take only a mapping, any other text as itself, and an object as it is.
inline jj::Value arguments_value(const jmini::Value& arguments) {
    if (!arguments.isString()) return template_value(arguments);
    jmini::Value parsed;
    try { parsed = jmini::parse(arguments.str); }
    catch (const std::runtime_error&) { return jj::Value::str(arguments.str); }
    return parsed.isObject() ? template_value(parsed) : jj::Value::str(arguments.str);
}

// How a model whose template reads a message's content as text alone takes a message given as parts: its texts joined by `join`, an image as `image` (ModelPlan::parts_join).
struct FlatParts {
    std::string join, image;
};

// The two noncharacters a marked render puts around each control text of a request string (LiteralText), which no request string may hold.
inline constexpr char kLiteralOpen[] = "\xef\xb7\x90", kLiteralClose[] = "\xef\xb7\x91";

// How a model whose reference reads the control-token text of a request as plain text takes it (ModelPlan::literal_text): every such text but the `kept` ones of the assistant's own text.
// Its texts are those of `controls`, the tokenizer's specials, matched longest first as the tokenizer matches them.
struct LiteralText {
    bpe::Specials controls;
    std::vector<std::string> kept;

    // `s` with each control text in it between the markers, a kept one left bare where `keep`; a string holding a marker is refused.
    std::string mark(const std::string& s, bool keep) const {
        if (s.find(kLiteralOpen) != std::string::npos || s.find(kLiteralClose) != std::string::npos)
            throw TemplateError("a request's text holds U+FDD0 or U+FDD1, which this model's prompt reserves");
        std::string out;
        for (size_t i = 0; i < s.size();) {
            const bpe::SpecialToken* sp = controls.longest(s, i, s.size());
            if (!sp) { out += s[i++]; continue; }
            const bool bare = keep && std::find(kept.begin(), kept.end(), sp->text) != kept.end();
            out += bare ? sp->text : kLiteralOpen + sp->text + kLiteralClose;
            i += sp->text.size();
        }
        return out;
    }
    // `v` with every string in it marked, a dict's keys among them.
    jj::Value mark(const jj::Value& v, bool keep) const {
        using jj::Value;
        if (v.k == Value::STR) return Value::str(mark(v.s, keep));
        if (v.sequence()) {
            std::vector<Value> items;
            for (const Value& x : *v.seq) items.push_back(mark(x, keep));
            return Value::list(std::move(items), v.k == Value::TUPLE);
        }
        if (v.k != Value::DICT) return v;
        auto o = std::make_shared<jj::Object>();
        for (const auto& kv : v.obj->items) o->set(mark(kv.first, keep), mark(kv.second, keep));
        return Value::dict(o);
    }
};

// A rendered prompt and the byte ranges of it that its tokenizer reads as plain text (Tokenizer::encode), none but under LiteralText.
struct Prompt {
    std::string text;
    std::vector<std::pair<size_t, size_t>> literal;
};

// The variables a chat render reads, as the reference renderer passes them for a conversation without tools or documents, then `vars`; parts with no image are the content's text, and with `flat` every message's parts are one text.
// With `literal` every string a request gives is marked (LiteralText::mark), the assistant's content, reasoning and call arguments keeping its kept texts.
inline jj::Value context(const std::vector<Message>& messages, bool add_generation_prompt,
                         const std::string& bos_token, const std::string& eos_token, const std::vector<TemplateVar>& vars = {},
                         const std::optional<FlatParts>& flat = std::nullopt, const LiteralText* literal = nullptr) {
    using jj::Value;
    const auto text = [&](const std::string& s, bool keep = false) { return literal ? literal->mark(s, keep) : s; };
    const auto value = [&](const Value& v, bool keep = false) { return literal ? literal->mark(v, keep) : v; };
    std::vector<Value> list;
    for (const auto& m : messages) {
        const bool own = m.role == "assistant";
        auto o = std::make_shared<jj::Object>();
        o->set("role", Value::str(text(m.role)));
        const bool image = std::any_of(m.parts.begin(), m.parts.end(), [](const ContentPart& p) { return p.image; });
        if (flat && !m.parts.empty()) {
            std::string joined;
            for (size_t i = 0; i < m.parts.size(); ++i) joined += (i ? flat->join : "") + (m.parts[i].image ? flat->image : text(m.parts[i].text, own));
            o->set("content", Value::str(joined));
        } else if (!image) {
            o->set("content", Value::str(text(m.content, own)));
        } else {
            // As the reference renderer passes them: {"type": "image"} and {"type": "text", "text": ...}.
            std::vector<Value> parts;
            for (const ContentPart& part : m.parts) {
                auto item = std::make_shared<jj::Object>();
                item->set("type", Value::str(part.image ? "image" : "text"));
                if (!part.image) item->set("text", Value::str(text(part.text, own)));
                parts.push_back(Value::dict(item));
            }
            o->set("content", Value::list(std::move(parts)));
        }
        if (m.reasoning_content) o->set("reasoning_content", Value::str(text(*m.reasoning_content, own)));
        if (!m.tool_calls.empty()) {
            std::vector<Value> calls;
            for (const ToolCall& c : m.tool_calls) {
                auto function = std::make_shared<jj::Object>(), call = std::make_shared<jj::Object>();
                function->set("name", Value::str(text(c.name)));
                function->set("arguments", value(arguments_value(c.arguments), own));
                if (!c.id.empty()) call->set("id", Value::str(text(c.id)));
                call->set("type", Value::str("function"));
                call->set("function", Value::dict(function));
                calls.push_back(Value::dict(call));
            }
            o->set("tool_calls", Value::list(std::move(calls)));
        }
        if (m.tool_call_id) o->set("tool_call_id", Value::str(text(*m.tool_call_id)));
        if (m.name) o->set("name", Value::str(text(*m.name)));
        list.push_back(Value::dict(o));
    }
    auto c = std::make_shared<jj::Object>();
    c->set("messages", Value::list(std::move(list)));
    c->set("tools", Value::none());
    c->set("documents", Value::none());
    c->set("add_generation_prompt", Value::boolean(add_generation_prompt));
    c->set("bos_token", Value::str(bos_token));
    c->set("eos_token", Value::str(eos_token));
    for (const auto& [name, v] : vars) c->set(name, value(v));
    return Value::dict(c);
}

// A marked render's text without its markers, each marked span a literal range; unbalanced markers are refused.
inline Prompt unmark(const std::string& marked) {
    Prompt p;
    size_t open = std::string::npos;
    for (size_t i = 0; i < marked.size();) {
        const size_t at = std::min(marked.find(kLiteralOpen, i), marked.find(kLiteralClose, i));
        if (at == std::string::npos) { p.text.append(marked, i, std::string::npos); break; }
        p.text.append(marked, i, at - i);
        i = at;
        const bool opens = marked.compare(i, 3, kLiteralOpen) == 0;
        if (opens == (open != std::string::npos)) throw TemplateError("the template split a request's control-token text");
        if (opens) open = p.text.size();
        else {
            if (p.text.size() > open) p.literal.push_back({open, p.text.size()});
            open = std::string::npos;
        }
        i += 3;
    }
    if (open != std::string::npos) throw TemplateError("the template split a request's control-token text");
    return p;
}

// How a model's conversations are written: its template parsed, or why it is refused, and the text of the start and end tokens a template may name.
struct ChatFormat {
    std::shared_ptr<const jj::Template> program;  // empty when the template is refused
    std::string refusal;
    std::string bos, eos;
    // Whether an assistant turn is kept split at </think>: the template reads `reasoning_content` and does not split a reply at </think> itself.
    bool split_turns = false;
    // The tool-call format the template writes: function where its text holds `<function=`, JSON where it holds `<tool_call>`, else DSML, segment or bracket by their tags (docs/src/inference-chat.md).
    ToolFormat tool_format = ToolFormat::none;
    // Whether the template reads a variable `reasoning_effort`, as some templates choose their reasoning's length by it.
    bool reasoning_effort = false;
    // Where the model declares it, how a message given as parts becomes one text (FlatParts).
    std::optional<FlatParts> flat;
    // Where the model declares it, how its prompt reads the control-token text of a request (LiteralText); null reads all of a prompt as one string.
    std::shared_ptr<const LiteralText> literal;
    // The segment grammar the replies are written in, where the template writes one; null for replies of text and <think>.
    const Segments* segments = nullptr;
    // The tag tokens the replies set their reasoning and calls off with, where the template writes them; null for replies of text and <think>.
    const Brackets* brackets = nullptr;

    // The split of a reply after a prompt that leaves it inside open reasoning, or not (`opened`).
    ReplySplit split(bool opened) const { return ReplySplit(opened, segments, brackets); }
    // Whether a reply's token is a tag under `brackets`, a call's only with `calls`; its text then takes kTagToken before it on its way to a split.
    bool tag(const bpe::Tokenizer& tok, uint32_t id, bool calls) const {
        if (!brackets) return false;
        const std::string& text = tok.vocab.at(id);
        for (const std::string* t : brackets->all())
            if (t->compare(1, std::string::npos, text) == 0) return (calls && tool_format == ToolFormat::bracket) || t == &brackets->think || t == &brackets->think_end;
        return false;
    }
    // A reply's text from a client, which has lost its tokens, with every tag it spells taken as the token.
    std::string tagged(const std::string& text) const {
        if (!brackets) return text;
        std::string out;
        for (size_t i = 0; i < text.size(); ++i) {
            for (const std::string* t : brackets->all())
                if (text.compare(i, t->size() - 1, *t, 1, std::string::npos) == 0 && (tool_format == ToolFormat::bracket || t == &brackets->think || t == &brackets->think_end)) out += kTagToken;
            out += text[i];
        }
        return out;
    }

    // The turn a reply's own ids make.
    Message assistant(const bpe::Tokenizer& tok, const std::vector<uint32_t>& reply) const {
        if (!brackets) return assistant(tok.decode(reply));
        std::string text;
        for (uint32_t id : reply) text += (tag(tok, id, true) ? std::string(1, kTagToken) : std::string()) + tok.decode({ id });
        return tagged_turn(text);
    }
    // Raw replies under segments or brackets carry reasoning, text and calls. A compatible client's content is already decoded and stays literal.
    Message assistant(const std::string& text, bool raw = true) const {
        if (segments || brackets) return raw ? tagged_turn(tagged(text)) : Message{ "assistant", text, std::nullopt };
        if (split_turns) return assistant_turn(text);
        return Message{ "assistant", text, std::nullopt };
    }
    // The turn of a reply written under segments, or under brackets with its tags' tokens marked.
    Message tagged_turn(const std::string& text) const {
        ReplySplit split = this->split(false);
        const ReplySplit::Parts a = split.feed(text), b = split.finish();
        Message m{ "assistant", a.content + b.content, std::nullopt };
        if (split.reasoned()) m.reasoning_content = a.reasoning + b.reasoning;
        if (tool_format != ToolFormat::segment && tool_format != ToolFormat::bracket) return m;
        ToolCallSplit calls(tool_format, {}, false);
        const ToolCallSplit::Parts c = calls.feed(m.content), d = calls.finish();
        std::vector<ToolCall> found;
        gather_calls(found, c.calls);
        gather_calls(found, d.calls);
        // A call segment whose arguments are no object stays text; a bracket template writes any arguments back as they are.
        if (!brackets)
            for (const ToolCall& call : found) {
                try { if (!jmini::parse(call.arguments.str).isObject()) return m; }
                catch (const std::runtime_error&) { return m; }
            }
        m.content = c.content + d.content;
        m.tool_calls = std::move(found);
        return m;
    }
    // Whether a prompt leaves the reply inside open reasoning (opens_reasoning); never under segments or brackets, where the reply opens its own.
    bool opens_reasoning(const std::string& prompt) const { return !segments && !brackets && chat::opens_reasoning(prompt); }
    // Whether a reply still being written may yet change how its turn renders before more of it settles, so a next turn is not predicted from it.
    // Inside an open <think>; under segments, anywhere but an open text segment, since any other may follow a closed one; under brackets, before any text and in open reasoning.
    bool reply_unsettled(bool opened, const std::string& text) const {
        if (brackets) {
            const size_t think = text.rfind(brackets->think);
            return text.empty() || (think != std::string::npos && text.find(brackets->think_end, think) == std::string::npos && text.find(brackets->call, think) == std::string::npos);
        }
        if (!segments) return (opened || text.find("<think>") != std::string::npos) && text.find("</think>") == std::string::npos;
        const size_t at = text.rfind(segments->open);
        if (at == std::string::npos) return true;
        const size_t body = at + segments->open.size();
        return text.compare(body, segments->text.size(), segments->text) != 0 || text.find(segments->close, body) != std::string::npos;
    }

    // Raises the refusal; chat and serve call it before they take a turn.
    void require() const {
        if (!program) throw Refused("the model's chat template is refused: " + refusal);
    }
    // The prompt for `messages`, with the assistant's header after them when `add_generation_prompt` and the request's own variables `vars`; a failing render raises TemplateError.
    // Under `flat`, a text holding the image's text is refused, as an image enters a prompt only as an image part, never typed (encoding.py's check).
    void refuse_image_text(const std::string& text) const {
        if (flat && text.find(flat->image) != std::string::npos) throw TemplateError("the text holds " + flat->image + ", which only an image part gives");
    }
    // The prompt with the ranges its tokenizer reads as plain text (Tokenizer::encode), which only `literal` gives.
    Prompt prompt(const std::vector<Message>& messages, bool add_generation_prompt, const std::vector<TemplateVar>& vars = {}) const {
        require();
        for (const Message& m : messages) {
            refuse_image_text(m.content);
            if (m.reasoning_content) refuse_image_text(*m.reasoning_content);
            for (const ContentPart& part : m.parts) refuse_image_text(part.text);
        }
        // A template that writes the image's text itself takes the parts as they come, as DeepSeek-V4.1-Flash-1214's does.
        const std::string text = program->render(context(messages, add_generation_prompt, bos, eos, vars, flat && !program->writes(flat->image) ? flat : std::nullopt, literal.get()));
        return literal ? unmark(text) : Prompt{text, {}};
    }
    std::string render(const std::vector<Message>& messages, bool add_generation_prompt, const std::vector<TemplateVar>& vars = {}) const {
        return prompt(messages, add_generation_prompt, vars).text;
    }
    // The ids of `messages`' prompt.
    std::vector<uint32_t> encode(const bpe::Tokenizer& tok, const std::vector<Message>& messages, bool add_generation_prompt, const std::vector<TemplateVar>& vars = {}) const {
        const Prompt p = prompt(messages, add_generation_prompt, vars);
        return tok.encode(p.text, p.literal);
    }
};

// A template's source parsed once, or the reason it is refused.
inline ChatFormat chat_format(const std::string& source, std::string bos, std::string eos) {
    ChatFormat f;
    try { f.program = std::make_shared<const jj::Template>(source); }
    catch (const Refused& e) { f.refusal = e.what(); }
    f.split_turns = f.program && f.program->reads("reasoning_content") && !f.program->splits_at("</think>");
    if (f.program) f.tool_format = f.program->writes("<function=") ? ToolFormat::xml : f.program->writes("<tool_call>") ? ToolFormat::json : ToolFormat::none;
    if (f.program && f.tool_format == ToolFormat::none && f.program->writes(dsml_tags().calls) && f.program->writes(dsml_tags().invoke_end)) f.tool_format = ToolFormat::dsml;
    const Segments& s = tagged_segments();
    if (f.program && f.program->writes(s.open) && f.program->writes(s.reasoning)) {
        f.segments = &s;
        if (f.tool_format == ToolFormat::none && f.program->writes(s.call)) f.tool_format = ToolFormat::segment;
    }
    const Brackets& b = bracket_tags();
    const auto writes = [&](const std::string& tag) { return f.program->writes(tag.substr(1)); };
    if (f.program && !f.segments && f.tool_format == ToolFormat::none) {
        if (writes(b.call) && writes(b.args) && !f.program->writes("[CALL_ID]")) f.tool_format = ToolFormat::bracket;
        if (f.tool_format == ToolFormat::bracket || (writes(b.think) && writes(b.think_end))) f.brackets = &b;
    }
    f.reasoning_effort = f.program && f.program->reads_variable("reasoning_effort");
    f.bos = std::move(bos);
    f.eos = std::move(eos);
    return f;
}

// How much of `prompt`, the ids of `messages` rendered with the generation prompt, a follow-up turn begins with: the ids of the messages rendered without it, as far as they prefix the prompt's (docs/SPECULATIVE.md, section 2).
// A template that refuses that render, or a text the tokenizer refuses, gives 0, so nothing is kept.
inline size_t stable_prefix(const ChatFormat& format, const bpe::Tokenizer& tok, const std::vector<Message>& messages, const std::vector<uint32_t>& prompt,
                            const std::vector<TemplateVar>& vars = {}) {
    std::vector<uint32_t> ids;
    try { ids = format.encode(tok, messages, false, vars); }
    catch (const std::exception&) { return 0; }
    size_t n = 0;
    while (n < ids.size() && n < prompt.size() && ids[n] == prompt[n]) ++n;
    return n;
}

// How many of a prompt's `rows` say whose conversation it is, `stable` of them its messages' (stable_prefix): those, with the first of the reply's header after a user's message, which a longer message beginning alike has not.
// The rest of the header may change once the reply is there, as an opened thought; 0 where no user or tool speaks, as in a system prompt sent ahead.
inline size_t lasting(const std::vector<Message>& messages, size_t stable, size_t rows) {
    if (std::none_of(messages.begin(), messages.end(), [](const Message& m) { return m.role == "user" || m.role == "tool"; })) return 0;
    return std::min(rows, stable + (stable && messages.back().role == "user"));
}

// The ids a next turn begins with after `messages`, which end with the reply: what the conversation shares with two different user messages after it, or tool results after calls (docs/SPECULATIVE.md, section 2, Idle re-prefill).
// With `writing` the reply is still being written, so a token the rest of it could still join to another is left out; a refused render gives none.
inline std::vector<uint32_t> stable_prefix(const ChatFormat& format, const bpe::Tokenizer& tok, const std::vector<Message>& messages, bool writing,
                                           const std::vector<TemplateVar>& vars = {}) {
    if (messages.empty()) return {};
    std::vector<uint32_t> ids[2];
    const char* const more[2] = {"x", " y"};
    const char* const next[2] = {"a", "b"};
    try {
        for (int i = 0; i < 2; ++i) {
            std::vector<Message> m = messages;
            if (writing) m.back().content += more[i];
            m.push_back({messages.back().tool_calls.empty() ? "user" : "tool", next[i], std::nullopt});
            ids[i] = format.encode(tok, m, true, vars);
        }
    } catch (const std::exception&) {
        return {};
    }
    size_t n = 0;
    while (n < ids[0].size() && n < ids[1].size() && ids[0][n] == ids[1][n]) ++n;
    ids[0].resize(n);
    return ids[0];
}

// Whether a compatible client sends a reply's reasoning back: yes where an assistant turn carries reasoning or none is there yet (docs/SPECULATIVE.md, section 2, Idle re-prefill).
// A turn without reasoning of its own, as one with thinking off, does not count against a client that sent reasoning back before.
inline bool reasoning_sent_back(const std::vector<Message>& messages) {
    bool any = false;
    for (const Message& m : messages) {
        if (m.role != "assistant") continue;
        if ((m.reasoning_content && !m.reasoning_content->empty()) || m.content.find("</think>") != std::string::npos) return true;
        any = true;
    }
    return !any;
}

// The turn a compatible client sends back for a reply `text`: its content, its reasoning where `reasoning` says it comes back, and with a tool format its calls, one at most with `single`.
// `open`, where given, is set when the text ends inside a call, whose arguments are not yet whole; under brackets the text's tags are marked (ChatFormat::tag).
inline Message reply_message(const ChatFormat& format, bool opened, ToolFormat tools, const ToolTypes& typed, bool single, const std::string& text, bool reasoning,
                             bool* open = nullptr) {
    ReplySplit split = format.split(opened);
    const ReplySplit::Parts parts = split.feed(text), last = split.finish();
    // The reasoning goes back as a client sends it, in reasoning_content, which only a template that reads that field renders.
    const bool kept = reasoning && split.reasoned() && format.program && format.program->reads("reasoning_content");
    if (tools == ToolFormat::none) {
        Message m = format.assistant(parts.content + last.content, false);
        if (kept) m.reasoning_content = parts.reasoning + last.reasoning;
        return m;
    }
    ToolCallSplit calls(tools, typed, single);
    const ToolCallSplit::Parts a = calls.feed(parts.content + last.content);
    if (open) *open = calls.open();
    const ToolCallSplit::Parts b = calls.finish();
    Message m = format.assistant(a.content + b.content, false);
    if (kept) m.reasoning_content = parts.reasoning + last.reasoning;
    gather_calls(m.tool_calls, a.calls);
    gather_calls(m.tool_calls, b.calls);
    return m;
}

// The end tokens a template writes before a conversation's messages, such as a system block it adds: those of its leading system message and one user message alone, less one each.
inline size_t own_end_tokens(const ChatFormat& format, const bpe::Tokenizer& tok, const std::vector<Message>& messages, const std::vector<TemplateVar>& vars) {
    std::vector<Message> probe(messages.begin(), messages.begin() + (!messages.empty() && messages[0].role == "system" ? 1 : 0));
    probe.push_back({"user", "x", std::nullopt});
    try {
        const std::vector<uint32_t> ids = format.encode(tok, probe, false, vars);
        const size_t found = (size_t)std::count_if(ids.begin(), ids.end(), [&](uint32_t id) { return tok.is_eos(id); });
        return found > probe.size() ? found - probe.size() : 0;
    } catch (const std::exception&) {
        return 0;
    }
}

// Store `text`, which must be UTF-8, as the model's chat template (`--chat-template-file`), in place of any it carries; returns whether it carried one.
inline bool replace_template(gguf::GGUFModel& m, const std::string& text) {
    for (size_t i = 0; i < text.size();) {
        const size_t n = utf8::valid_length(text, i);
        if (!n) throw std::runtime_error("the chat template is not UTF-8 at byte " + std::to_string(i));
        i += n;
    }
    gguf::MetaValue value;
    value.vtype = gguf::V_STRING;
    value.s = text;
    for (auto& [key, stored] : m.kv)
        if (key == "tokenizer.chat_template") {
            const bool own = stored.vtype == gguf::V_STRING && !stored.s.empty();
            stored = std::move(value);
            return own;
        }
    m.kv.emplace_back("tokenizer.chat_template", std::move(value));
    return false;
}

// The template a file carries, or ChatML when it carries none, with its tokenizer's start and end text.
inline ChatFormat chat_format(const gguf::GGUFModel& m, const bpe::Tokenizer& tok) {
    const gguf::MetaValue* stored = m.find("tokenizer.chat_template");
    const bool own = stored && stored->vtype == gguf::V_STRING && !stored->s.empty();
    auto text = [&](int32_t id) { return id >= 0 && (size_t)id < tok.vocab.size() ? tok.vocab[(size_t)id] : std::string(); };
    return chat_format(own ? stored->s
                           : "{% for message in messages %}<|im_start|>{{ message['role'] }}\n"
                             "{{ message['content'] }}<|im_end|>\n{% endfor %}"
                             "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}",
                       text(tok.bos_id), text(tok.eos_id));
}

} // namespace chat
