# `src/core/json.hpp` - minimal JSON parser

Recursive-descent JSON parser, written from scratch (no libs), in namespace
`jmini`.

- `Value`: a tagged record (`Null/Bool/Number/String/Array/Object`) with accessors
  (`isObject/isArray/isString/isNumber`, `get`, `asString/asNumber/asArray`).
- `Parser` / `parse(str)`: recursive parsing of one complete JSON value, with
  only JSON whitespace before and after it. Invalid syntax and trailing data
  throw `std::runtime_error`.
- Supports objects, arrays, strings, numbers and contiguous `true/false/null`
  literals. Object members retain their order and duplicates; `get` returns
  the first matching member, preserving the existing API.
- Strings validate raw UTF-8 and decode JSON escapes, including `\uXXXX` and
  paired UTF-16 surrogates, into UTF-8. Unescaped controls, malformed UTF-8,
  invalid escapes and unpaired surrogates are rejected. Requiring Unicode
  scalar values is this parser's policy; the RFC grammar also permits lone
  surrogate escapes.
  - Raw bytes at or above 0x80 are checked by `utf8::valid_length` and escapes are encoded by `utf8::encode` (`core/utf8.hpp`, [core-utf8.md](core-utf8.md)), so the server's replacement of invalid output bytes follows the same rule.
  - Malformed raw UTF-8 of any kind throws one error, `json: invalid UTF-8`. The unescaped-control refusal stays the parser's own.
- Numbers follow JSON's decimal grammar and convert to finite `double` using
  a stream imbued with the classic locale. Overflow and nonzero values that
  underflow to zero are rejected; signed zero is preserved. This is bounded
  floating-point storage, not exact arbitrary-precision integer storage.
  `Value::whole` records a number written without a fraction or an exponent,
  which Python's json module reads as an int, so the chat template's values
  (`chat::template_value`, [inference-chat.md](inference-chat.md)) tell `1` from `1.0`.
- The strict readers of HF files (`tokenizer/hf_tokenizer.hpp`, `model/arch/hf_config.hpp`, `format/safetensors.hpp`, `inference/directory.hpp`) share four helpers, each keeping the message its callers' tests match:
  - `file_text(path)` reads a file whole and `parse_file(path)` parses it; a file that does not open throws `cannot open file: PATH`.
  - `unique_keys(object, what, prefix)` refuses an object that repeats a key, as `WHAT repeats key PREFIXKEY`, before the caller walks it.
  - `scalar_text(value)` writes a scalar as the readers' rules do: `null`, `true`, `false`, a quoted string, a whole number, or `<fraction>` and `<structure>` for what no rule names.
  - `one_of(list, text)` says whether `text` is one of the `|`-separated texts of `list`.
- At most 256 nested arrays/objects are accepted. Primitive values do not add
  to that depth. No separate document-size limit is imposed.
- `quote(text)` returns a quoted JSON string, escaping quotation marks,
  backslashes and control bytes. Its input must already be valid UTF-8; it
  preserves other bytes without validating them. This is a string helper,
  not a serializer for `Value` trees.
- `number(float)` returns the shortest decimal that reads back as the same float, through `parse` and a cast to float as through a direct read, in the form `printf` gives in the C locale (`0.1`, `-0`, `1e-07`), whatever the locale.
  An infinity or a NaN, which JSON cannot hold, is `null`.
  It is `std::to_chars` without a format, which the standard libraries of GCC 11, MSVC 2019 16.4 and libc++ 14 carry.

The syntax reference is [RFC 8259](https://www.rfc-editor.org/rfc/rfc8259.html).
The depth, numeric-range and Unicode policies above define the supported input
subset. Conversion uses the C++17 standard library without depending on newer
libraries' floating-point `from_chars` support.

Used by the `quantize` path to read `model.json` tensor descriptions and by
`dequantize` to quote the source path and tensor names. Parsing does not validate
tensor schemas, dimension ranges, extent arithmetic or binary payloads. The
`quantize` command checks these conversion requirements after parsing, using
the stored double values; it does not recover the exact decimal spelling.
Safetensors and HF tokenizer/config loading remain future work.

The native Hub path also parses model/file metadata and curl response-header
JSON. Those consumers impose their own document-size limits and validate the
fields they consume, including duplicate manifest fields, sizes and identities.
The server (`server/api.hpp`) parses request bodies with it and builds its
JSON replies with `quote`, and with `number` for log-probabilities.
`llmx-decode-probe` reads its fixture with it, and `llmx-model-logits` quotes its JSON output with `quote`.

Some standard libraries set a range-error flag for representable subnormals,
including values rounded up to minimum normal. The parser accepts that flag
only for a fully consumed finite nonzero result whose absolute magnitude is at or below minimum normal.
Overflow, malformed numbers and nonzero numbers rounded to zero stay errors.
