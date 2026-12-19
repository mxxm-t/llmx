# `src/inference/jinja.hpp` - Jinja renderer of chat templates

Renders a GGUF file's `tokenizer.chat_template`, a template in the Jinja language, byte for byte as the HF reference renders it: transformers' `apply_chat_template`, which runs Jinja2 in its immutable sandbox with `trim_blocks`, `lstrip_blocks` and the loop controls, a `tojson` that keeps key order and escapes no HTML, and the globals `raise_exception` and `strftime_now`.
Values behave as Python's do: `str()` and `repr()` of every kind, string methods over characters rather than bytes, integer and float arithmetic, the undefined value's messages, and Python's own messages for the type and division errors a render can raise.
Namespace `chat::jj`, beside the template's two errors in `chat`, which [chat](inference-chat.md) renders a conversation with.

- `Template`: a template parsed once into a program, refused when parsed where it reaches outside the part of the language below; `render` renders it over a dict of variables, `reads`, `reads_variable`, `splits_at` and `writes` report what its text reads and writes, which `chat::ChatFormat` decides its formats by.
- `Value`: a template value, Python's kinds as the reference renderer holds them.
- `Refused` is a template the renderer does not take; `TemplateError` is a render that fails.

## The part of the language it takes

- Tags: `if`/`elif`/`else`, `for` with unpacking, an `if` filter and `else`, `set` including namespace attributes and block sets with filters, `macro` with defaults and keyword arguments, `break` and `continue`, and the reference's `generation` block.
  Comments and the whitespace markers `-` and `+` on every tag.
- Expressions: literals of every kind with Python's string escapes, lists, tuples and dicts, `x if c else y`, `and`/`or`/`not`, chained comparisons, `in`, arithmetic with Python's floor division and modulo for integers and floats, `~`, attributes and subscripts with the sandbox's rules, and slices.
- The loop variable's `index`, `index0`, `revindex`, `revindex0`, `first`, `last`, `length`, `depth`, `depth0`, `previtem` and `nextitem`.
- Filters: `count`, `d`/`default`, `dictsort`, `first`, `float`, `items`, `join`, `last`, `length`, `list`, `lower`, `map`, `reject`, `rejectattr`, `replace`, `reverse`, `safe`, `select`, `selectattr`, `sort`, `string`, `title`, `tojson`, `trim`, `upper`.
- Tests: every one Jinja has but `sameas`, `escaped`, `filter` and `test`, the ones it names by operator (`==`, `!=`, `<`, `<=`, `>`, `>=`), which the select filters reach by string, among them.
  A filter or test given more positional arguments than it reads fails the render, as Python fails the call.
- Methods: a string's `startswith`, `endswith`, `strip`, `lstrip`, `rstrip`, `split`, `replace`, `lower`, `upper`, `title`, `count`, `find` and `join`; a dict's `get`, `keys`, `values` and `items`, which give views that print, compare and hold items as Python's do; a list's or tuple's `count`.
- Globals: `range` (at most 100000 items, as the sandbox allows), `namespace`, `dict` (a mapping copied, then its keyword arguments, a key already there keeping its place), `raise_exception` and `strftime_now`, which reads the local time through the C runtime's `strftime`, so a conversion that runtime does not take fails the render, as Python's `strftime` fails on the same platform.

Anything else is refused when the template is parsed: another tag, filter or test, a call of another method or global where the template writes it (`x.format(...)`), unpacked call arguments but a `**mapping` after the arguments of a call to a global, a method or a macro, whose items are passed as keyword arguments, a keyword argument a filter does not take here (each takes only the ones the renderer reads, so `join`'s `attribute` is refused) and any keyword argument to a test, a subscript of several indexes, a `\N{...}` escape, an integer literal past 64 bits, a keyword argument given twice, a macro reading `varargs`, `kwargs` or `caller`, a recursive loop, and anything Jinja would not compile, such as trailing tokens, a macro naming a parameter twice, or `loop` assigned anywhere inside a `for`, its target included.
A filter or test Jinja does not have at all is refused as Jinja refuses it, except directly inside an `if` or a conditional expression (a `for`, macro, block `set` or `generation` block inside one starts a strict frame again), where Jinja compiles it and fails only when it runs, and so does this renderer.
A filter or test named by a constant string given to `map` or the `select` filters is refused when the template is parsed if it is outside the lists above.
A method or global reached another way, such as a method kept in a variable and called later, and a filter or test named by a computed string, is checked when the render reaches it, and one outside the lists above fails the render with `TemplateError` instead.
A template nesting its statements and expressions more than 100 deep, counting each link of a chain such as `a + b + c` or `a.b.c`, is refused too, since each level takes host stack to parse and render; the Qwen templates nest about 20 deep.
`chat` and `serve` raise the refusal before they take a turn or listen (`cli/main.cpp`); `generate` and the other commands never render a template, so they run on such a file.

Where Python's semantics reach past what this renderer holds, a render fails with `TemplateError` rather than giving other text: an integer past 64 bits (a literal that large is refused when parsed), a dict literal with a key that is not a string, the start and end arguments of `startswith`, `endswith`, `count` and `find`, case mapping (`upper`, `lower`, `title`, the case tests and the folding of `dictsort` and `sort`) and `float` of text beyond ASCII, whose digits and spaces of any script Python reads, printf-style formatting with `%`, set operations on views, a namespace holding a namespace, which keeps any value from holding itself, and `join`'s second positional argument, Jinja's `attribute`.
The other way round, `map`, `items`, `reverse` and the `select` filters give lists where Jinja gives iterators, so the few uses Jinja refuses on an iterator, such as its `length`, render here.
A render also fails once it runs more than ten million loop iterations and macro calls, nests its statements and expressions more than 250 deep at once, macro calls and each `map` a `map` filter names included, builds a value nested more than 100 deep, or builds a string past 256 MiB (2^28 bytes) or, with `*` or `+`, a list past 2^28 items, where the reference would run on or fail at its own recursion limit.
Those bounds keep parsing and rendering within about 100 KB and 200 KB of host stack, well inside the 512 KiB of the smallest thread stack a server's render runs on.

The checks are those of [chat](inference-chat.md), Checks: `tests/chat_template.cpp` renders every template through this renderer.
