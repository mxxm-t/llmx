# `src/core/checked.hpp` - size arithmetic that throws

`core::checked_add(a, b, what)` and `core::checked_mul(a, b, what)` return the sum and the product of two 64-bit sizes, or throw `std::runtime_error(what)` where the result would wrap.
They are the one copy of that check: the GGUF reader's `checked_add` and `checked_multiply` and the backends' `size_add` and `size_mul` call them, each with its own refusal text, so the messages tests match stay as they were.
