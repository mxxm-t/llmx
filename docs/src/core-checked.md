# `src/core/checked.hpp` - size arithmetic that throws

`core::checked_add(a, b, what)` and `core::checked_mul(a, b, what)` return the sum and the product of two 64-bit sizes, or throw `std::runtime_error` where the result would wrap, with `what` and the two operands, as `backend: size overflows: 18446744073709027328 + 1048576`.
`refuse_size` makes that text out of line, so a check adds only its test and a call to the code around it.
They are the one copy of that check: the GGUF reader's `checked_add` and `checked_multiply` and the backends' `size_add` and `size_mul` call them, each with its own refusal text.
