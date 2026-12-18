# `src/core/args.hpp` - a program's arguments as UTF-8

On Windows `main` receives its arguments in the system ANSI code page, which turns any character outside it into `?`, so a model path or prompt with non-ASCII text would not reach the program intact.
`core::Utf8Args utf8_args(argc, argv)` reads the command line again as UTF-16 (`CommandLineToArgvW`), converts each argument to UTF-8 and points `argc` and `argv` at its own copy, which lives as long as the object; on every other system it leaves them as they are.

- The CLI's `main` and every tool's `main` under `tools/` construct one first, so all of them read paths as UTF-8 and open them with `u8path`.
- Where the command line cannot be read again, `argc` and `argv` keep what the C runtime gave.
