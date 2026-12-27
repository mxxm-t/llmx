# `src/cli/usage.hpp` - the help pages

`main.cpp` alone includes it, right before `main`, which calls it for `--help` and after a usage error ([main.cpp](cli-main.md)); the spellings and the CLI's own defaults come from [flags](cli-flags.md).

`print_usage(command, out)` writes the overview or a command's page to the
stream it is given and returns false for a name that is no command. It buffers
the page so option descriptions start in column 30 and wrapped help lines stay
within 80 ASCII columns.
Each default it prints comes from its owner: the sampling settings from `infer::Sampling{}`, the execution flags from `ExecOptions{}`, `--ubatch` from `infer::kDefaultUbatch` and `infer::kCachedUbatch`, the cache types from `infer::ModelOptions{}`, the server's from `server::Config{}`, and `pull`'s from `hub::PullOptions{}`, `hub::max_parallel_streams` and `hub::cache_in_home`.
