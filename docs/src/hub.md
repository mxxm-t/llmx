# `src/hub/` - model acquisition

This is a native C++ acquisition path invoked by the CLI, independent of model
execution. It uses core JSON and hashing and an external curl process for HTTPS.
It does not import format, quantization or backend code.

`manifest.hpp` validates Hub metadata and selects a quant suffix or explicit
repository file. It pins the returned commit SHA, distinguishes standalone
files from complete shard sets, takes `-` and `_` as one in a quant (`one_spelling`), a name spelled as asked first, takes the one model when every other candidate is a vision encoder or a drafter by name (`file_kind`, docs/CLI.md, `llmx pull`), rejects other ambiguous variants and nonportable paths,
and obtains exact sizes plus LFS SHA256 or Git blob SHA1 identities (`sibling_file`).
`select_directory`, the selector of a pull without a quant, takes a safetensors model directory from the sibling list alone, at the repository's root: `config.json`, `tokenizer.json`, `tokenizer_config.json`, `chat_template.jinja` where present, and `model.safetensors` or `model.safetensors.index.json` with every `model-NNNNN-of-NNNNN.safetensors` shard (`safetensors_shard`), refusing by name a repository without one of the three files, with `.bin` weights only, an incomplete shard set or another root `.safetensors` file; whether the index names exactly each shard's tensors is the loader's check (`safetensors::read_directory`).

`transport.hpp` launches curl directly with fixed `-q --config -` arguments.
URLs and credentials arrive through stdin.
Curl writes the body to a pipe, and the parent writes it to the output it opened by native path, truncating it or, with `append`, adding to the bytes it holds, and adds each block to the caller's `received` counter as it arrives.
A thread drains bounded stderr meanwhile, without logging raw curl diagnostics: `read_curl` does both on every system, over the platform's `drain_pipe`.
Child environment omits token variables and `SSLKEYLOGFILE`; ordinary proxy
and certificate environment remains available. Windows inherits only selected
handles. POSIX marks owned descriptors close-on-exec and protects against SIGPIPE.
Owned children are reaped on success or exception. Curl 8.4+ supplies TLS,
credential stripping on cross-origin redirects and bounded transfers. Full
requests require HTTP 200; ranges require 206, exact Content-Range and byte count.
A refused ranged transfer cuts the file back to the length it had before and takes its bytes off `received`, except a failure after a 206 with the exact Content-Range, whose bytes are the asked range's and stay for a resume.
A numeric Retry-After is reported as sent, saturating instead of wrapping; `pull.hpp` decides which waits it accepts.
The internal executable override exists for native fake-child tests, not as a
runtime option. See [curl's documentation](https://curl.se/docs/manpage.html).

`pull.hpp` resolves metadata before downloading immutable URLs. Each pull owns
one temporary directory inside the requested cache (`Temporary`, `.pull-*`), for metadata and files below 8 MiB (`min_chunk`), which take one plain request.
It holds a `lock` file in its directory while it runs (on Windows open without delete sharing, elsewhere under `flock`) and on start removes every other `.pull-*` directory whose lock no run holds; a directory with no lock, as an older llmx leaves, is removed only if empty or still lockless and present on a second look, so a concurrent older llmx can lose its directory (docs/CLI.md, `llmx pull`).
A larger file downloads as a grid of chunks (`chunk_grid`): one per 64 MiB (`max_chunk`), or up to 16 of at least 8 MiB where that gives more.
The grid depends on the file size alone, so a rerun with another `--parallel` finds the same chunks.
Its bytes live in a resume folder, `<cache>/.partial/<digest>` (`resume_folder`), whose `record` names the digest and size; a folder recorded for anything else is discarded.
The folder holds pieces, `<start>.part` with the bytes from offset `start` (`piece_path`); `pieces` reads them back, removing names that are not a canonical offset below the size and cutting back a piece that reaches into the next one.
It outlives a failed or killed pull: a rerun reads the pieces, says what it resumes, and plans the gaps between them on the chunk grid, the first range of a gap appended to the piece that ends where it starts and the others new pieces.
Streams take planned ranges from one queue; once it is empty, `take` splits the in-flight range with the most bytes left, if at least `min_split` (2 MiB), handing its second half to the idle stream as a new piece.
Each range writes through a `Cut` (`transport.hpp`), whose end a split lowers under its lock, so the stream it was taken from stops writing at the split and curl ends when the pipe closes; on a stalled server that waits for curl's own stall limit of 60 seconds.
`take` scans again while a range it skipped could still be split, and a stream exits only when nothing is queued or splittable.
Retry operates per stream and only handles transient transport failures; a retry continues the piece from the bytes it holds, and a whole-file request starts again from its first byte.
Transient means HTTP 408, 429, 500 or 502 to 504, a transfer that stalls, drops or breaks, or a proxy, DNS, connect or TLS connect failure before any response or after a redirect, such as the Hub's to its CDN (`transient` in `pull.hpp`).
Numeric Retry-After values above 60 seconds stop the request instead of retrying early.
Futures drain before captured state or temporary files disappear, including exceptional startup; after a failure no stream takes another range.
The join checks that the pieces tile the file, hashes `0.part` and appends the others to it in order, each removed once copied; a join stopped part-way leaves overlaps that `pieces` cuts back on the next run.
A digest mismatch discards the resume folder and fails the pull, so the next run downloads afresh; a match publishes `0.part` atomically and removes the folder.
Two pulls of one file at once share its folder and can spoil each other's pieces, which the digest check catches.
The hash check also runs on cache hits. Git files include Git's blob header in
their SHA1 input. Completion returns the first shard after every file is ready, or for a directory the snapshot directory that holds its files.
Progress callbacks run on the caller: a line per phase, and while a file downloads a `PullStatus` about once a second with the bytes done, resumed and total, the busy streams and the seconds since it started, then once more when it is published.
Bytes present from an earlier run count once, in `resumed`, and `done` reaches the file size exactly.
The [CLI progress printer](cli-progress.md) displays the events. The Hub reports progress independently of the output stream.
`max_parallel_streams` (16) is the most streams a file takes, the top of `PullOptions::parallel`'s range, which `pull` checks and the CLI reads `--parallel` against.
`cache_in_home` (`.cache/llmx`) is the cache root inside the home directory, `USERPROFILE` on Windows and `HOME` elsewhere, which `default_cache(flag)` gives, its error naming the flag that sets the path instead; `pull` takes it when `PullOptions::cache` is empty, the server's disk cache lives under it in `kv` unless `--disk-cache-dir` says otherwise, and the CLI's help prints both defaults.

Temporary cleanup is best effort after failures. Forced process termination can
leave a private temporary directory until the next pull sweeps it; the resume folder is kept on purpose and goes when its file is published or fails its digest. Cache publication is atomic per file, not
transactional across a whole shard set, and does not promise power-loss durability.
Cache paths reject symlinks under the caller-selected root; this is not a
sandbox against a malicious local process changing paths concurrently.

`tests/hub_manifest.cpp` checks selection, the directory selection on the recorded sibling list of Qwen/Qwen3-0.6B at c1899de and lists made from it, invalid metadata/paths and standard
hash vectors. `tests/hub_pull.cpp` uses independently pinned payload hashes and
a fake fetcher to verify overlapping ranges, exact assembly, cache repair,
cleanup, a retry that continues its chunk, Git blob identity, a directory pulled into one snapshot, an interrupted pull resumed with another `--parallel`, a discarded stale or corrupt resume folder, a slow range split by an idle stream off the grid with every byte written once, a split piece kept by a failed run and completed by a rerun, ended runs' `.pull-*` directories swept while a live one stays, and the printer's output on and off a terminal. `tests/hub_transport.cpp` runs native
fake children to exercise process lifetime, binary/Unicode paths, credential
handling, status/range validation, an appended range and its cut-back on refusal, a transfer stopped at its cut with exactly the cut's bytes written and its status accepted, and concurrent launches. These tests are
offline; real Hub transfers and platform curl availability need integration
validation. The fixture downloader in `tools/` remains Python test tooling and
does not implement the runtime command.
