# `src/cli/progress.hpp` - Transfer progress

`TransferLine` draws a single row on stderr for model weights and Hub downloads.
The bar keeps its width during the transfer. Optional fields fit the remaining
columns, leaving the last column free to avoid wrapping. A shorter update
overwrites the previous text. An interrupted transfer clears the row.

`open_model` shows loader stages in that same row and forwards weight byte
counts to `weights`. The first and last transfer updates are immediate.
Intermediate transfer updates are at least 200 ms apart. The rate covers
the weight phase. After the load succeeds, `finish_weights` replaces
the live row with the weight payload size and transfer duration.

While a `TransferLine` with a terminal width lives, it is the live line of [notes](core-notes.md): a line any layer writes through `core::note` erases the row, is written on a row of its own and the row is drawn again below it, so a load message never runs on from a stage such as `Allocating model`.
Its own draws hold the notes' lock, so a note from another thread does not land inside one.

`PercentLine` is the load's progress where stderr is a log or a pipe: `Loading tensor data: N%`, each percent behind a carriage return on the same row, and `Preparing model...` once the last byte is read.
It is the live line of the notes too: a note ends an unfinished row first, stands on its own, and the next percent begins a new row.
A load that fails between two percents ends its row too, so the error begins on the next.

`PullPrinter` receives the [Hub events](hub.md) on the caller's thread.
It estimates the rate over the last five seconds and reports new and resumed
bytes separately on completion. Redirected stderr keeps the plain records
at ten-second intervals. Only the downloaded path goes to stdout.
