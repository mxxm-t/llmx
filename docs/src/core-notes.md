# `src/core/notes.hpp` - diagnostic lines on stderr

The backends, the model and the loader write their stderr lines through it, so one owner decides where each line goes and whether it is written.

- `core::note(format, ...)` writes one line, printf's format with no newline.
  Where the CLI shows a live status line on a terminal (`cli::TransferLine`, [progress](cli-progress.md)), the line is handed to it, which erases its row, writes the note on a row of its own and draws the row again below it; while a load reports its percents to a log (`cli::PercentLine`), a note ends the unfinished row first; elsewhere the note goes to stderr as it is.
- `core::NoteWriter`: while one lives, `note` queues its line and the writer's thread writes it, so a stderr that takes nothing holds no thread that notes.
  `serve` holds one for as long as it serves ([SERVER](../SERVER.md), The log); the other commands write each line where it is noted, since their one reader waits for that output anyway.
  A line is appended to a string of at most `kQueue` bytes that the thread swaps for the one it has written, so order is kept, and it is formatted straight into that string's reserved room, so a note allocates nothing and cannot throw for want of memory; once a line finds no room, it and those after it are dropped until the next swap, and one line there gives their number.
  Its destructor writes everything queued before notes go straight to stderr again.
- `core::flush_notes` returns once everything queued is written: the handler the writer sets for `std::terminate` calls it before the one it replaced, and the Vulkan backend before it aborts on a lost device.
  On Windows a terminate handler belongs to the thread that set it, so the writer also sets one for `SIGABRT`, which `abort` raises there on whichever thread ends the process.
- `core::note_detail(format, ...)` writes the same way only under `--verbose`, which `open_model` passes in through `core::verbose_notes` ([model_command](cli-model_command.md)).
  A tensor group's member order and the times of its sums by transport and form are detail; the transport a group picked is a note ([GPU core](backends-gpu.md)).
- `core::hold_live_line` installs the live line and returns the one it replaces, which the live line gives back when it goes; `core::notes_held` is the lock its own draws hold, so a note from another thread never lands inside a redraw.
- The file is out of the numerics fingerprint (`cmake/numerics-sources.txt`): it writes text, not a value.
