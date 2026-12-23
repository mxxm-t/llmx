# `src/core/notes.hpp` - diagnostic lines on stderr

The backends, the model and the loader write their stderr lines through it, so one owner decides where each line goes and whether it is written.

- `core::note(format, ...)` writes one line, printf's format with no newline.
  Where the CLI shows a live status line on a terminal (`cli::TransferLine`, [progress](cli-progress.md)), the line is handed to it, which erases its row, writes the note on a row of its own and draws the row again below it; elsewhere the note goes to stderr as it is.
- `core::note_detail(format, ...)` writes the same way only under `--verbose`, which `open_model` passes in through `core::verbose_notes` ([model_command](cli-model_command.md)).
  A tensor group's member order and the times of its sums by transport and form are detail; the transport a group picked is a note ([GPU core](backends-gpu.md)).
- `core::hold_live_line` installs the live line and returns the one it replaces, which the live line gives back when it goes; `core::notes_held` is the lock its own draws hold, so a note from another thread never lands inside a redraw.
- The file is out of the numerics fingerprint (`cmake/numerics-sources.txt`): it writes text, not a value.
