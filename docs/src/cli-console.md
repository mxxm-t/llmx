# `src/cli/console.hpp` - Terminal output

`terminal_columns` checks whether a stream is a terminal and reads its width
with the platform's console API. It defaults to 80 columns when a terminal
reports no size. `Console` writes labeled values and compact tables in plain
text. Each column's width comes from its heading and displayed values. A table
too wide for the stream presents each row as a series of labeled fields.

The CLI dispatcher supplies the measurements and labels. It keeps generated
text, parseable diagnostics and redirected output on their original streams.
