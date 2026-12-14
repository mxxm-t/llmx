# `src/format/file_writer.hpp` - a new file written at offsets

`format::FileWriter(path, direct)` creates a file that must not exist, a symbolic link at the path refused as a file is (`O_EXCL` on POSIX, `FILE_FLAG_OPEN_REPARSE_POINT` with `CREATE_NEW` on Windows, so a dangling link never has its target created), readable and writable by its owner alone on POSIX (it takes the directory's access on Windows), and writes it at offsets, through the file cache or, with `direct`, around it (`O_DIRECT` on Linux, `FILE_FLAG_NO_BUFFERING` with write-through on Windows), as `FileReader` reads ([file_reader](format-file_reader.md)); the disk tier writes its entries through it (`docs/design/DISK-TIER.md`).

- A direct writer takes its alignment from the file system (`granule()`, from `statx` on Linux, the sector sizes on Windows, at least a page); a file system that does not take direct writes throws `DirectUnavailable` and leaves no file, as does a system without them.
- `write(offset, src, bytes)` writes the whole range, a direct write starting and ending on the granule from a page; a failed write, the disk full among them, throws naming the file and the system's reason.
- `sync()` flushes what was written to the disk through `core::sync_handle` ([file_sync](core-file_sync.md)) and `close()` closes the file; publishing it, by a rename, is the caller's.
