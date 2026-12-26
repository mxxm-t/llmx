"""Chat databases opened by a test do not flush: a commit that waits on a slow disk would use up the test's own time limit."""
import os
import sqlite3
import tempfile
import unittest

_connect = sqlite3.connect


def connect(*args, **kwargs):
    db = _connect(*args, **kwargs)
    try:
        db.execute("PRAGMA synchronous=OFF")
    except sqlite3.DatabaseError:
        pass  # Not a database, or locked: the caller's first statement says so.
    return db


# Each test module that opens a Store imports this one, itself or through another, so it runs alone as it does in the whole list.
sqlite3.connect = connect


class NoFlushTests(unittest.TestCase):
    def test_a_store_opened_by_a_test_does_not_flush(self):
        from store import Store
        with tempfile.TemporaryDirectory() as directory:
            store = Store(os.path.join(directory, "chats.db"))
            try:
                self.assertEqual(store.db.execute("PRAGMA synchronous").fetchone()[0], 0)
            finally:
                store.close()


if __name__ == "__main__":
    unittest.main()
