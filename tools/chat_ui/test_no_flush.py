"""Chat databases opened by a test do not flush: a commit that waits on a slow disk would use up the test's own time limit."""
import os
import tempfile
import unittest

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
