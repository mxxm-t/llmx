"""Exercise main-push classification against real Git trees, and hold the two Linux ROCm jobs to every program, GPU target and check."""
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


SCRIPT = Path(__file__).with_name("ci_scope.py").resolve()


class MainPushScope(unittest.TestCase):
    def test_push_ranges(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)

            def git(*args):
                return subprocess.check_output(["git", *args], cwd=root, text=True).strip()

            def write(name):
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b"fixture\n")

            def commit():
                git("add", "-A")
                git("-c", "user.name=Fixture", "-c", "user.email=test@example.invalid",
                    "-c", "commit.gpgsign=false", "commit", "-qm", "fixture")
                return git("rev-parse", "HEAD")

            def check(start, end, companion):
                actual = subprocess.run([sys.executable, str(SCRIPT), start, end], cwd=root,
                                        capture_output=True, text=True, check=True).stdout.strip()
                self.assertEqual(actual, "companion=" + str(companion).lower(), (start, end))

            git("init", "-q")
            git("config", "core.autocrlf", "false")
            write("README.md")
            base = commit()
            write("docs/TESTS.md")
            docs = commit()
            check(base, docs, False)
            for number in range(305):
                write(f"tools/chat_ui/files/{number}")
            chat = commit()
            check(docs, chat, True)
            check(base, chat, True)
            check(chat, chat, False)
            check("0" * 40, chat, False)
            git("mv", "tools/chat_ui/files/0", "z-runtime.cpp")
            mixed = commit()
            check(chat, mixed, False)
            check(mixed, chat, False)
            check(base, mixed, False)
            write("tools/chat_ui_extra/file")
            write("tools/chat_ui/new")
            sibling = commit()
            check(mixed, sibling, False)
            write("docker/deploy/search.py")
            write("docker/up.sh")
            write("docker/compose.build.yaml")
            stack = commit()
            check(sibling, stack, True)
            write("CHANGELOG.md")
            write("tools/chat_ui/app.js")
            companion = commit()
            check(sibling, companion, True)
            write("docker/deploy_extra/test.py")
            check(sibling, commit(), False)
            write(".github/workflows/chat-workspace.yml")
            write("docker/deploy/test_stack.py")
            check(companion, commit(), False)


class RocmParts(unittest.TestCase):
    def setUp(self):
        workflow = (SCRIPT.parent / "workflows/ci.yml").read_text(encoding="utf-8")
        self.job = re.search(r"^  rocm-build:\n(.*?)^  [\w-]+:\n", workflow, re.M | re.S).group(1)

    def test_jobs_share_the_default_list(self):
        root = SCRIPT.parent.parent
        lists = re.findall(r'set\(LLMX_ROCM_DEFAULT_ARCHS "([^"]+)"\)', (root / "CMakeLists.txt").read_text(encoding="utf-8"))
        self.assertEqual(len(lists), 2, "the default lists of Windows and Linux")
        parts = re.findall(r"^ +archs: (\S+)$", self.job, re.M)
        self.assertEqual(len(parts), 2, "the job's two parts")
        self.assertEqual(sorted(";".join(parts).split(";")), sorted(lists[1].split(";")))

    def test_jobs_share_the_programs(self):
        self.assertEqual(sorted(re.findall(r"^ +target: (\S+)$", self.job, re.M)), ["llmx-outside-suite", "llmx-suite"])

    def test_every_part_runs_a_check(self):
        parts = re.findall(r"^ +- part: (\S+)$", self.job, re.M)
        self.assertEqual(len(parts), 2, "the job's two parts")
        self.assertEqual(set(re.findall(r"matrix\.part == '([^']*)'", self.job)), set(parts))


if __name__ == "__main__":
    unittest.main()
