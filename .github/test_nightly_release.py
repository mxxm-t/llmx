#!/usr/bin/env python3
"""The nightly release's update and the image copies against a stand-in for GitHub and docker that answers some calls with HTTP 500 (docs/RELEASE.md, The nightly channel)."""
import hashlib
import json
import os
import re
import subprocess
import tempfile
import textwrap
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
COMMIT = "c" * 40
# Installed as gh, docker and sleep; its state is state.json, whose faults count down the calls that still fail.
STAND_IN = r'''#!/usr/bin/env -S python3 -IS
import hashlib, json, os, re, sys
name, args = os.path.basename(sys.argv[0]), sys.argv[1:]
path = os.environ["STAND_IN"]
state = json.load(open(path))


def end(code=0, text=""):
    json.dump(state, open(path, "w"))
    if text:
        print(text, file=sys.stderr)
    sys.exit(code)


def fault(point):
    for fault in state["faults"]:
        if fault[1] and re.search(fault[0], point):
            fault[1] -= 1
            end(1, "HTTP 500 (" + point + ")")


def add(file):
    data = open(file, "rb").read()
    state["next_id"] += 1
    state["assets"][os.path.basename(file)] = {
        "apiUrl": "https://api.github.com/repos/o/r/releases/assets/%d" % state["next_id"], "state": "uploaded",
        "size": len(data) + state["grown"], "digest": "sha256:" + hashlib.sha256(data).hexdigest()}


def option(flag):
    return args[args.index(flag) + 1]


line = name + " " + " ".join(args)
state["calls"].append(line)
if name == "sleep":
    end()
fault(line)
if name == "docker":
    if args[:3] == ["buildx", "imagetools", "inspect"]:
        print('"sha256:copy"')
    end()
if args[0] == "api":
    method = option("-X") if "-X" in args else "GET"
    url = next(a for a in args[1:] if a.startswith(("repos/", "https://")))
    fields = dict(a.split("=", 1) for a in args if re.match(r"\w+=", a))
    if "/git/ref" in url:
        if (method == "POST") == (state["tag"] is not None):
            end(1, "HTTP 422")
        state["tag"] = fields.get("sha", state["tag"])
        end()
    held = [n for n, a in state["assets"].items() if a["apiUrl"] == url]
    if method != "PATCH" or not held or fields["name"] in state["assets"]:
        end(1, "HTTP 422")
    state["assets"][fields["name"]] = state["assets"].pop(held[0])
    fault("renamed " + fields["name"])
    end()
verb, files = args[1], [a for a in args[2:] if os.path.isfile(a) and a != "notes.md"]
if verb == "create":
    if state["notes"] is not None:
        end(1, "HTTP 422")
elif state["notes"] is None:
    end(1, "release not found")
if verb == "view":
    if "--jq" in args:
        form = option("--jq").split("|", 1)[1].strip() if "|" in option("--jq") else r"\(.name)"
        for n, a in state["assets"].items():
            print(re.sub(r"\\\(\.(\w+)\)", lambda m: str(dict(a, name=n)[m[1]]), form.strip('"')))
elif verb == "upload":
    for file in files:
        # As gh does it, --clobber takes the old file away before the new one is there.
        if state["assets"].pop(os.path.basename(file), None) and "--clobber" not in args:
            end(1, "already exists")
        fault("upload " + os.path.basename(file))
        add(file)
elif verb == "delete-asset":
    if state["assets"].pop(args[3], None) is None:
        end(1, "asset not found")
    fault("deleted " + args[3])
elif verb in ("edit", "create"):
    for file in files:
        add(file)
    state["notes"] = open("notes.md").read()
else:
    end(2, "unknown: " + line)
end()
'''
NEW = {"SHA256SUMS": b"new sums", "llmx-nightly-a.zip": b"new a", "llmx-nightly-b.zip": b"new b", "llmx.pub": b"key"}
OLD = {"SHA256SUMS": b"old sums", "llmx-nightly-a.zip": b"old a", "llmx-nightly-gone.zip": b"gone", "llmx.pub": b"key"}


def digest(data):
    return "sha256:" + hashlib.sha256(data).hexdigest()


class Case(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.work = Path(temporary.name)
        for name in ("gh", "docker", "sleep"):
            program = self.work / "bin" / name
            program.parent.mkdir(exist_ok=True)
            program.write_text(STAND_IN, encoding="utf-8")
            program.chmod(0o755)

    def run_with(self, command, faults, **state):
        path = self.work / "state.json"
        path.write_text(json.dumps({"faults": faults, "calls": [], "assets": {}, "next_id": 100, "tag": None, "notes": None, "grown": 0, **state}))
        env = dict(os.environ, PATH=f"{self.work / 'bin'}{os.pathsep}{os.environ['PATH']}", STAND_IN=str(path), GITHUB_REPOSITORY="o/r", GITHUB_SHA=COMMIT)
        for secret in ("COSIGN_PRIVATE_KEY", "DOCKERHUB_TOKEN"):
            env.pop(secret, None)
        env.update(DOCKERHUB_USERNAME="hub", DOCKERHUB_TOKEN="fixture")
        result = subprocess.run(["bash", "-e", *command], cwd=self.work, env=env, capture_output=True, text=True, timeout=120)
        self.output = result.stdout + result.stderr
        self.state = json.loads(path.read_text())
        self.pauses = [int(call.split()[1]) for call in self.state["calls"] if call.startswith("sleep ")]
        return result.returncode


class NightlyRelease(Case):
    def update(self, faults=(), held=OLD, **state):
        for folder in ("tools", "docker"):
            (self.work / folder).symlink_to(ROOT / folder)
        (self.work / "CHANGELOG.md").symlink_to(ROOT / "CHANGELOG.md")
        (self.work / "dist").mkdir()
        for name, data in NEW.items():
            (self.work / "dist" / name).write_bytes(data)
        workflow = (ROOT / ".github/workflows/nightly.yml").read_text(encoding="utf-8")
        step = re.search(r"- name: Update the release\n.*?run: \|\n((?: {10}.*\n|\n)+)", workflow, re.S).group(1)
        (self.work / "step.sh").write_text(re.sub(r"\$\{\{.*?\}\}", "fixture", textwrap.dedent(step)), encoding="utf-8")
        if held is not None:
            state = {"tag": "old", "notes": "old", **state}
            state["assets"] = {name: {"apiUrl": f"https://api.github.com/repos/o/r/releases/assets/{i}", "state": "uploaded", "size": len(data), "digest": digest(data)}
                               for i, (name, data) in enumerate(held.items())}
        return self.run_with(["step.sh"], [list(fault) for fault in faults], **state)

    def assert_holds(self, files):
        self.assertEqual({name: asset["digest"] for name, asset in self.state["assets"].items()}, {name: digest(data) for name, data in files.items()}, self.output)

    def assert_new(self, code):
        self.assertEqual(code, 0, self.output)
        self.assert_holds(NEW)
        self.assertEqual(self.state["tag"], COMMIT)
        self.assertIn(COMMIT, self.state["notes"])

    def assert_old_files(self):
        for name, data in OLD.items():
            self.assertEqual(self.state["assets"].get(name, {}).get("digest"), digest(data), name)

    def assert_old(self):
        self.assert_old_files()
        self.assertEqual((self.state["tag"], self.state["notes"]), ("old", "old"))

    def test_update(self):
        self.assert_new(self.update())
        self.assertEqual(self.pauses, [])

    def test_first_run_creates_the_release(self):
        self.assert_new(self.update(held=None))

    def test_a_failed_upload_is_tried_again(self):
        self.assert_new(self.update([(r"^upload .*SHA256SUMS", 2)]))
        self.assertEqual(self.pauses, [30, 60])

    def test_a_red_step_leaves_every_old_file(self):
        self.assertNotEqual(self.update([(r"^upload .*SHA256SUMS", 99)]), 0)
        self.assertEqual(self.pauses, [30, 60, 90, 120])
        self.assert_old()

    def test_a_rename_that_never_works_leaves_every_old_file(self):
        self.assertNotEqual(self.update([(r"-X PATCH .*releases/assets", 99)]), 0)
        self.assertEqual(self.pauses, [30, 60, 90, 120])
        self.assert_old_files()

    def test_a_try_goes_on_between_the_two_renames(self):
        left = {"old-SHA256SUMS": b"older sums", **OLD}
        self.assert_new(self.update([(r"^renamed old-SHA", 1), (r"^renamed SHA", 1)], held=left))
        self.assertEqual(self.pauses, [30, 60])

    def test_a_file_of_another_size_is_red(self):
        self.assertNotEqual(self.update(grown=1), 0)
        self.assert_old()

    def test_a_first_run_with_a_file_of_another_size_is_red(self):
        self.assertNotEqual(self.update(held=None, grown=1), 0)

    def test_every_other_call_may_fail(self):
        # A call can also fail after GitHub has done its work.
        for point in (r"release view", r"release edit", r"git/ref", r"-X PATCH .*releases/assets", r"^renamed old-SHA", r"^renamed SHA", r"release delete-asset", r"^deleted old-SHA", r"^deleted .*gone"):
            with self.subTest(point):
                self.setUp()
                self.assert_new(self.update([(point, 1)]))
                self.assertEqual(self.pauses, [30])


class ImageCopies(Case):
    SOURCES = [f"{target}=sha256:{target}" for target in ("vulkan", "rocm7", "rocm10", "chat")]

    def tag(self, faults=()):
        return self.run_with([str(ROOT / "docker/release/images.sh"), "tag", "nightly", "hub", *self.SOURCES], [list(fault) for fault in faults])

    def test_a_failed_copy_is_tried_again(self):
        for point in (r"create -t ghcr\S+rocm10", r"create -t docker\S+rocm10", r"inspect docker\S+rocm10"):
            with self.subTest(point):
                self.assertEqual(self.tag([(point, 2)]), 0, self.output)
                self.assertEqual(self.pauses, [30, 60])
                copies = [call for call in self.state["calls"] if "create -t" in call]
                self.assertEqual(len(set(copies)), 8)

    def test_a_copy_that_never_works_is_red(self):
        for point in (r"create -t ghcr\S+rocm10", r"create -t docker\S+rocm10", r"inspect docker\S+rocm10"):
            with self.subTest(point):
                self.assertNotEqual(self.tag([(point, 99)]), 0)
                self.assertEqual(self.pauses, [30, 60, 90, 120])


if __name__ == "__main__":
    unittest.main()
