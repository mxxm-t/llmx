## What and why

<!-- What this changes, what it builds or fixes, and what it improves for people running llmx. Link the issue it closes, if any. -->

## How it was checked

<!-- Paste the real commands and their output. "Not affected" is fine where it is true; say why. Write "could not run (needs maintainer)" for a check your hardware cannot run. -->

- **Tests:** <!-- which tests you added; a bug fix adds a test that fails without the fix -->
- **CTest and `python tests/run_tests.py`:** <!-- pass / fail, on CPU or which device -->
- **Correctness against the HF reference:** <!-- result, or "not affected" and why -->
- **Speed:** <!-- before -> after tok/s, the exact command, model file and hardware; or "not affected" -->

## Checklist

- [ ] Docs updated, including `docs/USAGE.md` for a new flag.
- [ ] A line under Unreleased in `CHANGELOG.md` if people running llmx will notice the change.
- [ ] I can explain what this code does, what it builds or fixes, and what it improves.

## AI assistance

- **Model or tool used:** <!-- name and version, or "none" -->
- **What you checked yourself:** <!-- for example: read the diff, ran the tests above, measured the speed -->
