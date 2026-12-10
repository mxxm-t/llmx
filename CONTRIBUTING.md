# Contributing to llmx

llmx is a dependency-free LLM inference runtime in C++: it reads GGUF and safetensors files and runs them on the CPU, Vulkan, ROCm and (in development) CUDA, on one GPU or split over several.
Every change is held to two external gates: output matches the Hugging Face reference, and speed is measured, never assumed.

Talk to us in GitHub issues and pull requests, or in the `#llmx` channel of the [gfx906 Discord](https://discord.gg/YUFgjB6bx), where you can also message the maintainer, `mxxm3679`.

## Ways to help

- Write code: a fix, a quantization format, a model architecture, a kernel or a backend.
- Run llmx on your GPU and report the results, especially on cards we do not have (Hardware contributions, below).
- Offer remote access to a GPU we cannot test on.
- Report a bug or a wrong output.

## Code contributions

Check [ROADMAP](docs/ROADMAP.md) and [STATUS](docs/STATUS.md) first, and open an issue before large work so it fits the plan and nobody else is already on it.

Build and test ([BUILD](docs/BUILD.md) has every platform and backend, [TESTS](docs/TESTS.md) what each test checks; on Windows `build.bat` writes `llmx.exe` to the repo root and the suite takes it with `--exe ./llmx.exe`):

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure
python tests/run_tests.py --exe build/llmx --no-perf-floor                     # build/Release/llmx.exe on Windows
python tests/run_tests.py --exe build/llmx --no-perf-floor --device vulkan:0   # or rocm:0
```

The rules that matter most ([AGENTS](AGENTS.md) has all of them):

- No external dependencies.
- Correctness is the Hugging Face reference, not agreement with llmx itself ([PRECISION](docs/PRECISION.md)).
- A speed claim comes with before and after numbers on real prompts, the exact command and the hardware.
- A bug fix lands its failing test first.
- A new flag is described in [USAGE](docs/USAGE.md) and in `llmx --help`.
- ASCII only; comments short and only where the code needs them.

### What you run and what the maintainers run

You need no GPU to contribute.
Run what your hardware allows, and write "could not run (needs maintainer)" in the pull request for the rest; that is accepted, a skipped step that is not mentioned is not.

| You run | The maintainers run |
|---|---|
| Build, CPU CTest, the CPU suite (`python tests/run_tests.py --exe ... --no-perf-floor`) | The MI50 and Radeon VII device gates and the suite on each device |
| Tiny fixtures and the Hugging Face reference checks your machine can run (Hugging Face reference, below) | Speed gates against the reference runtime, and the 16k-token long-context checks on devices |
| Speed on your own hardware, with the command | The hosted CI run, and landing the change on `main` |

### Where to start

- **A new model architecture:** open an issue first; the design page and the reference to check against are agreed there.
  Then follow [ADDING-AN-ARCHITECTURE](docs/ADDING-AN-ARCHITECTURE.md).
- **A new quantization format:** open an issue, then follow [ADDING-A-QUANT](docs/ADDING-A-QUANT.md).
- **A kernel or speed change:** [DEVICE-TUNING](docs/DEVICE-TUNING.md).
- **A fix or a smaller change:** a branch and a pull request, with a test that fails without the fix.

### Hugging Face reference

Correctness is checked against Hugging Face `transformers` run in float32 with eager attention.
The suite itself needs no Python packages beyond the standard library and numpy, and no network: it reads goldens committed under `tests/data`.
Only generating a new golden needs the reference, in its own virtual environment, as [gen_baseline.py](tools/gen_baseline.py) states:

```sh
python -m venv hf-env
hf-env/bin/pip install "numpy<2.3" torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu   # hf-env\Scripts\pip on Windows
hf-env/bin/pip install transformers==4.55.2 tokenizers huggingface_hub
```

Qwen 3.5 family goldens use transformers 5.17.0 (versions in `tools/gen_baseline.py`; [ASSETS](docs/ASSETS.md) has the other pinned environments).
Weights of the gate models come from `python tools/fetch_test_models.py`, and a new family's weights from its Hugging Face repository.
When Hugging Face has no modeling code for the model, or the model is too big for your machine to run the reference, open an issue; the reference choice is the maintainers' decision.

Shape of a pull request: one feature per branch on current `main`, a failing test (for a fix) followed by the change, and its docs and a [CHANGELOG](CHANGELOG.md) line under Unreleased in the same change.
A new model starts from [ADDING-AN-ARCHITECTURE](docs/ADDING-AN-ARCHITECTURE.md), kernel and speed work from [DEVICE-TUNING](docs/DEVICE-TUNING.md).

## AI-assisted contributions

Code written with AI tools is welcome and is held to exactly the same gates as any other code.
The pull request template asks which model or tool you used (name and version, or "none") and what you ran, so maintainers can check it before merging.
You are responsible for the change as if you wrote it by hand: you can explain what the code does, which feature or fix it builds, and what it improves for people running llmx, with the measurements that show it.
Maintainers may add commits to your pull request or change it to fit llmx and merge it faster, or give feedback for you to act on instead.

## Hardware contributions

Today llmx is tested on AMD MI50 and Radeon VII cards, and CUDA runs on rented NVIDIA cards such as an RTX 3090 ([CUDA](docs/CUDA.md) says what has run).

**Report results from your card.** Open a "Hardware result" issue with the full output of:

```sh
llmx --version
python tools/fetch_test_models.py                                                   # optional, about 4 GB: models for the HF checks
python tests/run_tests.py --exe PATH/TO/llmx --no-perf-floor --device vulkan:0      # or rocm:0
llmx generate MODEL.gguf --file prompt.txt -n 128 --temp 0 --device vulkan:0        # speed on a real prompt
```

Use a real text of about 2,000 tokens as `prompt.txt`, and one of about 16,000 if the card holds it, and name the GPU, driver, operating system and model file.

**Offer remote access.** Open a "Hardware offer" issue naming the GPU, or message `mxxm3679` on Discord; access details are shared privately on Discord, never in the issue.

## Bug reports

Open a "Bug report" issue with the command, its full output, `llmx --version`, the model file and the GPU, driver and operating system.
The common errors are in [README](README.md#something-went-wrong).

## License

llmx is MIT licensed ([LICENSE](LICENSE)), and contributions are accepted under the same license.
By opening a pull request you confirm that you wrote the change or otherwise have the right to submit it, and you license it under the MIT License.
Once merged, that license cannot be withdrawn.
There is no CLA and no sign-off.
