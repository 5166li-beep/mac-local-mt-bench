# mac-local-mt-bench

Measure the time and memory needed to translate short sentences into English with local GGUF models on an entry-level arm64 Mac. The default target is the standard GitHub-hosted `macos-15` runner for public repositories. The workflow also accepts `macos-26` when that label is available. Each result records the actual CPU, memory, OS, runner image, benchmark commit, llama.cpp build, and GGUF identity. Runner hardware and Metal availability can vary.

## Run on GitHub

Open **Actions → macOS translation benchmark → Run workflow**. Enter `all` or a comma-separated list of IDs from [models.yaml](models.yaml). Enable `include_macos_26` to request the additional runner. The workflow starts one job per selected model and runner. Each job probes Metal and installs llama.cpp with Homebrew.

```sh
gh workflow run bench.yml --ref main \
  -f models=hy-mt3-1.8b-q8_0,translategemma-4b-q4_k_m \
  -f include_macos_26=false

gh run list --workflow bench.yml --limit 5
gh run watch RUN_ID
gh run download RUN_ID --pattern 'bench-*' --dir results/downloaded
python3 scripts/summarize.py results/downloaded
```

Each job uploads `results/<runner>/<model>.json` as a `bench-<runner>-<model>` artifact. The JSON carries independent CPU and Metal status, per-sentence timings, failures, and relevant runtime metadata. A failed job can still produce a partial result. An inaccessible optional official Gemma 4 GGUF is reported as `skipped`.

## Method

- The manifest selects one single-file GGUF per job. The downloader resolves an immutable Hugging Face revision and the file's LFS SHA256 before fetching it. Pre-pinned entries must also match their checked-in digests. The runner verifies the exact byte count and hashes the downloaded file before loading it. A download must fit within the smaller of current free space and the 14 GB budget, leaving 1 GB free. The job uses temporary storage and removes the weight when it finishes.
- `llama-bench` runs once with `-ngl 0` and once with `-ngl 99`. Each command runs three timed repetitions of prompt processing and generation at 32 tokens. CPU is selected explicitly for the first command. The JSON records whether the requested layer offload occurred. When the Swift probe finds no Metal device, the `-ngl 99` microbench is still attempted and the Metal translation timings are skipped. Treat any rates in that row as measurements of the attempted configuration. The layer count and mode status identify confirmed offload.
- A fresh `llama-server` process serves three original Spanish sentences with exactly 10, 30, and 60 space-separated words. They are three independent requests to a single resident server for each usable backend. The client disables prompt cache reuse and sets a fixed seed for sampling. [Template profiles](templates/) link to the publishers and specify decoding, context, and any benchmark choices. Seed-X uses the model card's greedy option because this runner uses llama.cpp.
- **Load time** spans process launch to the first HTTP health response with `status: ok`, with runtime warmup disabled. The operating system's file cache can already be warm after checksum verification or earlier phases. **TTFT** spans the client request path to the first nonempty streaming text event. **End-to-end time** ends at the terminal event. Both include prompt rendering and loopback overhead and use the already loaded model. Generation rate is reported by llama.cpp. A request that reaches the generation or context limit is flagged.
- **Peak RSS** is the macOS maximum resident set size from `/usr/bin/time -l`, reported in bytes for each microbench process and each translation server's lifetime. RSS covers process-resident memory and has limited visibility into GPU driver or wider system allocations. The sample measures latency and resource usage for one language direction and three sentences. Translation quality requires a separate evaluation.

## Reproduce on an arm64 Mac

Use Python 3.11 or later and a Homebrew llama.cpp build with `llama-bench` and `llama-server`. For comparisons, match the recorded build, runner resources, and GGUF revision and digest. Entries without a checked-in revision and digest follow the public repo at the start of each job. Copy the recorded revision, file, and digest into `models.yaml` to rerun those exact bytes.

```sh
brew install llama.cpp
system_profiler SPHardwareDataType
metal=$(swift -e 'import Metal; print(MTLCreateSystemDefaultDevice() == nil ? "unavailable" : "available")')
python3 scripts/bench.py run --runner local --model hy-mt3-1.8b-q8_0 --metal "$metal"
python3 scripts/summarize.py results/local
```

To validate the workflow and Python syntax without downloading a model, run `actionlint .github/workflows/bench.yml` and `python3 -m py_compile scripts/bench.py scripts/summarize.py`.

## Licensing

The scaffold and the original [benchmark sentences](templates/sentences.json) are provided under the [MIT License](LICENSE). No external text dataset is used. Model weights are fetched from their public repositories and are governed by their respective publisher and distributor terms. See the pinned or resolved Hugging Face weight source in each result and the model cards linked from [templates](templates/), including [Tencent Hy-MT3's Apache 2.0 terms](https://huggingface.co/tencent/Hy-MT3-7B-GGUF/blob/main/LICENSE.txt), [Qwen3.5's license](https://huggingface.co/Qwen/Qwen3.5-4B), [Gemma 4's Apache 2.0 terms](https://gemma.ai/resources/apache-2/), [TranslateGemma's Gemma Terms](https://gemma.ai/resources/terms/), and [Seed-X's OpenMDW license](https://huggingface.co/ByteDance-Seed/Seed-X-PPO-7B/blob/main/LICENSE). The repository and benchmark artifacts contain no weights.
