# mac-local-mt-bench

Measure the time and memory needed to translate short sentences into English with local GGUF models on an entry-level arm64 Mac. The default target is the standard GitHub-hosted `macos-15` runner for public repositories. The workflow also accepts `macos-26` when that label is available. Each result records the actual CPU, memory, OS, runner image, benchmark commit, llama.cpp build, and GGUF identity. Runner hardware and Metal availability can vary.

## Run on GitHub

Open **Actions → macOS translation benchmark → Run workflow**. Enter `all` or a comma-separated list of IDs from [models.yaml](models.yaml). Enable `include_macos_26` to request the additional runner. The workflow starts one job per selected model and runner. Each job installs llama.cpp with Homebrew and probes Metal before loading a model.

```sh
gh workflow run bench.yml --ref main \
  -f models=hy-mt3-1.8b-q8_0,translategemma-4b-q4_k_m \
  -f include_macos_26=false

gh run list --workflow bench.yml --limit 5
gh run watch RUN_ID
gh run download RUN_ID --pattern 'bench-*' --dir results/downloaded
python3 scripts/summarize.py results/downloaded
```

Each job uploads `results/<runner>/<model>.json` as a `bench-<runner>-<model>` artifact. The JSON carries independent CPU and Metal status, per-sentence timings, failures, and relevant runtime metadata. If a benchmark phase fails, the script writes the data collected so far and exits nonzero. A sentence that reaches a generation or context limit is marked failed, and the completed measurements remain in a `partial` result. The summary omits timings for failed sentences and identifies them by length. An inaccessible or unmatched optional official Gemma 4 GGUF is reported as `skipped` with the reason. The matrix runs up to two jobs at once. The benchmark step has a 60-minute timeout inside a 70-minute job.

## Method

- The manifest selects one single-file GGUF per job. The downloader resolves an immutable Hugging Face revision, byte count, and LFS SHA256 before fetching it. A failed metadata request is retried for transient and authentication errors. For a known filename, Hugging Face's file HEAD response can also supply these values. Pre-pinned entries must also match their checked-in digests. After two failed Hugging Face downloads it tries the matching ModelScope path, with the same exact byte count and SHA256 checks before loading either source. The artifact records the source and any failed attempts. A download must fit within the smaller of current free space and the 14 GB budget, leaving 1 GB free. The job uses temporary storage and removes the weight when it finishes.
- `llama-bench` and `llama-server` run on CPU with `-ngl 0 --device none`. They run again with `-ngl 99` and the device ID from `llama-server --list-devices` when the Swift probe also completes a Metal command. The microbenchmark runs three timed repetitions of prompt processing and generation at 32 tokens. The benchmark confirms offload independently for both tools using loaded layer counts, per-layer Metal device assignments, or a nonempty Metal model buffer. When only buffer evidence is available, the layer count is unknown. When Metal is unavailable, both tools run on CPU only and the result records `"metal": "unavailable"`. If the probe itself fails, the CPU results are still collected, `metal_probe` records `probe_failed`, and the job exits nonzero.
- A fresh `llama-server` process serves three original Spanish sentences with exactly 10, 30, and 60 space-separated words. They are three independent requests to a single resident server for each usable backend. The client disables prompt cache reuse and sets a fixed seed for sampling. [Template profiles](templates/) link to the publishers and specify decoding, context, and any benchmark choices. Seed-X uses the model card's greedy option. Its benchmark caps are 88, 168, and 288 output tokens for the three lengths.
- **Load time** spans process launch to the first HTTP health response with `status: ok`, with runtime warmup disabled. The operating system's file cache can already be warm after checksum verification or earlier phases. **TTFT** spans the client request path to the first nonempty streaming text event. **End-to-end time** ends at the terminal event. Both include prompt rendering and loopback overhead and use the already loaded model. Generation rate is reported by llama.cpp. A request that reaches the generation or context limit is flagged.
- **Peak RSS** is the macOS maximum resident set size from `/usr/bin/time -l`, reported in bytes for each microbench process and each translation server's lifetime. RSS covers process-resident memory and has limited visibility into GPU driver or wider system allocations. The sample measures latency and resource usage for one language direction and three sentences. Translation quality requires a separate evaluation.

## Reproduce on an arm64 Mac

Use Python 3.11 or later and a Homebrew llama.cpp build with `llama-bench` and `llama-server`. For comparisons, match the recorded build, runner resources, and GGUF revision and digest. Entries without a checked-in revision and digest follow the public repo at the start of each job. Copy the recorded revision, file, and digest into `models.yaml` to rerun those exact bytes.

```sh
brew install llama.cpp
python3 scripts/bench.py run --runner local --model hy-mt3-1.8b-q8_0
python3 scripts/summarize.py results/local
```

To validate the workflow and Python syntax without downloading a model, run `actionlint .github/workflows/bench.yml` and `python3 -m py_compile scripts/bench.py scripts/summarize.py`.

## Licensing

The scaffold and the original [benchmark sentences](templates/sentences.json) are provided under the [MIT License](LICENSE). No external text dataset is used. Model weights are fetched from their public repositories and are governed by their respective publisher and distributor terms. See the pinned or resolved Hugging Face weight source in each result and the model cards linked from [templates](templates/), including [Tencent Hy-MT3's Apache 2.0 terms](https://huggingface.co/tencent/Hy-MT3-7B-GGUF/blob/main/LICENSE.txt), [Qwen3.5's license](https://huggingface.co/Qwen/Qwen3.5-4B), [Gemma 4's Apache 2.0 terms](https://gemma.ai/resources/apache-2/), [TranslateGemma's Gemma Terms](https://gemma.ai/resources/terms/), and [Seed-X's OpenMDW license](https://huggingface.co/ByteDance-Seed/Seed-X-PPO-7B/blob/main/LICENSE). The repository and benchmark artifacts contain no weights.
