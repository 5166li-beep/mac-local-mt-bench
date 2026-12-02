#!/usr/bin/env python3
import argparse
import hashlib
import json
import math
import os
import platform
import re
import shutil
import signal
import socket
import subprocess
import tempfile
import time
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import quote
from urllib.request import ProxyHandler, Request, build_opener, urlopen


ROOT = Path(__file__).resolve().parents[1]
THREADS = 3
DISK_BUDGET = 14_000_000_000
DISK_RESERVE = 1_000_000_000
LOCAL_HTTP = build_opener(ProxyHandler({}))


class BenchmarkError(Exception):
    pass


class OptionalWeightUnavailable(BenchmarkError):
    pass


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def matrix(args, models):
    selected = [model.strip() for model in args.models.split(",")]
    if selected == ["all"]:
        selected = list(models)
    if unknown := sorted(set(selected) - models.keys()):
        raise SystemExit(f"Unknown model ID(s): {', '.join(map(repr, unknown))}")
    runners = ["macos-15", "macos-26"] if args.macos_26 else ["macos-15"]
    print(json.dumps({"include": [
        {"runner": runner, "model": model}
        for runner in runners for model in dict.fromkeys(selected)
    ]}))


def resolve_weight(spec):
    base = "https://huggingface.co"
    repo = spec["repo"]
    requested_revision = spec.get("revision", "main")
    try:
        with urlopen(f"{base}/api/models/{repo}/revision/{requested_revision}?blobs=true",
                     timeout=60) as response:
            info = json.load(response)
    except HTTPError as exc:
        if spec.get("optional") and exc.code in (401, 403, 404):
            raise OptionalWeightUnavailable(f"Official GGUF repository inaccessible (HTTP {exc.code})") from exc
        raise
    if spec.get("optional") and info.get("gated"):
        raise OptionalWeightUnavailable("Official GGUF repository requires authenticated access")

    revision = info["sha"]
    if not re.fullmatch(r"[0-9a-f]{40}", revision) or revision != spec.get("revision", revision):
        raise BenchmarkError("Hugging Face revision does not match the requested revision")
    quant_suffix = re.compile(rf"(?:^|[-_.]){re.escape(spec['quant'])}\.gguf$", re.IGNORECASE)
    files = []
    for entry in info["siblings"]:
        name = entry["rfilename"]
        if spec.get("file"):
            matches = name == spec["file"]
        else:
            matches = quant_suffix.search(Path(name).name) and "mmproj" not in name.lower()
        if matches:
            files.append(entry)
    if not files and spec.get("optional"):
        raise OptionalWeightUnavailable("No matching official single-file GGUF was listed")
    if len(files) != 1:
        raise BenchmarkError(f"Expected exactly one matching GGUF, found {len(files)}")

    entry = files[0]
    lfs = entry.get("lfs") or {}
    sha256 = lfs.get("sha256", "")
    size = lfs.get("size") or entry.get("size")
    if not re.fullmatch(r"[0-9a-f]{64}", sha256) or sha256 != spec.get("sha256", sha256):
        raise BenchmarkError("Missing or mismatched GGUF SHA256 in Hugging Face file metadata")
    if not isinstance(size, int) or size <= 0:
        raise BenchmarkError("Missing positive GGUF byte count in Hugging Face file metadata")
    file = entry["rfilename"]
    return {"repo": repo, "revision": revision, "file": file, "sha256": sha256, "size_bytes": size,
            "url": f"{base}/{repo}/resolve/{revision}/{quote(file)}"}


def download(weight, workdir):
    size = weight["size_bytes"]
    free = shutil.disk_usage(workdir).free
    if size + DISK_RESERVE > min(DISK_BUDGET, free):
        raise BenchmarkError(f"Disk budget exceeded: {size} bytes required, {free} bytes free")
    model = workdir / "model.gguf"
    completed = subprocess.run(
        ["curl", "--disable", "--fail", "--silent", "--show-error", "--location", "--retry", "2",
         "--connect-timeout", "30", "--max-time", "900", "--max-filesize", str(size),
         "--proto", "=https", "--proto-redir", "=https", "--output", str(model), weight["url"]],
        check=False,
    )
    if completed.returncode:
        raise BenchmarkError(f"GGUF download failed (curl exit {completed.returncode})")
    if model.stat().st_size != size:
        raise BenchmarkError("Downloaded GGUF byte count differs from Hugging Face metadata")
    with model.open("rb") as handle:
        checksum = hashlib.file_digest(handle, "sha256").hexdigest()
    if checksum != weight["sha256"]:
        raise BenchmarkError("Downloaded GGUF failed SHA256 verification")
    return model.name


def read_log(path):
    return path.read_text(encoding="utf-8", errors="replace")


def log_metrics(path):
    output = read_log(path)
    offload = re.findall(r"offloaded\s+(\d+)\s*/\s*(\d+) layers to GPU", output)
    peak = re.search(r"^\s*(\d+)\s+maximum resident set size\b", output, re.MULTILINE)
    return {
        "offloaded_layers": int(offload[-1][0]) if offload else None,
        "peak_rss_bytes": int(peak[1]) if peak and int(peak[1]) > 0 else None,
    }


def microbench(model, ngl, workdir):
    stderr = workdir / f"bench-{ngl}.log"
    cmd = ["/usr/bin/time", "-l", "llama-bench", "-m", model, "-ngl", str(ngl), "-t", str(THREADS),
           "-p", "32", "-n", "32", "-r", "3", "-o", "json", "-v"]
    if ngl == 0:
        cmd += ["--device", "none"]
    result = {}
    try:
        with stderr.open("w") as log, subprocess.Popen(
            cmd, cwd=workdir, stdout=subprocess.PIPE, stderr=log, text=True, start_new_session=True,
        ) as proc:
            try:
                stdout, _ = proc.communicate(timeout=600)
            except BaseException:
                kill_group(proc, signal.SIGKILL)
                raise
        result["exit_code"] = proc.returncode
        if proc.returncode:
            raise BenchmarkError(f"llama-bench exited {proc.returncode}")
        rows = json.loads(stdout)
        if {(row["n_prompt"], row["n_gen"]) for row in rows} != {(32, 0), (0, 32)}:
            raise BenchmarkError("Expected llama-bench pp32 and tg32 rows")
        if any(not math.isfinite(row["avg_ts"]) or row["avg_ts"] <= 0 for row in rows):
            raise BenchmarkError("Missing positive llama-bench throughput")
        result["tests"] = [  # Keep measurements and build/backend attribution, omitting local paths.
            {key: row[key] for key in ("n_prompt", "n_gen", "avg_ts", "stddev_ts", "samples_ts",
                                       "build_commit", "build_number", "backends", "gpu_info") if key in row}
            for row in rows
        ]
        result["status"] = "ok"
    except (BenchmarkError, OSError, ValueError, KeyError, subprocess.TimeoutExpired) as exc:
        result.update(status="error", error=str(exc))
        print(read_log(stderr)[-3000:], flush=True)
    return result | log_metrics(stderr)


def request_json(base, route, value):
    data = json.dumps(value).encode("utf-8")
    return LOCAL_HTTP.open(Request(base + route, data=data, headers={"Content-Type": "application/json"}), timeout=120)


def translation(base, text, profile):
    started = time.perf_counter()
    prompt = profile["prompt"].format(text=text)
    if profile["mode"] == "chat":
        with request_json(base, "/apply-template", {
            "messages": [{"role": "user", "content": prompt}],
            "chat_template_kwargs": profile["chat_template_kwargs"], "add_generation_prompt": True,
        }) as response:
            prompt = json.load(response)["prompt"]
    if not prompt:
        raise BenchmarkError("The rendered prompt was empty")

    first_token_ms = None
    terminal = None
    with request_json(base, "/completion", profile["decoding"] | {
        "prompt": prompt, "stream": True, "cache_prompt": False, "seed": 42,
    }) as response:
        for line in response:
            received = time.perf_counter()
            if not line.startswith(b"data: "):
                continue
            payload = line[6:].strip()
            if payload == b"[DONE]":
                break
            event = json.loads(payload)
            if event.get("content") and first_token_ms is None:
                first_token_ms = (received - started) * 1000
            if event.get("stop") is True:
                terminal = event
                break
    if terminal is None or first_token_ms is None:
        raise BenchmarkError("Completion stream did not contain a nonempty token and a terminal event")
    timings = terminal["timings"]
    rate = timings["predicted_per_second"]
    if not math.isfinite(rate) or rate <= 0:
        raise BenchmarkError("Completion stream omitted a positive generation rate")
    generated = timings["predicted_n"]
    truncated = (terminal.get("truncated", False) or terminal.get("stopped_limit", False)
                 or terminal.get("stop_type") == "limit" or generated >= profile["decoding"]["n_predict"])
    return {
        "ttft_ms": first_token_ms, "end_to_end_ms": (received - started) * 1000,
        "generation_tok_s": rate, "prompt_tokens": timings["prompt_n"],
        "generated_tokens": generated, "stop_type": terminal.get("stop_type"), "truncated": truncated,
    }


def wait_ready(proc, base):
    deadline = time.monotonic() + 360
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise BenchmarkError(f"llama-server exited before readiness ({proc.returncode})")
        try:
            with LOCAL_HTTP.open(base + "/health", timeout=2) as response:
                if json.load(response)["status"] == "ok":
                    return
        except OSError:
            pass
        time.sleep(0.2)
    raise BenchmarkError("llama-server did not become ready within 360 seconds")


def kill_group(proc, sig):
    try:
        os.killpg(proc.pid, sig)
    except ProcessLookupError:
        pass


def stop_server(proc, pidfile):
    if proc.poll() is None:
        try:
            os.kill(int(pidfile.read_text()), signal.SIGTERM)
        except (FileNotFoundError, ValueError):
            kill_group(proc, signal.SIGTERM)
        except ProcessLookupError:
            pass
    try:
        proc.wait(timeout=15)
    except subprocess.TimeoutExpired:
        kill_group(proc, signal.SIGKILL)
        proc.wait()


def translate_sentences(model, ngl, workdir, profile):
    stderr = workdir / f"server-{ngl}.log"
    pidfile = workdir / f"server-{ngl}.pid"
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    base = f"http://127.0.0.1:{port}"
    cmd = ["/usr/bin/time", "-l", "/bin/sh", "-c", 'printf "%s\\n" "$$" > "$1"; shift; exec "$@"',
           "llama-server-timed", str(pidfile), "llama-server", "--host", "127.0.0.1", "--port", str(port),
           "-m", model, "-ngl", str(ngl), "-t", str(THREADS), "--parallel", "1",
           "--ctx-size", str(profile["context"]), "--jinja", "--fit", "off", "--no-warmup", "--no-context-shift"]
    if ngl == 0:
        cmd += ["--device", "none", "--no-kv-offload"]
    result = {"cases": {}}
    try:
        with stderr.open("w") as log:
            started = time.perf_counter()
            proc = subprocess.Popen(cmd, cwd=workdir, stdout=log, stderr=log, start_new_session=True)
            try:
                wait_ready(proc, base)
                result["load_ms"] = (time.perf_counter() - started) * 1000
                for words, text in load_json(ROOT / "templates/sentences.json").items():
                    result["cases"][words] = translation(base, text, profile)
                if any(case["truncated"] for case in result["cases"].values()):
                    raise BenchmarkError("At least one translation reached a context or generation limit")
            finally:
                stop_server(proc, pidfile)
        result["status"] = "ok"
    except (BenchmarkError, OSError, ValueError, KeyError) as exc:
        result.update(status="error", error=str(exc))
        print(read_log(stderr)[-3000:], flush=True)
    result |= log_metrics(stderr)
    if result["status"] == "ok" and result["peak_rss_bytes"] is None:
        result.update(status="error", error="Missing maximum resident set size from /usr/bin/time -l")
    return result


def sysctl(key):
    return subprocess.check_output(["/usr/sbin/sysctl", "-n", key], text=True).strip()


def run(args, spec):
    profile = load_json(ROOT / "templates" / (spec["template"] + ".json"))
    output = ROOT / "results" / args.runner / f"{args.model}.json"
    result = {"schema_version": 1, "runner": args.runner, "model": args.model,
              "benchmark_commit": os.getenv("GITHUB_SHA"), "metal_probe": args.metal,
              "model_profile": profile, "threads": THREADS, "modes": {}}
    phase = "setup"
    try:
        result["hardware"] = {"arch": platform.machine(), "macos": platform.mac_ver()[0],
                              "cpu": sysctl("machdep.cpu.brand_string"), "logical_cpus": os.cpu_count(),
                              "memory_bytes": int(sysctl("hw.memsize")), "image_version": os.getenv("ImageVersion")}
        if result["hardware"]["arch"] != "arm64":
            raise BenchmarkError("This benchmark requires macOS arm64")
        if not all(shutil.which(tool) for tool in ("curl", "llama-bench", "llama-server")):
            raise BenchmarkError("The runner requires curl, llama-bench, and llama-server")
        version = subprocess.run(["llama-server", "--version"], capture_output=True, text=True, check=True)
        result["llama_cpp_version"] = (version.stdout + version.stderr).strip()
        phase = "resolve_weight"
        result["weight"] = resolve_weight(spec)
        phase = "download_weight"
        with tempfile.TemporaryDirectory(prefix="mt-bench-", dir=os.getenv("RUNNER_TEMP")) as directory:
            workdir = Path(directory)
            model = download(result["weight"], workdir)
            result["weight"]["verified"] = True
            phase = "benchmark"
            for name, ngl in (("cpu", 0), ("metal", 99)):
                mode = {"requested_gpu_layers": ngl, "microbench": microbench(model, ngl, workdir)}
                result["modes"][name] = mode
                if name == "metal" and args.metal != "available":
                    mode["status"] = "unavailable" if args.metal == "unavailable" else "error"
                    mode["translation"] = {"status": "skipped", "reason": f"Metal probe {args.metal}"}
                    continue
                mode["translation"] = translate_sentences(model, ngl, workdir, profile)
                bench, translated = mode["microbench"], mode["translation"]
                offloads = [part["offloaded_layers"] or 0 for part in (bench, translated)]
                valid_backend = all(offloads) if ngl else not any(offloads)
                if not valid_backend:
                    mode["error"] = "Requested backend not confirmed by layer offload logs"
                mode["status"] = "ok" if valid_backend and bench["status"] == translated["status"] == "ok" else "error"
        result["status"] = "ok" if all(mode["status"] != "error" for mode in result["modes"].values()) else "error"
    except OptionalWeightUnavailable as exc:
        result.update(status="skipped", phase=phase, reason=str(exc))
    except (BenchmarkError, OSError, KeyError, ValueError, subprocess.CalledProcessError) as exc:
        result.update(status="error", phase=phase, error=str(exc))
    finally:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(f"{result.get('status', 'interrupted')}: {output.relative_to(ROOT)}", flush=True)
    return int(result["status"] == "error")


def main():
    # The manifest uses the JSON subset of YAML to keep CI dependency-free.
    models = load_json(ROOT / "models.yaml")
    parser = argparse.ArgumentParser(description="Run a single macOS GGUF translation benchmark")
    commands = parser.add_subparsers(dest="command", required=True)
    plan = commands.add_parser("matrix")
    plan.add_argument("--models", required=True)
    plan.add_argument("--macos-26", action="store_true")
    benchmark = commands.add_parser("run")
    benchmark.add_argument("--model", choices=models, required=True)
    benchmark.add_argument("--runner", choices=("macos-15", "macos-26", "local"), required=True)
    benchmark.add_argument("--metal", choices=("available", "unavailable", "probe_failed"), required=True)
    args = parser.parse_args()
    if args.command == "matrix":
        return matrix(args, models)
    return run(args, models[args.model])


if __name__ == "__main__":
    raise SystemExit(main())
