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
import sys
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


def error_message(exc):
    message = str(exc) or type(exc).__name__
    if isinstance(exc, subprocess.CalledProcessError) and exc.stderr:
        message += f": {exc.stderr.strip()[-1000:]}"
    return message


def finish_measurement(result, path):
    try:
        output = path.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        if result["status"] == "ok":
            result.update(status="error", error=f"Could not read measurement log: {exc}")
        return result
    offload = re.findall(r"offloaded\s+(\d+)\s*/\s*(\d+) layers to GPU", output)
    peak = re.search(r"^\s*(\d+)\s+maximum resident set size\b", output, re.MULTILINE)
    result.update(offloaded_layers=int(offload[-1][0]) if offload else None,
                  peak_rss_bytes=int(peak[1]) if peak and int(peak[1]) > 0 else None)
    if result["status"] == "error" and output:
        print(output[-3000:], file=sys.stderr, flush=True)
    return result


def finite_float(value):
    number = float(value)
    return number if math.isfinite(number) else None


def microbench(model, ngl, workdir):
    stderr = workdir / f"bench-{ngl}.log"
    cmd = ["/usr/bin/time", "-l", "llama-bench", "-m", model, "-ngl", str(ngl), "-t", str(THREADS),
           "-p", "32", "-n", "32", "-r", "3", "-o", "json", "-v"]
    if ngl == 0:
        cmd += ["--device", "none"]
    result = {"tests": []}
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
        if stdout.strip():
            for row in json.loads(stdout, parse_float=finite_float, parse_constant=lambda _: None):
                if (row["n_prompt"], row["n_gen"]) not in ((32, 0), (0, 32)):
                    raise BenchmarkError("Expected llama-bench pp32 and tg32 rows")
                rate = row["avg_ts"]
                if rate is None or not math.isfinite(rate) or rate <= 0:
                    raise BenchmarkError("Missing positive llama-bench throughput")
                # Keep measurements and build/backend attribution, omitting local paths.
                test = {key: row[key] for key in ("n_prompt", "n_gen", "avg_ts")}
                test.update({key: row[key] for key in ("stddev_ts", "samples_ts", "build_commit",
                                                       "build_number", "backends", "gpu_info") if key in row})
                result["tests"].append(test)
        if proc.returncode:
            raise BenchmarkError(f"llama-bench exited {proc.returncode}")
        if {(row["n_prompt"], row["n_gen"]) for row in result["tests"]} != {(32, 0), (0, 32)}:
            raise BenchmarkError("Expected llama-bench pp32 and tg32 rows")
        result["status"] = "ok"
    except Exception as exc:
        result.update(status="error", error=error_message(exc))
    return finish_measurement(result, stderr)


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
            event = json.loads(payload, parse_float=finite_float, parse_constant=lambda _: None)
            if event.get("content") and first_token_ms is None:
                first_token_ms = (received - started) * 1000
            if event.get("stop") is True:
                terminal = event
                break
    if terminal is None or first_token_ms is None:
        raise BenchmarkError("Completion stream did not contain a nonempty token and a terminal event")
    timings = terminal["timings"]
    rate = timings["predicted_per_second"]
    if rate is None or not math.isfinite(rate) or rate <= 0:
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
    result = {"cases": {}}
    try:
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
    except Exception as exc:
        result.update(status="error", error=error_message(exc))
    finish_measurement(result, stderr)
    if result["status"] == "ok" and result["peak_rss_bytes"] is None:
        result.update(status="error", error="Missing maximum resident set size from /usr/bin/time -l")
    return result


def sysctl(key):
    return subprocess.check_output(["/usr/sbin/sysctl", "-n", key], text=True).strip()


def probe_metal(requested):
    if requested in ("unavailable", "probe_failed"):
        return requested, "Metal probe status supplied by caller"
    try:
        swift = subprocess.run(["swift", "scripts/probe-metal.swift"], cwd=ROOT, check=True,
                               capture_output=True, text=True, timeout=60)
        markers = re.findall(r"^metal=(available|unavailable)$", swift.stdout, re.MULTILINE)
        if len(markers) != 1:
            raise BenchmarkError("Swift Metal probe returned no unique status")
        if markers[0] == "unavailable":
            return "unavailable", "Metal device or command execution unavailable"
        devices = subprocess.run(["llama-server", "--list-devices"], check=True, capture_output=True,
                                 text=True, timeout=30)
        if not re.search(r"^[ \t]*(?:Metal|MTL)\d*[ \t]*:", devices.stdout + "\n" + devices.stderr,
                         re.IGNORECASE | re.MULTILINE):
            return "unavailable", "llama-server did not list a Metal device"
    except (BenchmarkError, OSError, ValueError, subprocess.SubprocessError) as exc:
        return "probe_failed", error_message(exc)
    return "available", None


def run(args):
    output = ROOT / "results" / args.runner / f"{args.model}.json"
    result = {"schema_version": 1, "runner": args.runner, "model": args.model,
              "benchmark_commit": os.getenv("GITHUB_SHA"), "metal": "unknown", "metal_probe": "not_run",
              "threads": THREADS, "modes": {}}
    phase = "load_manifest"
    try:
        spec = load_json(ROOT / "models.yaml")[args.model]
        phase = "load_template"
        profile = result["model_profile"] = load_json(ROOT / "templates" / (spec["template"] + ".json"))
        phase = "inspect_hardware"
        hardware = result["hardware"] = {"arch": platform.machine(), "macos": platform.mac_ver()[0],
                                         "logical_cpus": os.cpu_count(), "image_version": os.getenv("ImageVersion")}
        if hardware["arch"] != "arm64":
            raise BenchmarkError("This benchmark requires macOS arm64")
        hardware["cpu"] = sysctl("machdep.cpu.brand_string")
        hardware["memory_bytes"] = int(sysctl("hw.memsize"))
        print(f"Hardware: {json.dumps(hardware)}", flush=True)
        if args.install_llama_cpp:
            phase = "install_llama_cpp"
            subprocess.run(["brew", "install", "llama.cpp"], check=True)
        phase = "check_llama_cpp"
        if not all(shutil.which(tool) for tool in ("curl", "llama-bench", "llama-server")):
            raise BenchmarkError("The runner requires curl, llama-bench, and llama-server")
        version = subprocess.run(["llama-server", "--version"], capture_output=True, text=True, check=True)
        result["llama_cpp_version"] = (version.stdout + version.stderr).strip()
        phase = "probe_metal"
        probe, reason = probe_metal(args.metal)
        result.update(metal_probe=probe, metal_probe_reason=reason,
                      metal="available" if probe == "available" else "unavailable")
        print(f"Metal probe: {probe}" + (f" ({reason})" if reason else ""), flush=True)
        phase = "resolve_weight"
        result["weight"] = resolve_weight(spec)
        phase = "download_weight"
        with tempfile.TemporaryDirectory(prefix="mt-bench-", dir=os.getenv("RUNNER_TEMP")) as directory:
            workdir = Path(directory)
            model = download(result["weight"], workdir)
            result["weight"]["verified"] = True
            modes = [("cpu", 0)]
            if result["metal"] == "available":
                modes.append(("metal", 99))
            for name, ngl in modes:
                mode = result["modes"][name] = {"requested_gpu_layers": ngl, "status": "error"}
                phase = f"{name}.microbench"
                mode["microbench"] = microbench(model, ngl, workdir)
                phase = f"{name}.translation"
                mode["translation"] = translate_sentences(model, ngl, workdir, profile)
                bench, translated = mode["microbench"], mode["translation"]
                phase = f"{name}.validate_backend"
                if bench["status"] == translated["status"] == "ok":
                    offloads = [part["offloaded_layers"] or 0 for part in (bench, translated)]
                    valid_backend = all(offloads) if ngl else not any(offloads)
                    if valid_backend:
                        mode["status"] = "ok"
                    else:
                        mode["error"] = "Requested backend not confirmed by layer offload logs"
            phase = "cleanup_weight"
        result["status"] = "error" if any(mode["status"] == "error" for mode in result["modes"].values()) else "ok"
    except OptionalWeightUnavailable as exc:
        result.update(status="skipped", phase=phase, reason=str(exc))
    except (Exception, KeyboardInterrupt) as exc:
        result.update(status="error", phase=phase, error=error_message(exc))
    finally:
        if result["metal"] == "unavailable":
            result["modes"]["metal"] = {"status": "unavailable", "reason": result["metal_probe_reason"]}
        if result["metal_probe"] == "probe_failed" and result.get("status") != "error":
            result.update(status="error", phase="probe_metal", error=result["metal_probe_reason"])
        output.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(result, indent=2, allow_nan=False) + "\n"
        with tempfile.NamedTemporaryFile("w", dir=output.parent, encoding="utf-8", delete=False) as file:
            pending = Path(file.name)
            try:
                file.write(payload)
                file.close()
                pending.replace(output)
            finally:
                pending.unlink(missing_ok=True)
        print(f"{result.get('status', 'interrupted')}: {output.relative_to(ROOT)}", flush=True)
        if "error" in result:
            print(f"error [{result['phase']}]: {result['error']}", file=sys.stderr, flush=True)
        for name, mode in result["modes"].items():
            for step in ("microbench", "translation"):
                if error := mode.get(step, {}).get("error"):
                    print(f"error [{name}.{step}]: {error}", file=sys.stderr, flush=True)
            if error := mode.get("error"):
                print(f"error [{name}.validate_backend]: {error}", file=sys.stderr, flush=True)
    return int(result["status"] == "error")


def main():
    parser = argparse.ArgumentParser(description="Run a single macOS GGUF translation benchmark")
    commands = parser.add_subparsers(dest="command", required=True)
    plan = commands.add_parser("matrix")
    plan.add_argument("--models", required=True)
    plan.add_argument("--macos-26", action="store_true")
    benchmark = commands.add_parser("run")
    benchmark.add_argument("--model", required=True)
    benchmark.add_argument("--runner", choices=("macos-15", "macos-26", "local"), required=True)
    benchmark.add_argument("--metal", choices=("auto", "available", "unavailable", "probe_failed"), default="auto")
    benchmark.add_argument("--install-llama-cpp", action="store_true")
    args = parser.parse_args()
    if args.command == "matrix":
        # The manifest uses the JSON subset of YAML to keep CI dependency-free.
        return matrix(args, load_json(ROOT / "models.yaml"))
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]*", args.model):
        benchmark.error("--model must be an ID from models.yaml")
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
