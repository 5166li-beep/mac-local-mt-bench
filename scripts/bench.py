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
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener, urlopen


ROOT = Path(__file__).resolve().parents[1]
THREADS = 3
DISK_BUDGET = 14_000_000_000
DISK_RESERVE = 1_000_000_000
LOCAL_HTTP = build_opener(ProxyHandler({}))
HUGGING_FACE = "https://huggingface.co"
METAL_DEVICE = r"(?:Metal|MTL)\d*"


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


HF_HEAD = build_opener(NoRedirect())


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


def hf_metadata(url, *, head=False):
    for attempt in range(2):
        try:
            if head:
                with HF_HEAD.open(Request(url, method="HEAD"), timeout=30) as response:
                    return response.headers
            with urlopen(url, timeout=30) as response:
                return json.load(response)
        except HTTPError as exc:
            exc.close()
            if head and exc.code in (301, 302, 303, 307, 308):
                return exc.headers
            if attempt or (exc.code not in (401, 403, 429) and exc.code < 500):
                raise
        except (URLError, TimeoutError):
            if attempt:
                raise
        time.sleep(2)


def select_gguf(spec, info):
    quant_suffix = re.compile(rf"(?:^|[-_.]){re.escape(spec['quant'])}(?:[-_.]qat)?$", re.IGNORECASE)
    candidates, files, fixed_quant_files = [], [], []
    for entry in info["siblings"]:
        name = entry["rfilename"]
        stem = Path(name).stem
        if not name.lower().endswith(".gguf") or "mmproj" in name.lower():
            continue
        candidates.append(name)
        if re.search(r"-\d{5}-of-\d{5}$", stem, re.IGNORECASE):
            continue
        if spec.get("file"):
            matches = name == spec["file"]
        else:
            matches = quant_suffix.search(stem)
            if stem.casefold() in spec.get("fixed_quant_stems", ()):
                fixed_quant_files.append(entry)
        if matches:
            files.append(entry)
    files = files or fixed_quant_files
    if not files and spec.get("optional"):
        listing = ", ".join(candidates[:8]) or "(none)"
        raise OptionalWeightUnavailable(f"No matching official single-file GGUF was listed. GGUF files: {listing}")
    if len(files) != 1:
        raise BenchmarkError(f"Expected exactly one matching GGUF, found {len(files)}")
    return files[0]


def resolve_weight(spec):
    repo = spec["repo"]
    requested_revision = spec.get("revision", "main")
    metadata_source = "huggingface_api"
    try:
        try:
            info = hf_metadata(f"{HUGGING_FACE}/api/models/{repo}/revision/{requested_revision}?blobs=true")
        except (URLError, TimeoutError):
            file = spec.get("file") or spec.get("head_file")
            if not file:
                raise
            # Hugging Face exposes the LFS digest and size before redirecting to storage.
            headers = hf_metadata(f"{HUGGING_FACE}/{repo}/resolve/{requested_revision}/{quote(file)}", head=True)
            revision = headers.get("X-Repo-Commit", "")
            sha256 = headers.get("X-Linked-Etag", "").strip('"')
            size = int(headers.get("X-Linked-Size", "0"))
            metadata_source = "huggingface_head"
        else:
            if spec.get("optional") and info.get("gated"):
                raise OptionalWeightUnavailable("Official GGUF repository requires authenticated access")
            entry = select_gguf(spec, info)
            lfs = entry.get("lfs") or {}
            file, revision = entry["rfilename"], info["sha"]
            sha256 = lfs.get("sha256", "")
            size = lfs.get("size") or entry.get("size")
    except HTTPError as exc:
        if spec.get("optional") and exc.code in (401, 403, 404):
            raise OptionalWeightUnavailable(f"Official GGUF repository inaccessible (HTTP {exc.code})") from exc
        raise BenchmarkError(f"Hugging Face GGUF metadata unavailable (HTTP {exc.code})") from exc

    if not re.fullmatch(r"[0-9a-f]{40}", revision) or revision != spec.get("revision", revision):
        raise BenchmarkError("Hugging Face revision does not match the requested revision")
    if not re.fullmatch(r"[0-9a-f]{64}", sha256) or sha256 != spec.get("sha256", sha256):
        raise BenchmarkError("Missing or mismatched GGUF SHA256 in Hugging Face file metadata")
    if not isinstance(size, int) or size <= 0:
        raise BenchmarkError("Missing positive GGUF byte count in Hugging Face file metadata")
    mirror = spec.get("modelscope_repo", repo)
    return {"repo": repo, "revision": revision, "file": file, "sha256": sha256, "size_bytes": size,
            "metadata_source": metadata_source,
            "url": f"{HUGGING_FACE}/{repo}/resolve/{revision}/{quote(file)}",
            "mirror_url": f"https://modelscope.cn/models/{mirror}/resolve/master/{quote(file)}"}


def download(weight, workdir):
    size = weight["size_bytes"]
    free = shutil.disk_usage(workdir).free
    weight["free_disk_bytes"] = free
    if size + DISK_RESERVE > min(DISK_BUDGET, free):
        raise BenchmarkError(f"Disk budget exceeded: {size} bytes required, {free} bytes free")
    model = workdir / "model.gguf"
    attempts = weight["download_attempts"] = []
    for source, url in (("huggingface", weight["url"]), ("modelscope", weight["mirror_url"])):
        for attempt in range(2):
            completed = subprocess.run(
                ["curl", "--disable", "--fail", "--silent", "--show-error", "--location",
                 "--connect-timeout", "30", "--max-time", "480", "--max-filesize", str(size),
                 "--proto", "=https", "--proto-redir", "=https", "--write-out", "%{http_code}",
                 "--output", str(model), url],
                capture_output=True, text=True, check=False,
            )
            if completed.returncode:
                status = completed.stdout.strip()
                error = f"curl exit {completed.returncode}" + (f", HTTP {status}" if status.isdigit() else "")
            elif not model.exists() or model.stat().st_size != size:
                error = "byte count differs from Hugging Face metadata"
            else:
                with model.open("rb") as handle:
                    checksum = hashlib.file_digest(handle, "sha256").hexdigest()
                if checksum == weight["sha256"]:
                    weight.update(download_source=source, verified=True)
                    return model.name
                error = "SHA256 differs from Hugging Face metadata"
            attempts.append(f"{source}: {error}")
            model.unlink(missing_ok=True)
            if not attempt:
                time.sleep(2)
    raise BenchmarkError(f"GGUF download failed ({'; '.join(attempts)})")


def error_message(exc):
    message = str(exc) or type(exc).__name__
    if isinstance(exc, subprocess.CalledProcessError) and exc.stderr:
        message += f": {exc.stderr.strip()[-1000:]}"
    return message


def offload_evidence(output):
    offloads = re.findall(r"\boffloaded\s+(\d+)\s*/\s*(\d+)\s+layers?\s+to\s+"
                          rf"(?:GPU|{METAL_DEVICE})(?![\w-])", output, re.IGNORECASE)
    evidence = {"offloaded_layers": None, "offload_evidence": None}
    if offloads:
        loaded, total = map(int, offloads[-1])
        if loaded <= total:
            evidence.update(offloaded_layers=loaded, offloaded_layers_total=total, offload_evidence="layer_summary")
    else:
        assigned = set(re.findall(rf"\blayer\s+(\d+)\s+assigned to device\s+{METAL_DEVICE}\b",
                                  output, re.IGNORECASE))
        if assigned:
            evidence.update(offloaded_layers=len(assigned), offload_evidence="layer_assignments")
        elif re.search(rf"\b{METAL_DEVICE}(?:_Mapped)?\s+model buffer size\s*=\s*"
                       r"(?:[1-9]\d*(?:\.\d+)?|0\.\d*[1-9]\d*)\s+MiB\b", output, re.IGNORECASE):
            evidence["offload_evidence"] = "metal_model_buffer"
    return evidence


def finish_measurement(result, path):
    try:
        output = path.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        if result["status"] in ("ok", "partial"):
            result.update(status="error", error=f"Could not read measurement log: {exc}")
        return result
    peak = re.search(r"^\s*(\d+)\s+maximum resident set size\b", output, re.MULTILINE)
    result.update(offload_evidence(output),
                  peak_rss_bytes=int(peak[1]) if peak and int(peak[1]) > 0 else None)
    if result["status"] == "error" and output:
        print(output[-3000:], file=sys.stderr, flush=True)
    return result


def finite_float(value):
    number = float(value)
    return number if math.isfinite(number) else None


def microbench(model, ngl, workdir, device):
    stderr = workdir / f"bench-{ngl}.log"
    cmd = ["/usr/bin/time", "-l", "llama-bench", "-m", model, "-ngl", str(ngl), "-t", str(THREADS),
           "-p", "32", "-n", "32", "-r", "3", "-o", "json", "-v", "--device", device]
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


def context_limit(event):
    if not isinstance(event, dict):
        return False
    error = event.get("error", event)
    return isinstance(error, dict) and error.get("type") == "exceed_context_size_error"


def limit_failure(n_predict):
    return {"status": "error", "error": "Translation reached a context or generation limit",
            "truncated": True, "n_predict": n_predict}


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
    decoding = profile["decoding"]
    n_predict = decoding["n_predict"]
    if budget := profile.get("output_token_budget"):
        n_predict = min(n_predict, budget["base"] + budget["per_word"] * len(text.split()))
    try:
        response = request_json(base, "/completion", decoding | {
            "prompt": prompt, "stream": True, "cache_prompt": False, "seed": 42, "n_predict": n_predict,
        })
    except HTTPError as exc:
        with exc:
            if exc.code == 400:
                try:
                    event = json.load(exc)
                except ValueError:
                    event = {}
                if context_limit(event):
                    return limit_failure(n_predict)
        raise
    with response:
        for line in response:
            received = time.perf_counter()
            if not line.startswith(b"data: "):
                continue
            payload = line[6:].strip()
            if payload == b"[DONE]":
                break
            event = json.loads(payload, parse_float=finite_float, parse_constant=lambda _: None)
            if context_limit(event):
                return limit_failure(n_predict)
            if event.get("content") and first_token_ms is None:
                first_token_ms = (received - started) * 1000
            if event.get("stop") is True:
                terminal = event
                break
    if terminal is None:
        raise BenchmarkError("Completion stream did not contain a terminal event")
    stop = terminal.get("stop_type")
    if terminal.get("truncated") or terminal.get("stopped_limit") or stop in ("limit", "length"):
        return limit_failure(n_predict) | {"stop_type": stop,
                                           "generated_tokens": terminal.get("timings", {}).get("predicted_n")}
    if first_token_ms is None:
        raise BenchmarkError("Completion stream did not contain a nonempty token")
    timings = terminal["timings"]
    rate = timings["predicted_per_second"]
    if rate is None or not math.isfinite(rate) or rate <= 0:
        raise BenchmarkError("Completion stream omitted a positive generation rate")
    generated = timings["predicted_n"]
    if stop is None and generated >= n_predict:
        return limit_failure(n_predict) | {"generated_tokens": generated}
    return {
        "status": "ok", "n_predict": n_predict,
        "ttft_ms": first_token_ms, "end_to_end_ms": (received - started) * 1000,
        "generation_tok_s": rate, "prompt_tokens": timings["prompt_n"],
        "generated_tokens": generated, "stop_type": stop, "truncated": False,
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


def translate_sentences(model, ngl, workdir, profile, device):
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
               "-m", model, "-ngl", str(ngl), "--device", device, "-t", str(THREADS), "--parallel", "1", "--verbose",
               "--ctx-size", str(profile["context"]), "--jinja", "--fit", "off", "--no-warmup", "--no-context-shift"]
        if ngl == 0:
            cmd += ["--no-kv-offload"]
        with stderr.open("w") as log:
            started = time.perf_counter()
            proc = subprocess.Popen(cmd, cwd=workdir, stdout=log, stderr=log, start_new_session=True)
            try:
                wait_ready(proc, base)
                result["load_ms"] = (time.perf_counter() - started) * 1000
                for words, text in load_json(ROOT / "templates/sentences.json").items():
                    result["cases"][words] = translation(base, text, profile)
            finally:
                stop_server(proc, pidfile)
        result["status"] = "partial" if any(case["truncated"] for case in result["cases"].values()) else "ok"
    except Exception as exc:
        result.update(status="error", error=error_message(exc))
    finish_measurement(result, stderr)
    if result["status"] in ("ok", "partial") and result.get("peak_rss_bytes") is None:
        result.update(status="error", error="Missing maximum resident set size from /usr/bin/time -l")
    return result


def sysctl(key):
    return subprocess.check_output(["/usr/sbin/sysctl", "-n", key], text=True).strip()


def probe_metal(requested):
    if requested in ("unavailable", "probe_failed"):
        return requested, "Metal probe status supplied by caller", None
    try:
        swift = subprocess.run(["swift", "scripts/probe-metal.swift"], cwd=ROOT, check=True,
                               capture_output=True, text=True, timeout=60)
        markers = re.findall(r"^metal=(available|unavailable)$", swift.stdout, re.MULTILINE)
        if len(markers) != 1:
            raise BenchmarkError("Swift Metal probe returned no unique status")
        if markers[0] == "unavailable":
            return "unavailable", "Metal device or command execution unavailable", None
        devices = subprocess.run(["llama-server", "--list-devices"], check=True, capture_output=True,
                                 text=True, timeout=30)
        device = re.search(rf"^[ \t]*({METAL_DEVICE})[ \t]*:", devices.stdout + "\n" + devices.stderr,
                           re.IGNORECASE | re.MULTILINE)
        if not device:
            return "unavailable", "llama-server did not list a Metal device", None
    except (BenchmarkError, OSError, ValueError, subprocess.SubprocessError) as exc:
        return "probe_failed", error_message(exc), None
    return "available", None, device[1]


def confirmed_offload(part):
    layers = part.get("offloaded_layers")
    return layers > 0 if layers is not None else part.get("offload_evidence") == "metal_model_buffer"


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
        probe, reason, metal_device = probe_metal(args.metal)
        result.update(metal_probe=probe, metal_probe_reason=reason, metal_device=metal_device,
                      metal="available" if probe == "available" else "unavailable")
        print(f"Metal probe: {probe} ({metal_device or reason})", flush=True)
        phase = "resolve_weight"
        result["weight"] = resolve_weight(spec)
        phase = "download_weight"
        with tempfile.TemporaryDirectory(prefix="mt-bench-", dir=os.getenv("RUNNER_TEMP")) as directory:
            workdir = Path(directory)
            model = download(result["weight"], workdir)
            modes = [("cpu", 0, "none")]
            if metal_device:
                modes.append(("metal", 99, metal_device))
            for name, ngl, device in modes:
                mode = result["modes"][name] = {"requested_gpu_layers": ngl, "requested_device": device,
                                                "status": "error"}
                phase = f"{name}.microbench"
                mode["microbench"] = microbench(model, ngl, workdir, device)
                phase = f"{name}.translation"
                mode["translation"] = translate_sentences(model, ngl, workdir, profile, device)
                bench, translated = mode["microbench"], mode["translation"]
                phase = f"{name}.validate_backend"
                if bench["status"] == "ok" and translated["status"] in ("ok", "partial"):
                    offloads = [confirmed_offload(part) for part in (bench, translated)]
                    valid_backend = all(offloads) if ngl else not any(offloads)
                    if valid_backend:
                        mode["status"] = translated["status"]
                    else:
                        mode["error"] = (
                            f"Requested backend ({device}, -ngl {ngl}) not confirmed by model offload logs "
                            f"(bench={bench.get('offload_evidence')}:{bench.get('offloaded_layers')}, "
                            f"server={translated.get('offload_evidence')}:{translated.get('offloaded_layers')})"
                        )
            phase = "cleanup_weight"
        statuses = {mode["status"] for mode in result["modes"].values()}
        result["status"] = next(status for status in ("error", "partial", "ok") if status in statuses)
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
        if result.get("status") == "skipped":
            print(f"skipped [{result['phase']}]: {result['reason']}", flush=True)
        for name, mode in result["modes"].items():
            for step in ("microbench", "translation"):
                if error := mode.get(step, {}).get("error"):
                    print(f"error [{name}.{step}]: {error}", file=sys.stderr, flush=True)
            for words, case in mode.get("translation", {}).get("cases", {}).items():
                if case.get("error"):
                    print(f"error [{name}.translation.{words}]: {case['error']}", file=sys.stderr, flush=True)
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
