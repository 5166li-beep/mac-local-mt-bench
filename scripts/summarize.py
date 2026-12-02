#!/usr/bin/env python3
import argparse
import json
from pathlib import Path


WORDS = ("10", "30", "60")
DASH = "—"


def number(value, scale=1):
    return DASH if value is None else f"{value / scale:.1f}"


def triplet(cases, key):
    values = []
    for words in WORDS:
        case = cases.get(words, {})
        values.append(DASH if case.get("truncated") or case.get("status") == "error" else number(case.get(key)))
    return " / ".join(values)


def offload_label(part):
    count = part.get("offloaded_layers")
    if count is not None:
        return str(count)
    return "Metal model buffer" if part.get("offload_evidence") == "metal_model_buffer" else DASH


def row(values):
    print("| " + " | ".join(str(value).replace("|", r"\|").replace("\n", " ") for value in values) + " |")


def summarize(directory):
    paths = sorted(directory.rglob("*.json"))
    if not paths:
        raise SystemExit(f"No JSON results under {directory}")
    headers = ("Runner", "Model", "Run status", "Mode", "Mode status", "Metal probe", "Offloaded layers (bench / server)",
               "Load (ms)", "TTFT (ms) 10 / 30 / 60", "Generation (tok/s) 10 / 30 / 60",
               "End to end (ms) 10 / 30 / 60", "Peak RSS (MiB) bench / server", "Bench pp32 / tg32 (tok/s)",
               "Details")
    row(headers)
    row(["---"] * len(headers))
    for path in paths:
        result = json.loads(path.read_text(encoding="utf-8"))
        if result["schema_version"] != 1:
            raise SystemExit(f"Unsupported schema version in {path}")
        model = result["model"]
        run_status = result["status"]
        run_error = result.get("error")
        if run_error and result.get("phase"):
            run_error = f"{result['phase']}: {run_error}"
        for name, mode in result["modes"].items() or [(DASH, {})]:
            translation = mode.get("translation", {})
            bench = mode.get("microbench", {})
            cases = translation.get("cases", {})
            rates = {(test["n_prompt"], test["n_gen"]): test["avg_ts"] for test in bench.get("tests", [])}
            rss = " / ".join(number(part.get("peak_rss_bytes"), 1024**2) for part in (bench, translation))
            layers = " / ".join(offload_label(part) for part in (bench, translation))
            status = mode.get("status", DASH)
            failed_cases = [f"{words} words: {case.get('error', 'context or generation limit')}"
                            for words, case in cases.items() if case.get("status") == "error" or case.get("truncated")]
            details = (value for value in (run_error, result.get("reason"), mode.get("error"), mode.get("reason"),
                                           bench.get("error"), translation.get("error"), translation.get("reason"),
                                           *failed_cases) if value)
            row((result["runner"], model, run_status, name, status, result["metal_probe"], layers,
                 number(translation.get("load_ms")),
                 triplet(cases, "ttft_ms"), triplet(cases, "generation_tok_s"), triplet(cases, "end_to_end_ms"), rss,
                 " / ".join(number(rates.get(test)) for test in ((32, 0), (0, 32))), ", ".join(details) or DASH))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Summarize benchmark JSON artifacts as Markdown")
    parser.add_argument("directory", type=Path, nargs="?", default=Path("results"))
    summarize(parser.parse_args().directory)
