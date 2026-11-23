#!/usr/bin/env python3
"""local-llm-bench: pick a local model per task by measurement, not by reputation.

Runs the same task list against models served by Ollama and reports, per model:
pass rate per task category, median latency, generation speed (tokens/s, as
reported by Ollama) and the share of the loaded model that actually sits on the
GPU. It then picks, for each category, the best local model that passes. When no
local model passes, the pick is "cloud": local first, cloud only on a measured
failure.

Usage
-----
    python bench.py                                    # every installed model
    python bench.py --models qwen2.5-coder:3b gemma3:4b
    python bench.py --host http://my-server:11434 --tasks tasks/example.json --json
    python bench.py --incumbent qwen2.5-coder:3b       # exit 1 if a challenger beats it
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

DEFAULT_HOST = "http://localhost:11434"
HERE = Path(__file__).resolve().parent
NET_ERRORS = (urllib.error.URLError, OSError, TimeoutError, ValueError)


def host_url(value: str | None = None) -> str:
    """Ollama base URL: --host, then $LLM_BENCH_HOST, then localhost."""
    raw = (value or os.environ.get("LLM_BENCH_HOST") or DEFAULT_HOST).strip()
    if "://" not in raw:
        raw = "http://" + raw
    return raw.rstrip("/")


def no_thinking(model: str) -> dict:
    """qwen3 and gemma4 reason by default and spend the token budget before the
    answer. gemma3 rejects the `think` field, so only send it where it helps."""
    return {"think": False} if model.lower().startswith(("qwen3", "gemma4")) else {}


def installed(host: str) -> list[dict]:
    with urllib.request.urlopen(f"{host}/api/tags", timeout=10) as r:
        return json.load(r)["models"]


def generate(host: str, model: str, prompt: str, num_ctx: int = 4096, timeout: int = 240) -> dict:
    body = json.dumps(
        {
            "model": model,
            "prompt": prompt,
            "stream": False,
            "keep_alive": "2m",
            "options": {"temperature": 0.1, "num_ctx": num_ctx},
            **no_thinking(model),
        }
    ).encode()
    req = urllib.request.Request(
        f"{host}/api/generate", data=body, headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def gpu_share(host: str, model: str) -> float | None:
    """Fraction of the loaded model resident in VRAM, read from /api/ps. None if unknown.

    The file size is not enough: a 4.7 GB model on a 6 GB card was reported as
    fitting while Ollama served 44 % of it from the CPU."""
    try:
        with urllib.request.urlopen(f"{host}/api/ps", timeout=10) as r:
            loaded = json.load(r).get("models", [])
    except NET_ERRORS:
        return None
    for m in loaded:
        if m.get("name") == model or m.get("model") == model:
            size = m.get("size") or 0
            return round(m.get("size_vram", 0) / size, 2) if size else None
    return None


def unload(host: str, model: str) -> None:
    """Free the VRAM before the next model. A failure here does not void the measure."""
    try:
        body = json.dumps({"model": model, "keep_alive": 0}).encode()
        req = urllib.request.Request(
            f"{host}/api/generate", data=body, headers={"Content-Type": "application/json"}
        )
        urllib.request.urlopen(req, timeout=30).read()
    except NET_ERRORS as exc:
        print(f"    (unload of {model} not confirmed: {exc})", file=sys.stderr)


# --- checks ------------------------------------------------------------------


def json_from(text: str) -> dict | None:
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None


def code_from(text: str) -> str:
    m = re.search(r"```(?:python)?\s*(.*?)```", text, re.DOTALL)
    return (m.group(1) if m else text).strip()


def run_code(code: str, test: str) -> bool:
    """Run model code plus the task's assert in a separate interpreter.

    shortcut: isolated mode and a 20 s timeout, no sandbox. Run untrusted models in a container."""
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as f:
        f.write(code + "\n\n" + test + "\n")
        path = f.name
    try:
        res = subprocess.run(
            [sys.executable, "-I", path], capture_output=True, timeout=20, check=False
        )
        return res.returncode == 0
    except (subprocess.SubprocessError, OSError):
        return False
    finally:
        Path(path).unlink(missing_ok=True)


def same_value(got, expected) -> bool:
    try:
        return abs(float(got) - float(expected)) < 1e-6
    except (TypeError, ValueError):
        return str(got).strip().upper() == str(expected).strip().upper()


def check_json_field(text: str, check: dict) -> bool:
    d = json_from(text)
    return d is not None and same_value(d.get(check["field"]), check["expected"])


def check_python_test(text: str, check: dict) -> bool:
    return run_code(code_from(text), check["test"])


CHECKS = {"json_field": check_json_field, "python_test": check_python_test}
REQUIRED = {"json_field": ("field", "expected"), "python_test": ("test",)}


def load_tasks(path: str | Path) -> list[dict]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    tasks = data["tasks"] if isinstance(data, dict) else data
    if not tasks:
        raise ValueError(f"{path}: no tasks")
    for t in tasks:
        name = t.get("id", "?")
        kind = (t.get("check") or {}).get("type")
        if kind not in CHECKS:
            raise ValueError(f"task {name!r}: unknown check type {kind!r}")
        missing = [k for k in ("category", "prompt") if not t.get(k)]
        missing += [k for k in REQUIRED[kind] if k not in t["check"]]
        if missing:
            raise ValueError(f"task {name!r}: missing {', '.join(missing)}")
    return tasks


# --- measure and choose ------------------------------------------------------


def measure(host: str, model: str, size_gb: float, tasks: list[dict], vram_gb: float | None = None) -> dict:
    res = {"model": model, "size_gb": round(size_gb, 1), "categories": {}, "errors": 0}
    speeds, latencies = [], []
    for t in tasks:
        cat = res["categories"].setdefault(t["category"], {"passed": 0, "total": 0})
        cat["total"] += 1
        try:
            rep = generate(host, model, t["prompt"])
        except NET_ERRORS:
            res["errors"] += 1
            continue
        if rep.get("eval_duration"):
            speeds.append(rep.get("eval_count", 0) / (rep["eval_duration"] / 1e9))
        if rep.get("total_duration"):
            latencies.append(rep["total_duration"] / 1e9)
        if CHECKS[t["check"]["type"]](rep.get("response", ""), t["check"]):
            cat["passed"] += 1
    # Read while the model is still loaded (keep_alive 2m). Size is only the fallback.
    share = gpu_share(host, model)
    res["gpu_share"] = share
    if share is not None:
        res["fits_gpu"] = share >= 0.99
    elif vram_gb:
        res["fits_gpu"] = size_gb <= vram_gb - 0.8
    else:
        res["fits_gpu"] = None
    res["tok_s"] = round(statistics.mean(speeds), 1) if speeds else 0.0
    # Median, because the first request also pays for loading the model.
    res["latency_s"] = round(statistics.median(latencies), 2) if latencies else None
    rates = [c["passed"] / c["total"] for c in res["categories"].values()]
    # Every category weighs the same. A model that spills to the CPU scores 0.
    res["score"] = 0.0 if res["fits_gpu"] is False else round(100 * statistics.mean(rates), 1)
    return res


def rate(row: dict, cat: str) -> float:
    c = row["categories"].get(cat)
    return c["passed"] / c["total"] if c and c["total"] else 0.0


def choose(rows: list[dict], min_pass: float = 0.8) -> dict[str, str]:
    """Per category: the best local model at or above min_pass, faster wins a tie.
    No local model passes: "cloud"."""
    picks = {}
    for cat in sorted({c for r in rows for c in r["categories"]}):
        ok = [r for r in rows if r["fits_gpu"] is not False and rate(r, cat) >= min_pass]
        best = min(ok, key=lambda r: (-rate(r, cat), r["latency_s"] or float("inf")), default=None)
        picks[cat] = best["model"] if best else "cloud"
    return picks


def report(rows: list[dict], picks: dict[str, str], host: str, min_pass: float, machine: str = "") -> str:
    cats = sorted({c for r in rows for c in r["categories"]})
    out = [
        f"# Local model bench, {dt.datetime.now().astimezone():%Y-%m-%d %H:%M}",
        "",
        f"Ollama: {host}." + (f" Machine: {machine}." if machine else ""),
        "Speed and latency come from Ollama's own counters, not estimates.",
        "",
        "| Model | GB | GPU share | tok/s | Median latency (s) | "
        + " | ".join(cats)
        + " | Score |",
        "|---|---|---|---|---|" + "---|" * len(cats) + "---|",
    ]
    for r in sorted(rows, key=lambda x: -x["score"]):
        share = "?" if r["gpu_share"] is None else f"{r['gpu_share']:.0%}"
        cells = [f"{r['categories'][c]['passed']}/{r['categories'][c]['total']}" if c in r["categories"] else "-" for c in cats]
        out.append(
            f"| `{r['model']}` | {r['size_gb']} | {share} | {r['tok_s']} | {r['latency_s']} | "
            + " | ".join(cells)
            + f" | **{r['score']}** |"
        )
    out += ["", f"## Choice per category (pass rate at least {min_pass:.0%})", "", "| Category | Pick |", "|---|---|"]
    out += [f"| {c} | `{m}` |" if m != "cloud" else f"| {c} | cloud (no local model passed) |" for c, m in picks.items()]
    return "\n".join(out) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--host", help=f"Ollama URL (default $LLM_BENCH_HOST or {DEFAULT_HOST})")
    ap.add_argument("--tasks", default=str(HERE / "tasks" / "example.json"))
    ap.add_argument("--models", nargs="*", help="subset of installed models")
    ap.add_argument("--incumbent", help="current model, exit 1 if another one scores higher")
    ap.add_argument("--min-pass", type=float, default=0.8, help="pass rate a local model needs (default 0.8)")
    ap.add_argument("--vram-gb", type=float, help="GPU memory, used only when /api/ps gives no answer")
    ap.add_argument("--machine", default="", help="free text for the report, e.g. 'laptop GPU 6 GB'")
    ap.add_argument("--out", default="results", help="directory for the dated report")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    host = host_url(args.host)
    tasks = load_tasks(args.tasks)
    try:
        models = installed(host)
    except NET_ERRORS as exc:
        print(f"[UNKNOWN] Ollama unreachable at {host}: {exc}", file=sys.stderr)
        return 2
    if args.models:
        models = [m for m in models if m["name"] in set(args.models)]
    if not models:
        print("[UNKNOWN] no model to measure", file=sys.stderr)
        return 2

    rows = []
    for m in models:
        print(f"[+] {m['name']} ({m['size'] / 1e9:.1f} GB)...", file=sys.stderr, flush=True)
        t0 = time.monotonic()
        rows.append(measure(host, m["name"], m["size"] / 1e9, tasks, args.vram_gb))
        print(f"    {rows[-1]['score']} pts in {time.monotonic() - t0:.0f} s", file=sys.stderr, flush=True)
        unload(host, m["name"])

    picks = choose(rows, args.min_pass)
    text = report(rows, picks, host, args.min_pass, args.machine)
    best = max(rows, key=lambda r: r["score"])
    inc = next((r for r in rows if r["model"] == args.incumbent), None)
    beaten = bool(args.incumbent) and (inc is None or best["score"] > inc["score"])
    if args.incumbent:
        verdict = (
            f"`{best['model']}` ({best['score']}) beats the incumbent `{args.incumbent}` "
            f"({inc['score'] if inc else 'not measured'})."
            if beaten
            else f"The incumbent `{args.incumbent}` is still the best measured."
        )
        text += f"\n**Verdict**: {verdict}\n"

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"BENCH_{dt.date.today().isoformat()}.md"
    path.write_text(text, encoding="utf-8")
    if args.json:
        print(json.dumps({"rows": rows, "picks": picks, "report": str(path)}, indent=2))
    else:
        print(text)
        print(f"Report: {path}")
    return 1 if beaten else 0


if __name__ == "__main__":
    sys.exit(main())
