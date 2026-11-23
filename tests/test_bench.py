"""Offline tests: Ollama is simulated, no network call is made."""

import io
import json
import sys
from pathlib import Path
from unittest import mock

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import bench  # noqa: E402

HOST = "http://ollama.test:11434"


def _ps(models):
    return io.BytesIO(json.dumps({"models": models}).encode())


# --- gpu_share: judge VRAM on the loaded model, not on the file size -----------


def test_half_on_cpu_does_not_fit():
    loaded = [{"name": "big:7b", "size": 5_400_000_000, "size_vram": 3_000_000_000}]
    with mock.patch.object(bench.urllib.request, "urlopen", return_value=_ps(loaded)):
        assert bench.gpu_share(HOST, "big:7b") == 0.56


def test_fully_on_gpu():
    loaded = [{"model": "small:3b", "size": 2_230_000_000, "size_vram": 2_230_000_000}]
    with mock.patch.object(bench.urllib.request, "urlopen", return_value=_ps(loaded)):
        assert bench.gpu_share(HOST, "small:3b") == 1.0


def test_absent_or_silent_ollama_gives_none():
    with mock.patch.object(bench.urllib.request, "urlopen", return_value=_ps([])):
        assert bench.gpu_share(HOST, "big:7b") is None
    with mock.patch.object(bench.urllib.request, "urlopen", side_effect=OSError("refused")):
        assert bench.gpu_share(HOST, "big:7b") is None


# --- host, parsing, checks -----------------------------------------------------


def test_host_url(monkeypatch):
    monkeypatch.delenv("LLM_BENCH_HOST", raising=False)
    assert bench.host_url() == "http://localhost:11434"
    monkeypatch.setenv("LLM_BENCH_HOST", "gpu-box:11434/")
    assert bench.host_url() == "http://gpu-box:11434"
    assert bench.host_url("https://x:1") == "https://x:1"


def test_json_and_code_extraction():
    assert bench.json_from('Sure: {"label": "BUG"} done') == {"label": "BUG"}
    assert bench.json_from("no json") is None
    assert bench.json_from("{broken") is None
    assert bench.code_from("```python\ndef f(): pass\n```") == "def f(): pass"
    assert bench.code_from("def f(): pass") == "def f(): pass"


def test_same_value_numbers_and_text():
    assert bench.same_value("1260.0", 1260)
    assert bench.same_value(" bug ", "BUG")
    assert not bench.same_value("1,260.00", 1260)
    assert not bench.same_value(None, "BUG")


def test_run_code_pass_fail_and_syntax_error():
    assert bench.run_code("def f(x): return x + 1", "assert f(1) == 2")
    assert not bench.run_code("def f(x): return x", "assert f(1) == 2")
    assert not bench.run_code("this is not python", "assert True")


def test_example_tasks_load_and_tests_compile():
    tasks = bench.load_tasks(ROOT / "tasks" / "example.json")
    assert {t["category"] for t in tasks} == {"classify", "extract", "code"}
    for t in tasks:
        if t["check"]["type"] == "python_test":
            compile(t["check"]["test"], t["id"], "exec")


def test_load_tasks_rejects_bad_files(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps([{"id": "x", "category": "c", "prompt": "p", "check": {"type": "eval"}}]))
    with pytest.raises(ValueError, match="unknown check type"):
        bench.load_tasks(bad)
    bad.write_text(json.dumps([{"id": "x", "category": "c", "prompt": "p", "check": {"type": "json_field"}}]))
    with pytest.raises(ValueError, match="missing field, expected"):
        bench.load_tasks(bad)
    bad.write_text(json.dumps({"tasks": []}))
    with pytest.raises(ValueError, match="no tasks"):
        bench.load_tasks(bad)


# --- measure and choose with a fake Ollama --------------------------------------

TASKS = [
    {"id": "j1", "category": "classify", "prompt": "a", "check": {"type": "json_field", "field": "label", "expected": "BUG"}},
    {"id": "j2", "category": "classify", "prompt": "b", "check": {"type": "json_field", "field": "label", "expected": "OTHER"}},
    {"id": "c1", "category": "code", "prompt": "c", "check": {"type": "python_test", "test": "assert f(2) == 4"}},
]


def _fake_generate(answers):
    """answers: prompt -> response text. Durations in nanoseconds, like Ollama."""

    def gen(host, model, prompt, **_):
        return {"response": answers[prompt], "eval_count": 50, "eval_duration": 1e9, "total_duration": 2e9}

    return gen


def test_measure_counts_per_category(monkeypatch):
    answers = {"a": '{"label": "BUG"}', "b": '{"label": "BUG"}', "c": "def f(x): return x * 2"}
    monkeypatch.setattr(bench, "generate", _fake_generate(answers))
    monkeypatch.setattr(bench, "gpu_share", lambda h, m: 1.0)
    row = bench.measure(HOST, "m", 2.0, TASKS)
    assert row["categories"] == {"classify": {"passed": 1, "total": 2}, "code": {"passed": 1, "total": 1}}
    assert row["tok_s"] == 50.0 and row["latency_s"] == 2.0
    assert row["fits_gpu"] is True and row["score"] == 75.0


def test_measure_cpu_spill_scores_zero_and_errors_counted(monkeypatch):
    def gen(host, model, prompt, **_):
        raise TimeoutError

    monkeypatch.setattr(bench, "generate", gen)
    monkeypatch.setattr(bench, "gpu_share", lambda h, m: 0.6)
    row = bench.measure(HOST, "m", 5.0, TASKS)
    assert row["errors"] == 3 and row["fits_gpu"] is False and row["score"] == 0.0
    assert row["latency_s"] is None


def test_measure_falls_back_on_size_only_when_vram_given(monkeypatch):
    monkeypatch.setattr(bench, "generate", _fake_generate({"a": "", "b": "", "c": ""}))
    monkeypatch.setattr(bench, "gpu_share", lambda h, m: None)
    assert bench.measure(HOST, "m", 5.5, TASKS, vram_gb=6.0)["fits_gpu"] is False
    assert bench.measure(HOST, "m", 5.5, TASKS)["fits_gpu"] is None


def _row(model, cats, latency=1.0, fits=True):
    return {"model": model, "categories": cats, "latency_s": latency, "fits_gpu": fits, "score": 0.0}


def test_choose_local_first_cloud_on_measured_failure():
    rows = [
        _row("fast", {"code": {"passed": 3, "total": 3}, "classify": {"passed": 1, "total": 4}}, latency=0.5),
        _row("slow", {"code": {"passed": 3, "total": 3}, "classify": {"passed": 2, "total": 4}}, latency=3.0),
        _row("spill", {"code": {"passed": 3, "total": 3}, "classify": {"passed": 4, "total": 4}}, fits=False),
    ]
    picks = bench.choose(rows, min_pass=0.8)
    assert picks["code"] == "fast"  # tie on quality, lower latency wins
    assert picks["classify"] == "cloud"  # only the CPU-spilling model passes
    assert bench.choose(rows, min_pass=0.5)["classify"] == "slow"


# --- end to end ---------------------------------------------------------------


def _run_main(monkeypatch, tmp_path, extra):
    monkeypatch.setattr(bench, "installed", lambda h: [{"name": "good", "size": 2e9}, {"name": "bad", "size": 1e9}])
    good = {"a": '{"label":"BUG"}', "b": '{"label":"OTHER"}', "c": "def f(x): return x * 2"}
    bad = {"a": "?", "b": "?", "c": "?"}
    monkeypatch.setattr(
        bench, "generate", lambda h, m, p, **_: _fake_generate(good if m == "good" else bad)(h, m, p)
    )
    monkeypatch.setattr(bench, "gpu_share", lambda h, m: 1.0)
    monkeypatch.setattr(bench, "unload", lambda h, m: None)
    tasks = tmp_path / "t.json"
    tasks.write_text(json.dumps({"tasks": TASKS}))
    return bench.main(["--tasks", str(tasks), "--out", str(tmp_path / "out"), *extra])


def test_main_writes_report_and_flags_beaten_incumbent(monkeypatch, tmp_path, capsys):
    assert _run_main(monkeypatch, tmp_path, ["--incumbent", "bad"]) == 1
    report = next((tmp_path / "out").glob("BENCH_*.md")).read_text(encoding="utf-8")
    assert "| classify | `good` |" in report and "beats the incumbent `bad`" in report
    assert _run_main(monkeypatch, tmp_path, ["--incumbent", "good"]) == 0
    assert _run_main(monkeypatch, tmp_path, []) == 0


def test_main_unreachable_ollama_exits_2(monkeypatch, tmp_path):
    def down(h):
        raise OSError("connection refused")

    monkeypatch.setattr(bench, "installed", down)
    assert bench.main(["--out", str(tmp_path)]) == 2
