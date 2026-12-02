import json
import os
import sys

import pytest

from semjoin import registry, runner

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
CRASHY = "tests._fixtures.matchers:Crashy"
NANY = "tests._fixtures.matchers:NaNy"


@pytest.fixture(autouse=True)
def _pythonpath(monkeypatch):
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    monkeypatch.setenv("PYTHONPATH", root + os.pathsep + os.environ.get("PYTHONPATH", ""))


def test_process_executor_isolates_a_crashing_task(tmp_path, monkeypatch):
    monkeypatch.setenv("CRASHY_TASKS", "Galaxy")
    s = runner.run(CRASHY, "Galaxy,TennisTournament,RugbyLeague", str(tmp_path), run_name="c", workers=2,
                   executor="process", log=lambda *_: None)
    assert "worker process died" in s["errors"]["Galaxy"]
    assert s["n_failed"] == 1 and s["aggregate"]["n_tasks"] == 3  # failure counted as zeros, not dropped
    ok = json.load(open(tmp_path / "c" / "TennisTournament" / "run.json"))
    assert ok["status"] == "ok"


def test_resume_reruns_when_settings_change(tmp_path):
    logs = []
    runner.run(CRASHY, "Galaxy", str(tmp_path), run_name="r", log=logs.append)
    runner.run(CRASHY, "Galaxy", str(tmp_path), run_name="r", log=logs.append)
    assert "1 tasks already done, 0 to run" in logs[-1] or any("1 tasks already done, 0 to run" in l for l in logs)
    logs.clear()
    runner.run(CRASHY, "Galaxy", str(tmp_path), {"threshold": "0.9"}, run_name="r", log=logs.append)
    assert "1 re-run because settings or model changed" in logs[0]
    rec = json.load(open(tmp_path / "r" / "Galaxy" / "run.json"))
    assert rec["config"]["threshold"] == 0.9


def test_missing_tasks_count_as_failures(tmp_path):
    runner.run(CRASHY, "Galaxy", str(tmp_path), run_name="m", log=lambda *_: None)
    cfg_p = tmp_path / "m" / "config.json"
    cfg = json.load(open(cfg_p))
    cfg["tasks"] = ["Galaxy", "TennisTournament"]
    json.dump(cfg, open(cfg_p, "w"))
    s = runner.summarize(str(tmp_path / "m"))
    assert s["missing"] == ["TennisTournament"] and s["aggregate"]["n_tasks"] == 2


def test_non_finite_scores_are_an_error(tmp_path):
    s = runner.run(NANY, "Galaxy", str(tmp_path), run_name="n", log=lambda *_: None)
    assert "non-finite" in s["errors"]["Galaxy"]


def test_cli_exit_code_reflects_failures(tmp_path, monkeypatch):
    from semjoin.cli import main

    monkeypatch.setenv("CRASHY_TASKS", "")
    assert main(["run", "--method", CRASHY, "--tasks", "Galaxy", "--out", str(tmp_path)]) == 0
    assert main(["run", "--method", NANY, "--tasks", "Galaxy", "--out", str(tmp_path)]) == 1


def test_coerce_is_strict():
    from typing import Optional

    assert registry.coerce("3", int) == 3
    with pytest.raises(ValueError):
        registry.coerce("2.5", int)
    assert registry.coerce("none", str) == "none"
    assert registry.coerce("none", Optional[str]) is None
    assert registry.coerce("none", "float | None" and (float | None)) is None
    assert registry.coerce('["a","b"]', list[str]) == ["a", "b"]
    assert registry.coerce('{"a": 1}', dict[str, int]) == {"a": 1}
    with pytest.raises(ValueError):
        registry.coerce('{"a": 1}', list[str])


def test_adjusted_recall_against_reference(tmp_path):
    from semjoin.types import Match, MatchResult, ValueMatcher

    runner.run("fuzzy_nn", "Galaxy", str(tmp_path), log=lambda *_: None)
    runner.run("exact_norm", "Galaxy", str(tmp_path), log=lambda *_: None)
    ar = runner.adjusted_recall(str(tmp_path / "exact_norm"), str(tmp_path / "fuzzy_nn"))
    assert set(ar["per_task"]) == {"Galaxy"} and 0.0 <= ar["macro_ar"] <= 1.0
    # exact_norm outputs nothing on Galaxy: as a reference it gives no precision, so the task is left out
    ar2 = runner.adjusted_recall(str(tmp_path / "fuzzy_nn"), str(tmp_path / "exact_norm"))
    assert ar2["per_task"] == {} and ar2["skipped_reference_failed_or_empty"] == ["Galaxy"]


def test_cost_is_recorded_per_task_and_per_run(tmp_path):
    s = runner.run(CRASHY, "Galaxy,TennisTournament", str(tmp_path), run_name="k", workers=2, executor="process",
                   log=lambda *_: None)
    rec = json.load(open(tmp_path / "k" / "Galaxy" / "run.json"))
    c = rec["cost"]
    assert c["schema"] == 1 and c["wall_s"] >= 0 and c["cpu_s"] is not None and c["peak_rss_mb"] > 0
    assert c["problem"]["n_pairs_possible"] == c["problem"]["n_source"] * c["problem"]["n_target"] > 0
    assert {k: c["context"][k] for k in ("executor", "workers")} == {"executor": "process", "workers": 2}
    assert c["context"]["session"] and c["llm"] is None and c["cold"] is True
    lines = open(tmp_path / "k" / "resources.jsonl").read().splitlines()
    r = json.loads(lines[0])
    assert len(lines) == 1 and r["n_tasks_run"] == 2 and r["machine"]["cpus_available"] >= 1
    assert r["machine"]["software"]["python"] and r["cpu_s"] >= 0
    agg = s["cost"]
    assert agg["n_tasks_with_cost"] == 2 and agg["sessions"]["n"] == 1 and agg["task_cpu_s"] is not None


def test_llm_usage_is_totalled_for_any_method(tmp_path):
    from semjoin.llm.client import FakeLLM
    from semjoin.types import Match, MatchResult, ValueMatcher

    class TwoClients(ValueMatcher):
        name = "two_clients"

        def __init__(self, config=None):
            super().__init__(config)

        def match(self, source, target, *, examples=None, context=None):
            for _ in range(2):  # e.g. an example chooser and a main pass, each with its own client
                cl = FakeLLM(lambda req: "yes yes")
                cl.chat([{"role": "user", "content": "hello there"}])
            return MatchResult([Match(source[0], target[0], 1.0, True)], {})

    registry.register("two_clients_test", TwoClients)
    runner.run("two_clients_test", "Galaxy", str(tmp_path), run_name="t", log=lambda *_: None)
    c = json.load(open(tmp_path / "t" / "Galaxy" / "run.json"))["cost"]
    assert c["llm"]["calls"] == 2 and c["llm"]["completion_tokens"] == 4 and c["llm"]["models"] == ["fake-llm"]
    assert c["cpu_s"] is None and c["cold"] is True  # thread executor: tasks share a process


def test_stopped_run_still_records_its_session(tmp_path):
    import signal
    import subprocess
    import time

    env = {**os.environ, "SLEEPY_SECONDS": "60"}
    p = subprocess.Popen([sys.executable, "-m", "semjoin.cli", "run", "--method", "tests._fixtures.matchers:Sleepy",
                          "--tasks", "Galaxy", "--out", str(tmp_path), "--run-name", "s"], env=env,
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(6)
    p.send_signal(signal.SIGTERM)
    assert p.wait(timeout=30) == 143
    r = json.loads(open(tmp_path / "s" / "resources.jsonl").read().splitlines()[-1])
    assert r["interrupted"] is True and r["n_tasks_run"] == 0 and r["wall_s"] > 3


def test_sessions_with_old_settings_are_not_counted(tmp_path):
    runner.run(CRASHY, "Galaxy", str(tmp_path), run_name="f", log=lambda *_: None)
    s = runner.run(CRASHY, "Galaxy", str(tmp_path), {"threshold": "0.9"}, run_name="f", log=lambda *_: None)
    assert s["cost"]["sessions"]["n"] == 1 and s["cost"]["n_discarded_sessions"] == 1


def test_a_cost_error_does_not_fail_the_task(tmp_path, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("cost broke")
    monkeypatch.setattr(runner, "_task_cost", boom)
    runner.run(CRASHY, "Galaxy", str(tmp_path), run_name="e", log=lambda *_: None)
    rec = json.load(open(tmp_path / "e" / "Galaxy" / "run.json"))
    assert rec["status"] == "ok" and "cost broke" in rec["cost"]["error"]


def test_estimates_flops_gpu_share_and_dollars():
    from semjoin import cost

    llm = {"calls": 10, "prompt_tokens": 3_000_000, "completion_tokens": 1_000_000,
           "models": ["Qwen/Qwen3.8-Flash-Next-FP8"]}
    tasks = {"A": {"llm": llm, "cpu_s": None, "method": None},
             "B": {"llm": {**llm, "prompt_tokens": 1_000_000, "completion_tokens": 0}, "cpu_s": None, "method": None},
             "C": {"llm": None, "cpu_s": 3600.0,
                   "method": {"local_model_flops": 0.0}}}
    agg = {"sessions": {"gpu_hours_allocated": 2.0, "gpu_models": ["NVIDIA B200"]}}
    per, tot = cost.estimates(tasks, agg)
    assert per["A"]["flops"] == 2 * 6e9 * 4e6 and per["B"]["flops"] == 2 * 6e9 * 1e6
    assert abs(per["A"]["gpu_hours_est"] - 1.6) < 1e-9 and abs(per["B"]["gpu_hours_est"] - 0.4) < 1e-9
    assert abs(per["A"]["usd_compute"] - 1.6 * 6.70) < 1e-9
    assert abs(per["A"]["usd_api"] - (3 * 0.15 + 1 * 0.47)) < 1e-9
    assert per["C"]["gpu_hours_est"] == 0 and abs(per["C"]["usd_compute"] - 0.0446) < 1e-9
    assert abs(tot["gpu_hours"] - 2.0) < 1e-9 and tot["prices_checked"]


def test_task_with_failed_cost_record_is_rerun(tmp_path, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("cost broke")
    monkeypatch.setattr(runner, "_task_cost", boom)
    runner.run(CRASHY, "Galaxy", str(tmp_path), run_name="c", log=lambda *_: None)
    monkeypatch.undo()
    logs = []
    s = runner.run(CRASHY, "Galaxy", str(tmp_path), run_name="c", log=logs.append)
    assert "0 tasks already done, 1 to run" in logs[0] and s["cost"]["n_tasks_with_cost"] == 1


def test_json_config_values_are_type_checked(tmp_path):
    from semjoin import cli
    cfg = tmp_path / "c.json"
    cfg.write_text('{"k": 2.5}')
    assert cli.main(["run", "--method", "fuzzy_nn", "--tasks", "Galaxy", "--out", str(tmp_path),
                     "--config", str(cfg)]) == 2
    cfg.write_text('{"k": 3.0}')  # an integral float is the same setting as --set k=3
    assert runner.fingerprint("fuzzy_nn", {"k": 3.0}) == runner.fingerprint("fuzzy_nn", {"k": "3"})


def test_compare_shows_no_ar_for_single_score_methods(tmp_path, capsys):
    from semjoin import cli
    for m in ("exact_norm", "fuzzy_nn"):
        runner.run(m, "Galaxy", str(tmp_path), log=lambda *_: None)
    cli.main(["compare", str(tmp_path / "exact_norm"), str(tmp_path / "fuzzy_nn"), "--ref", str(tmp_path / "fuzzy_nn")])
    rows = {l.split()[0]: l.split() for l in capsys.readouterr().out.splitlines() if l.split()[:1] in (["exact_norm"], ["fuzzy_nn"])}
    assert rows["exact_norm"][-2] == "n/a" and rows["fuzzy_nn"][-2].endswith("ref")


def test_no_resume_sessions_replace_earlier_ones(tmp_path):
    for _ in range(2):
        s = runner.run(CRASHY, "Galaxy", str(tmp_path), run_name="n", resume=False, log=lambda *_: None)
    assert s["cost"]["sessions"]["n"] == 1 and s["cost"]["n_discarded_sessions"] == 1


def _workers_alive(tmp_path) -> bool:
    import subprocess
    ps = subprocess.run(["ps", "-ax", "-o", "command"], capture_output=True, text=True).stdout
    return any("semjoin.runner" in line and str(tmp_path) in line for line in ps.splitlines())


def _wait_for_worker(tmp_path, timeout=30.0) -> None:
    import time
    end = time.time() + timeout
    while time.time() < end:
        if _workers_alive(tmp_path):
            time.sleep(1)  # let it install its handlers
            return
        time.sleep(0.2)
    raise AssertionError("task worker never started")


def test_stopping_a_process_run_leaves_nothing_running(tmp_path):
    import signal
    import subprocess
    import time

    env = {**os.environ, "SLEEPY_SECONDS": "60"}
    p = subprocess.Popen([sys.executable, "-m", "semjoin.cli", "run", "--method", "tests._fixtures.matchers:Sleepy",
                          "--tasks", "Galaxy,TennisTournament", "--out", str(tmp_path), "--run-name", "p",
                          "--workers", "2", "--executor", "process"], env=env,
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    _wait_for_worker(tmp_path)  # the task processes must be running, or the check below proves nothing
    p.send_signal(signal.SIGTERM)
    assert p.wait(timeout=30) == 143
    time.sleep(1)
    assert not _workers_alive(tmp_path)  # no task worker survived its parent
    r = json.loads(open(tmp_path / "p" / "resources.jsonl").read().splitlines()[-1])
    assert r["interrupted"] is True
    rj = tmp_path / "p" / "Galaxy" / "run.json"  # never finished: no record, or an error record, never "ok"
    assert not rj.exists() or json.load(open(rj))["status"] == "error"


def _start_sleepy(tmp_path, name, workers=1):
    import subprocess
    env = {**os.environ, "SLEEPY_SECONDS": "60"}
    return subprocess.Popen([sys.executable, "-m", "semjoin.cli", "run", "--method", "tests._fixtures.matchers:Sleepy",
                             "--tasks", "Galaxy,TennisTournament", "--out", str(tmp_path), "--run-name", name,
                             "--workers", str(workers), "--executor", "process"], env=env,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def test_ctrl_c_stops_a_process_run(tmp_path):
    import signal
    import time
    p = _start_sleepy(tmp_path, "i", workers=2)
    _wait_for_worker(tmp_path)
    p.send_signal(signal.SIGINT)
    assert p.wait(timeout=30) != 0
    time.sleep(1)
    assert not _workers_alive(tmp_path)
    assert json.loads(open(tmp_path / "i" / "resources.jsonl").read().splitlines()[-1])["interrupted"] is True


def test_task_worker_exits_when_its_parent_is_killed(tmp_path):
    import signal
    import time
    p = _start_sleepy(tmp_path, "k")
    _wait_for_worker(tmp_path)
    p.send_signal(signal.SIGKILL)  # no handler runs: the worker must notice on its own
    p.wait(timeout=10)
    end = time.time() + 10
    while _workers_alive(tmp_path) and time.time() < end:
        time.sleep(0.2)
    assert not _workers_alive(tmp_path)


def test_only_sessions_behind_current_results_count(tmp_path):
    for thr in ("0.1", "0.2", "0.1"):  # A, B, A: the first A session's results were all redone
        s = runner.run(CRASHY, "Galaxy", str(tmp_path), {"threshold": thr}, run_name="aba", log=lambda *_: None)
    assert s["cost"]["sessions"]["n"] == 1 and s["cost"]["n_discarded_sessions"] == 2


def test_rerunning_a_subset_keeps_the_run_whole(tmp_path):
    runner.run(CRASHY, "Galaxy,TennisTournament", str(tmp_path), run_name="sub", log=lambda *_: None)
    s = runner.run(CRASHY, "Galaxy", str(tmp_path), run_name="sub", resume=False, log=lambda *_: None)
    assert s["aggregate"]["n_tasks"] == 2 and s["n_failed"] == 0
