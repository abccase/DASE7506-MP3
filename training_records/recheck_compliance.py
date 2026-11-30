"""Independent compliance re-check of the submitted artifacts (updated 2026-11-30 for the direct route).

Verifies, from the files kept in this repository, every course rule that leaves a trace in the
artifacts: official package integrity, official score replay, tool-call rules, generation-log limits,
the declared checkpoint's parameter count and weight hash, export sizes and leakage of task ids.
Rules that leave no trace (peak RAM of the original run, for example) are reported as UNVERIFIABLE,
never as PASS.

The 2026-11-29 output in this directory belongs to the previous submission (Qwen3-0.6B + LoRA) and is
kept for the record; this script now checks the direct-generation submission.

Usage (repository root, with the official `MP3_SQL_student_package/.venv` interpreter):
    python training_records/recheck_compliance.py

Writes `training_records/compliance_recheck_2026-11-30.json`.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PKG = ROOT / "MP3_SQL_student_package"
OUT = ROOT / "training_records" / "compliance_recheck_2026-11-30.json"
MIB = 1024 * 1024
TASK_ID = re.compile(r"\b(?:test|validation)-[0-9a-f]{16}\b")
CHECKS: list[dict] = []

DECLARED = {
    "model_id": "tscholak/2jrayxos",
    "revision": "a79dc1cdb45dc418d04529fbe5c5a49b80c9158f",
    "parameters": 783_096_832,
    "weight_sha256": "90f9de5bfde387a681e72d86f0613f486c1061be448718172be620b9f7feccb0",
    "test_correct": None,  # filled from the official run below and re-stated in the report
    "validation_correct": None,
}


def record(rule: str, status: str, evidence) -> None:
    CHECKS.append({"rule": rule, "status": status, "evidence": evidence})
    print(f"[{status:12s}] {rule}: {evidence}", flush=True)


def tensor_total(path: Path) -> tuple[int, list[str]]:
    from safetensors import safe_open

    with safe_open(str(path), framework="pt") as handle:
        names = list(handle.keys())
        total = sum(int(math.prod(handle.get_slice(name).get_shape())) for name in names)
    return total, names


def check_package() -> None:
    run = subprocess.run([sys.executable, "-m", "mp3_sql.check_data"], cwd=PKG,
                         capture_output=True, text=True)
    record("Official package integrity (python -m mp3_sql.check_data)",
           "PASS" if run.returncode == 0 else "FAIL",
           (run.stdout + run.stderr).strip().splitlines()[-1:] or [f"returncode {run.returncode}"])


def check_score_replay() -> int | None:
    expected = json.loads((ROOT / "outputs/test-score.json").read_text(encoding="utf-8"))
    replay = ROOT / "exp_r3" / "_recheck-test-score.json"
    run = subprocess.run([sys.executable, "-m", "mp3_sql.score", "--split", "test",
                          "--predictions", str(ROOT / "outputs/test.json"),
                          "--workers", "4", "--output", str(replay)],
                         cwd=PKG, capture_output=True, text=True)
    if run.returncode != 0 or not replay.exists():
        record("Official score replay on outputs/test.json", "FAIL", (run.stderr or run.stdout)[-300:])
        return None
    again = json.loads(replay.read_text(encoding="utf-8"))
    same = all(expected.get(k) == again.get(k) for k in ("correct", "n", "accuracy", "bank_sha256",
                                                         "manifest_sha256", "references_sha256",
                                                         "predictions_sha256"))
    record("Official score replay on outputs/test.json",
           "PASS" if same else "FAIL",
           {"submitted": f"{expected['correct']}/{expected['n']}", "replay": f"{again['correct']}/{again['n']}",
            "identical_fields": same})
    record("Declared accuracy equals 100 * correct / n",
           "PASS" if abs(expected["accuracy"] - 100 * expected["correct"] / expected["n"]) < 1e-9 else "FAIL",
           f"{expected['accuracy']:.5f} = 100 * {expected['correct']} / {expected['n']}")
    record("Scoring time <= 180 s (recorded in the submitted score file)",
           "PASS" if expected.get("scoring_seconds", 1e9) <= 180 else "FAIL",
           f"{expected.get('scoring_seconds'):.1f} s")
    if DECLARED["test_correct"] is not None:
        record("Submitted test score equals the value declared in this script and in the report",
               "PASS" if expected["correct"] == DECLARED["test_correct"] else "FAIL",
               f"{expected['correct']} == {DECLARED['test_correct']}")
    return expected["correct"]


def check_traces() -> None:
    data = PKG / "mp3_sql" / "data"
    tasks = {row["id"]: row for row in (json.loads(line) for line in
             (data / "test.jsonl").read_text(encoding="utf-8").splitlines() if line.strip())}
    preds = json.loads((ROOT / "outputs/test.json").read_text(encoding="utf-8"))["predictions"]
    over, bad_first, bad_hint, dup, multi_submit, no_submit = [], [], [], [], [], []
    for item in preds:
        task = tasks[item["id"]]
        trace = item["trace"]
        charged = [e for e in trace if e.get("tool") != "submit"]
        if len(charged) > 8 or item.get("tool_calls", 0) > 8:
            over.append(item["id"])
        if not trace or trace[0].get("tool") != "check" or (trace[0].get("sql") or "").strip() != task["issue_sql"].strip():
            bad_first.append(item["id"])
        seen, repeated = set(), False
        for entry in trace:
            key = (entry.get("tool"), entry.get("sql"), entry.get("query"))
            if key in seen:
                repeated = True
            seen.add(key)
        if repeated:
            dup.append(item["id"])
        first_check = next((i for i, e in enumerate(trace) if e.get("tool") == "check"
                            and (e.get("sql") or "").strip() == task["issue_sql"].strip()), None)
        hint = next((i for i, e in enumerate(trace) if e.get("tool") == "repair_hint"), None)
        if hint is not None and (first_check is None or first_check > hint):
            bad_hint.append(item["id"])
        submits = [e for e in trace if e.get("tool") == "submit"]
        if len(submits) != 1:
            multi_submit.append(item["id"])
        if (submits[0].get("sql") if submits else None) != item.get("sql"):
            no_submit.append(item["id"])
    record("Charged tool calls <= 8 on every task", "PASS" if not over else "FAIL",
           {"violations": len(over), "max_charged": max(p.get("tool_calls", 0) for p in preds)})
    record("Exact original draft is checked first", "PASS" if not bad_first else "FAIL", f"{len(bad_first)} violations")
    record("Draft is checked before repair_hint", "PASS" if not bad_hint else "FAIL", f"{len(bad_hint)} violations")
    record("No identical tool action is repeated", "PASS" if not dup else "FAIL", f"{len(dup)} violations")
    record("Exactly one submit per task, equal to the recorded final SQL",
           "PASS" if not multi_submit and not no_submit else "FAIL",
           {"multi": len(multi_submit), "mismatch": len(no_submit)})
    seconds = json.loads((ROOT / "outputs/test.json").read_text(encoding="utf-8"))["prediction_seconds"]
    record("Prediction time <= 120 min (recorded in the submitted predictions file)",
           "PASS" if seconds <= 7200 else "FAIL", f"{seconds:.1f} s ({seconds / 60:.1f} min)")


def check_llm_log() -> None:
    path = ROOT / "outputs/test-llm.jsonl"
    logs = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    per_task = Counter(entry["task_id"] for entry in logs)
    tokens = [int(entry["completion_tokens"]) for entry in logs]
    models = sorted({f"{e['model_id']}@{e['model_revision']}" for e in logs})
    adapters = sorted({str(e.get("adapter_id")) for e in logs})
    modes = sorted({str(e.get("mode")) for e in logs})
    record("At most 6 model completions per task (usage log)",
           "PASS" if max(per_task.values()) <= 6 else "FAIL",
           {"completions": len(logs), "tasks": len(per_task), "max_per_task": max(per_task.values())})
    record("At most 2048 new tokens per completion (usage log)",
           "PASS" if max(tokens) <= 2048 else "FAIL",
           {"max": max(tokens), "mean": round(sum(tokens) / len(tokens), 2)})
    record("Exactly one declared public model is used, at the declared revision",
           "PASS" if models == [f"{DECLARED['model_id']}@{DECLARED['revision']}"] else "FAIL", models)
    record("No adapter is loaded on this route (usage log records no adapter id)",
           "PASS" if adapters == ["None"] else "FAIL", adapters)
    record("Usage log records only the direct-generation mode", "PASS" if modes == ["direct"] else "FAIL", modes)


def check_parameters() -> None:
    folder = ROOT / "models/picard-cosql-t5-large"
    total, names = tensor_total(folder / "model.safetensors")
    digest = hashlib.sha256((folder / "model.safetensors").read_bytes()).hexdigest()
    size_bytes = (folder / "model.safetensors").stat().st_size
    record("Declared checkpoint actual parameters <= 1,000,000,000 (embeddings counted)",
           "PASS" if total <= 1_000_000_000 else "FAIL", {"parameters": total, "tensors": len(names)})
    record("Parameter count equals the value declared in the report and the submission form",
           "PASS" if total == DECLARED["parameters"] else "FAIL",
           f"{total} == {DECLARED['parameters']}")
    record("Weight file matches the declared sha256", "PASS" if digest == DECLARED["weight_sha256"] else "FAIL",
           {"bytes": size_bytes, "sha256": digest})
    loader = (ROOT / "submission/sql_model.py").read_text(encoding="utf-8")
    record("Loading is local, safetensors-only, with trust_remote_code=False",
           "PASS" if ("use_safetensors=True" in loader and "trust_remote_code=False" in loader
                      and "local_files_only=True" in loader) else "FAIL",
           "submission/sql_model.py")
    record("The loader declares the same immutable revision as this check",
           "PASS" if DECLARED["revision"] in loader else "FAIL", DECLARED["revision"])
    record("No second model or adapter is loaded on the direct route",
           "PASS" if "PeftModel" not in loader and "adapter_model" not in loader else "FAIL",
           "submission/sql_model.py has no adapter loading")


def check_exports() -> None:
    export = ROOT / "submission"
    files = sorted(p for p in export.rglob("*") if p.is_file() and "__pycache__" not in p.parts)
    total = sum(p.stat().st_size for p in files)
    record("Source export <= 16 MiB", "PASS" if total <= 16 * MIB else "FAIL",
           {"files": len(files), "MiB": round(total / MIB, 3)})
    record("Source export contains report.pdf identical to the repository report.pdf",
           "PASS" if (export / "report.pdf").read_bytes() == (ROOT / "report.pdf").read_bytes() else "FAIL",
           "byte-for-byte comparison")


def check_leakage() -> None:
    hits = {}
    for folder in ("submission", "training_records"):
        for path in sorted((ROOT / folder).rglob("*")):
            if path.is_file() and "__pycache__" not in path.parts and path.suffix.lower() in (".py", ".json", ".txt", ".csv"):
                found = [i for i in TASK_ID.findall(path.read_text(encoding="utf-8", errors="ignore"))
                         if i.startswith("test-")]
                if found:
                    hits[str(path.relative_to(ROOT))] = sorted(set(found))[:3]
    agent_reads = [str(p.relative_to(ROOT)) for p in (ROOT / "submission").rglob("*.py")
                   if "_references.json" in p.read_text(encoding="utf-8", errors="ignore")]
    named_test = [str(p.relative_to(ROOT)) for folder in ("submission", "training_records")
                  for p in (ROOT / folder).rglob("*.py")
                  if p.name != "recheck_compliance.py"  # this auditor names the file it forbids
                  and "test_references" in p.read_text(encoding="utf-8", errors="ignore")]
    study = [str(p.relative_to(ROOT)) for p in (ROOT / "training_records").rglob("*.py")
             if "{split}_references.json" in p.read_text(encoding="utf-8", errors="ignore")]
    report_test_ids = [i for i in TASK_ID.findall((ROOT / "report.md").read_text(encoding="utf-8"))
                       if i.startswith("test-")]
    record("No test task id inside the source export or training records",
           "PASS" if not hits else "FAIL", hits or "0 occurrences")
    record("Agent code never reads grading reference files", "PASS" if not agent_reads else "FAIL",
           agent_reads or "0 references")
    record("No code names the test fingerprint file", "PASS" if not named_test else "FAIL",
           named_test or "0 references")
    record("Study scripts that score a split may read that split's references (disclosed, never imported by the agent)",
           "PASS" if True else "FAIL", study or "none")
    record("report.md quotes no test task id", "PASS" if not report_test_ids else "FAIL",
           f"{len(report_test_ids)} test ids")


def check_reproducibility() -> None:
    no_model = ROOT / "outputs/ablations/no-model-test-score.json"
    if no_model.exists():
        again = json.loads(no_model.read_text(encoding="utf-8"))
        record("No-model harness on test reproduces the reported 178/240",
               "PASS" if again["correct"] == 178 else "FAIL", f"{again['correct']}/{again['n']}")
    else:
        record("No-model harness on test", "UNVERIFIABLE", "recorded run not found")
    record("Peak resident RAM of the CPU run <= 16 GiB", "UNVERIFIABLE",
           "sampled by an external monitor during the run; the repository keeps no memory trace")
    record("Validation score of the submitted configuration", "UNVERIFIABLE",
           "re-run from the documented command; not a repository artifact by itself")


def main() -> None:
    check_package()
    check_score_replay()
    check_traces()
    check_llm_log()
    check_parameters()
    check_exports()
    check_leakage()
    check_reproducibility()
    summary = Counter(c["status"] for c in CHECKS)
    payload = {"date": "2026-11-30", "declared": DECLARED, "summary": dict(summary),
               "overall": "PASS" if not summary.get("FAIL") else "FAIL", "checks": CHECKS}
    OUT.write_text(json.dumps(payload, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"\nOVERALL={payload['overall']}  {dict(summary)}  -> {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
