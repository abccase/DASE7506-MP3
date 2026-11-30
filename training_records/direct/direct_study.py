"""Direct text-to-SQL study for the declared public checkpoint `tscholak/2jrayxos` (T5-large).

Two read-only steps; neither trains anything.

  bench   Generate the checkpoint's own candidates for every task of a split (one beam-search call,
          three beams) and record per beam whether it passes the public example and whether it is
          correct on all grading instances. Labels come from the split's references and are used
          only to score.
  policy  Re-execute recorded SQL to score the rules that choose between those candidates and the
          answer of the no-model harness (a recorded `mp3_sql.predict` run), split by split.

Usage (a Python environment with torch and transformers; a GPU is optional):
    python training_records/direct/direct_study.py bench --split train --out training_records/direct/bench_train.json
    python training_records/direct/direct_study.py policy \
        --run train=outputs/ablations/no-model-train.json --bench train=training_records/direct/bench_train.json \
        --run validation=outputs/ablations/no-model-validation.json --bench validation=training_records/direct/bench_validation.json

The input layout is the checkpoint's documented interface. The agent never sees the database id, so
a fixed placeholder stands in its position and no column values are given:

    [question] | database | [table] : [column] , [column] , ... | [table] : ...
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sqlite3
import time
from collections import Counter
from contextlib import closing
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "MP3_SQL_student_package" / "mp3_sql" / "data"
sys.path.insert(0, str(ROOT / "MP3_SQL_student_package"))
sys.path.insert(0, str(ROOT / "submission"))
from mp3_sql.common import result_fingerprint  # noqa: E402

BEAMS = 3
MAX_NEW_TOKENS = 256
MAX_PROMPT_TOKENS = 1024
SITUATIONS = ("both pass", "only harness passes", "only model passes", "neither passes")


def execute(database: Path, sql: str) -> dict:
    """Read-only execution with the course tools' result shape, in one connection."""
    try:
        with closing(sqlite3.connect(database.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)) as conn:
            conn.execute("PRAGMA query_only=ON")
            cur = conn.execute(sql)
            rows = cur.fetchmany(5001)
            if len(rows) > 5000:
                return {"ok": False, "columns": [], "rows": [], "error": {"type": "RowLimit", "message": ">5000"}}
            return {"ok": True, "columns": [d[0] for d in (cur.description or [])],
                    "rows": [list(r) for r in rows], "error": None}
    except Exception as error:
        return {"ok": False, "columns": [], "rows": [], "error": {"type": type(error).__name__, "message": str(error)[:200]}}


def sql_from_text(text: str) -> str:
    match = re.search(r"\b(with|select)\b", text or "", flags=re.IGNORECASE)
    if not match:
        return ""
    return text[match.start():].replace("\r", " ").replace("\n", " ").strip().rstrip(";").strip()


def build_prompt(question: str, schema: list[dict]) -> str:
    tables = [f"{t['name'].lower()} : {' , '.join(c['name'].lower() for c in t.get('columns', []))}" for t in schema]
    return f"{question} | database | {' | '.join(tables)}"


def load_split(split: str):
    rows = {r["id"]: r for r in (json.loads(line) for line in
                                 (DATA / f"{split}.jsonl").read_text(encoding="utf-8").splitlines() if line.strip())}
    manifest = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))
    references = json.loads((DATA / f"{split}_references.json").read_text(encoding="utf-8"))["tasks"]
    expected = json.loads((DATA / "public_results.json").read_text(encoding="utf-8"))
    return rows, manifest, references, expected


def correct(row, sql, references) -> bool:
    if not sql:
        return False
    for case in references[row["id"]]:
        result = execute(DATA / case["path"], sql)
        if not result["ok"] or result_fingerprint(result, row["ordered"]) != case["expected"]:
            return False
    return True


def bench(split: str) -> list[dict]:
    import torch
    from transformers import AutoTokenizer, T5ForConditionalGeneration

    base = os.environ.get("MP3_BASE_MODEL", "").strip()
    if not base or not (Path(base) / "model.safetensors").is_file():
        raise SystemExit("set MP3_BASE_MODEL to the declared checkpoint directory (model.safetensors)")
    rows, manifest, references, expected = load_split(split)
    torch.set_num_threads(4)
    tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True, trust_remote_code=False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    device = "cuda" if torch.cuda.is_available() and os.environ.get("MP3_DEVICE", "") != "cpu" else "cpu"
    model = T5ForConditionalGeneration.from_pretrained(
        base, local_files_only=True, trust_remote_code=False, use_safetensors=True, torch_dtype=torch.float32
    ).to(device).eval()
    records, started = [], time.perf_counter()
    for index, (tid, row) in enumerate(rows.items()):
        meta = manifest["databases"][row["db_id"]]
        inputs = tokenizer(build_prompt(row["question"], meta["schema"]), return_tensors="pt",
                           truncation=True, max_length=MAX_PROMPT_TOKENS).to(device)
        tick = time.perf_counter()
        with torch.inference_mode():
            output = model.generate(**inputs, num_beams=BEAMS, num_return_sequences=BEAMS,
                                    max_new_tokens=MAX_NEW_TOKENS, early_stopping=True,
                                    output_scores=True, return_dict_in_generate=True)
        candidates = []
        for rank in range(output.sequences.shape[0]):
            sql = sql_from_text(tokenizer.decode(output.sequences[rank], skip_special_tokens=True))
            result = execute(DATA / meta["public_path"], sql) if sql else {"ok": False}
            candidates.append({"rank": rank, "sql": sql, "score": round(float(output.sequences_scores[rank]), 4),
                               "passes_public": bool(result["ok"]) and result_fingerprint(result, row["ordered"]) == expected[tid],
                               "correct": correct(row, sql, references)})
        records.append({"id": tid, "seconds": round(time.perf_counter() - tick, 3), "candidates": candidates})
        if (index + 1) % 60 == 0:
            print(f"  {index + 1}/{len(rows)}  {time.perf_counter() - started:.0f}s", flush=True)
    return records


def rules():
    """Each rule returns True to take the best-ranked beam that passes the public example."""
    out = {
        "harness answer only": lambda v: False,
        "model: best passing beam, else harness": lambda v: v["p_exists"],
        "model only as fallback (harness failed public)": lambda v: v["p_exists"] and not v["h_passes"],
    }
    for threshold in (0.1, 0.2, 0.3, 0.4, 0.5):
        out[f"model first unless harness passes with risk < {threshold}"] = (
            lambda v, t=threshold: v["p_exists"] and not (v["h_passes"] and v["h_risk"] < t))
    for support in (2, 3):
        out[f"model first when >= {support} passing beams agree or harness failed"] = (
            lambda v, s=support: v["p_exists"] and (v["p_votes"] >= s or not v["h_passes"]))
    return out


def policy(runs: dict[str, Path], benches: dict[str, Path]) -> dict:
    from reranker import FPReranker, extract_reranker_features
    from static_audit import SchemaCatalog

    reranker = FPReranker(None)
    hints = json.loads((DATA / "repair_hints.json").read_text(encoding="utf-8"))
    tables: dict[str, dict] = {}
    for split in runs:
        rows, manifest, references, expected = load_split(split)
        answers = {p["id"]: p["sql"] for p in json.loads(runs[split].read_text(encoding="utf-8"))["predictions"]}
        beams = {r["id"]: r["candidates"] for r in json.loads(benches[split].read_text(encoding="utf-8"))["records"]}
        facts, situations = [], {key: Counter() for key in SITUATIONS}
        for tid, row in rows.items():
            meta = manifest["databases"][row["db_id"]]
            sql = answers[tid]
            result = execute(DATA / meta["public_path"], sql)
            h_passes = result["ok"] and result_fingerprint(result, row["ordered"]) == expected[tid]
            try:
                feats, _ = extract_reranker_features(
                    sql=sql, source="draft" if sql == row["issue_sql"] else "hint", cat=SchemaCatalog(meta["schema"]),
                    question=row["question"], ordered=row["ordered"], example=row["example"],
                    feedback={"ok": bool(result["ok"]), "columns": result["columns"], "rows": result["rows"][:8]},
                    probe_report=None, hint_sqls=list(hints.get(tid, {}).get("suggestions", [])))
                risk = float(reranker.fp_risk(feats))
            except Exception:
                risk = 0.0
            passing = [b for b in beams[tid] if b["passes_public"]]
            best = passing[0] if passing else None
            facts.append({
                "h_passes": h_passes, "h_right": correct(row, sql, references), "h_risk": risk,
                "p_exists": best is not None, "p_right": bool(best and best["correct"]),
                "p_votes": sum(1 for b in passing if b["sql"] == best["sql"]) if best else 0,
            })
            key = ("both pass" if h_passes and best else "only harness passes" if h_passes else
                   "only model passes" if best else "neither passes")
            situations[key]["tasks"] += 1
            situations[key]["harness right"] += int(facts[-1]["h_right"])
            situations[key]["model right"] += int(facts[-1]["p_right"])
        tables[split] = {"n": len(rows), "situations": situations,
                         "rules": {name: sum(1 for v in facts if (v["p_right"] if take(v) else v["h_right"]))
                                   for name, take in rules().items()}}
    return tables


def main() -> None:
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    run_bench = commands.add_parser("bench")
    run_bench.add_argument("--split", choices=("train", "validation", "test"), required=True)
    run_bench.add_argument("--out", type=Path, required=True)
    run_policy = commands.add_parser("policy")
    run_policy.add_argument("--run", action="append", required=True, help="split=path to a no-model predict output")
    run_policy.add_argument("--bench", action="append", required=True, help="split=path to a bench record")
    run_policy.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.command == "bench":
        records = bench(args.split)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"split": args.split, "beams": BEAMS, "records": records}, indent=1), encoding="utf-8")
        rank0 = sum(r["candidates"][0]["correct"] for r in records)
        any_beam = sum(any(c["correct"] for c in r["candidates"]) for r in records)
        print(f"rank-0 beam correct {rank0}/{len(records)} | any beam correct {any_beam} | written to {args.out}")
        return
    runs = {key: Path(value) for key, value in (item.split("=", 1) for item in args.run)}
    benches = {key: Path(value) for key, value in (item.split("=", 1) for item in args.bench)}
    tables = policy(runs, benches)
    for split, table in tables.items():
        print(f"== {split} (N={table['n']}) ==")
        for key, count in table["situations"].items():
            print(f"  {key:22s} tasks {count['tasks']:4d} | harness right {count['harness right']:4d} | "
                  f"passing beam right {count['model right']:4d}")
        for name, count in table["rules"].items():
            print(f"  {name:66s} {count:4d}")
    if args.out:
        args.out.write_text(json.dumps(tables, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
