"""Live text-to-SQL with one declared public checkpoint: `tscholak/2jrayxos` (T5-large, 783M).

The checkpoint is used unchanged: no adapter, no training. Loading is local and safetensors-only with
`trust_remote_code=False`; the directory comes from `MP3_BASE_MODEL`. One beam-search call returns
up to `beams` completed sequences. Every returned sequence is written to the usage log
(`MP3_LLM_LOG`) and counted as one completion toward the per-task limit.

Input layout is the checkpoint's documented interface. The agent never sees the database id, so a
fixed placeholder stands in its position; column values are not provided.

    [question] | database | [table] : [column] , [column] , ... | [table] : ...
"""
from __future__ import annotations

import json
import os
import re
import sys
import threading
import time
from collections import Counter
from pathlib import Path
from typing import Any

CANONICAL_MODEL_ID = "tscholak/2jrayxos"
CANONICAL_REVISION = "a79dc1cdb45dc418d04529fbe5c5a49b80c9158f"
MAX_COMPLETIONS_PER_TASK = 6
MAX_PROMPT_TOKENS = 1024
MAX_TABLES_DROPPED = 64

_LOCK = threading.RLock()  # reentrant: logging happens while a generation holds the lock
_CACHE: dict[str, Any] = {}
_TASK_CALLS: Counter = Counter()


def _base_dir() -> str:
    """Directory of the declared checkpoint: `MP3_BASE_MODEL`, else the documented default."""
    env_val = os.environ.get("MP3_BASE_MODEL", "").strip()
    if env_val:
        return env_val
    for candidate in ("models/picard-cosql-t5-large", "../models/picard-cosql-t5-large"):
        if Path(candidate).is_dir():
            return candidate
    return "models/picard-cosql-t5-large"


def available() -> bool:
    """True when the declared checkpoint can be loaded (and has not failed to load before)."""
    if _CACHE.get("error"):
        return False
    base = _base_dir()
    if not base:
        return False
    folder = Path(base)
    return (folder / "model.safetensors").is_file() and (folder / "config.json").is_file()


def remaining_completions(task_id: str) -> int:
    return max(0, MAX_COMPLETIONS_PER_TASK - _TASK_CALLS[task_id])


def reset_task_budget(task_id: str | None = None) -> None:
    with _LOCK:
        if task_id is None:
            _TASK_CALLS.clear()
        else:
            _TASK_CALLS.pop(task_id, None)


def _log_record(record: dict[str, Any]) -> None:
    log_path = os.environ.get("MP3_LLM_LOG", "").strip() or "outputs/llm_usage.jsonl"
    try:
        path = Path(log_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with _LOCK, path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    except Exception:
        pass


def _load(threads: int = 4) -> dict[str, Any]:
    """Load once per process; float32 on a GPU when one is given, otherwise on the CPU."""
    base = _base_dir()
    if _CACHE.get("key") == base:
        return _CACHE
    with _LOCK:
        if _CACHE.get("key") == base:
            return _CACHE
        try:
            import torch
            from transformers import AutoTokenizer, T5ForConditionalGeneration

            torch.set_num_threads(threads)
            tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True, trust_remote_code=False)
            if tokenizer.pad_token is None:
                tokenizer.pad_token = tokenizer.eos_token
            model = T5ForConditionalGeneration.from_pretrained(
                base, local_files_only=True, trust_remote_code=False,
                use_safetensors=True, torch_dtype=torch.float32)
            on_gpu = torch.cuda.is_available() and os.environ.get("MP3_DEVICE", "").strip().lower() != "cpu"
            model = model.to("cuda" if on_gpu else "cpu").eval()
            _CACHE.clear()
            _CACHE.update({"key": base, "model": model, "tokenizer": tokenizer, "torch": torch,
                           "device": "cuda" if on_gpu else "cpu"})
        except Exception as error:  # report once, then behave as if no model were declared
            _CACHE["error"] = f"{type(error).__name__}: {error}"
            print(f"[sql_model] checkpoint not usable, continuing without it: {_CACHE['error']}",
                  file=sys.stderr, flush=True)
    return _CACHE


def table_text(table: dict) -> str:
    columns = " , ".join(str(column.get("name", "")).lower() for column in table.get("columns", []))
    return f"{str(table.get('name', '')).lower()} : {columns}"


def sql_from_text(text: str) -> str:
    """The SQL part of a decoded sequence (the checkpoint may echo the database id first)."""
    match = re.search(r"\b(with|select)\b", text or "", flags=re.IGNORECASE)
    if not match:
        return ""
    sql = text[match.start():].replace("\r", " ").replace("\n", " ").strip()
    return sql.rstrip(";").strip()


def build_prompt(question: str, schema: list[dict]) -> str:
    """Question followed by the schema; if too long for the model, whole tables go from the end."""
    cache = _CACHE.get("tokenizer")
    tables = [table_text(table) for table in schema]
    if cache is None:
        return f"{question} | database | {' | '.join(tables)}"
    dropped = 0
    while tables and dropped < MAX_TABLES_DROPPED:
        prompt = f"{question} | database | {' | '.join(tables)}"
        if len(cache(prompt, add_special_tokens=True)["input_ids"]) <= MAX_PROMPT_TOKENS:
            return prompt
        tables.pop()
        dropped += 1
    return f"{question} | database | {' | '.join(tables)}"


def generate(task_id: str, question: str, schema: list[dict], beams: int = 3,
             max_new_tokens: int = 256) -> list[dict[str, Any]]:
    """Up to `beams` candidates `[{'sql', 'score', 'text'}]` in the model's own rank order."""
    beams = max(1, min(int(beams), remaining_completions(task_id)))
    if beams < 1 or not schema:
        return []
    cache = _load()  # outside the generation lock: `_load` takes the same (non-reentrant) lock
    if "model" not in cache:
        return []
    with _LOCK:
        torch, tokenizer, model = cache["torch"], cache["tokenizer"], cache["model"]
        prompt = build_prompt(question, schema)
        inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=True).to(cache["device"])
        started = time.perf_counter()
        with torch.inference_mode():
            output = model.generate(
                **inputs, num_beams=beams, num_return_sequences=beams,
                max_new_tokens=int(max_new_tokens), early_stopping=True,
                output_scores=True, return_dict_in_generate=True)
        elapsed = round(time.perf_counter() - started, 3)
        _TASK_CALLS[task_id] += beams
        scores = output.sequences_scores
        prompt_tokens = int(inputs["input_ids"].shape[1])
        completion_tokens = int(output.sequences.shape[1])
        out: list[dict[str, Any]] = []
        for rank in range(output.sequences.shape[0]):
            text = tokenizer.decode(output.sequences[rank], skip_special_tokens=True)
            score = float(scores[rank]) if scores is not None else 0.0
            _log_record({
                "task_id": task_id, "mode": "direct", "beam_rank": rank, "sequence_score": round(score, 4),
                "model_id": os.environ.get("MP3_MODEL_ID", CANONICAL_MODEL_ID),
                "model_revision": CANONICAL_REVISION, "adapter_id": None, "enable_thinking": False,
                "prompt": prompt, "prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens,
                "generated_text": text, "elapsed_sec": elapsed,
            })
            out.append({"sql": sql_from_text(text), "score": score, "text": text})
    return out
