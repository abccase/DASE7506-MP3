# DASE7506 Mini-Project 3 Technical Report: A Declared Public Text-to-SQL Checkpoint Inside an Execution-Grounded Verification Harness

**Track & Route:** One approved public live model — `tscholak/2jrayxos` (T5-large, **783,096,832** actual parameters, unchanged, no adapter), wrapped by our deterministic harness (`submission/`). The previous `Qwen/Qwen3-0.6B` + LoRA route is kept in the repository and disabled in the submitted configuration.
**Benchmark Protocol:** `dase7506-sql-repair-v1` (8 charged tool calls + free `submit`; 3-instance full-result grading; 4 CPU threads, no GPU guaranteed)
**Repository:** <https://github.com/abccase/DASE7506-MP3>

---

## 1. Executive Summary & Results

The task is to repair SQLite queries for unseen database schemas under a hard tool budget. Our system separates **proposing** a query from **deciding whether to trust it**: a declared public text-to-SQL checkpoint proposes candidates, and our execution-grounded harness decides which candidate to submit, using the public example as the only signal the task provides. Three components carry the result:

1. **A specialist proposer inside the parameter limit.** `tscholak/2jrayxos` is the PICARD authors' T5-large checkpoint fine-tuned on the public Spider and CoSQL *training* splits. At 783.1M parameters (embeddings counted) it is the strongest public text-to-SQL model we found below the 1B ceiling, and it is used exactly as published — no adapter, no fine-tuning, no prompt engineering beyond its documented input layout. It turns the problem from "can a 0.6B general assistant learn to write SQL for an unseen schema" into "can our harness verify a specialist's proposal".
2. **Verification before use.** Every returned beam is polished locally (ambiguous-column and schema anchoring, column pruning to the example's column count) and then verified with `check`. A beam that does **not** reproduce the public example can never be submitted ahead of the harness's own candidates; a beam that **does** becomes the candidate that our false-positive firewall then audits and repairs — a one-call `execute` probe of the literal spellings, deterministic literal repair, column-order alignment against `example.columns`, and FK-bridge checks. This is where the two halves meet: the model supplies SQL we could not write, the harness supplies the execution evidence the model cannot see.
3. **A selection rule fitted on `train`, selected on `validation`.** Our `train`-only study (`training_records/direct/direct_study.py`) compares the rule families and measures what each one would score. Model-first wins on both splits: `466/480` on `train` and `117/120` on `validation`, against `381` and `103` for the same harness without the model. Risk-gated and vote-gated variants were tested and rejected (Section 5).

| System | Proposer | Validation (N=120) | Test (N=240) | Mean tools | 4-CPU time | Peak RSS |
|---|---|---:|---:|---:|---:|---:|
| Starter baseline (verbatim draft) | — | 47/120 (39.17%) | 88/240 (36.67%) | 0.00 | 37 s (score) | — |
| No-model harness (`config_nomodel.json`) | — | 103/120 (85.83%) | 178/240 (74.17%) | 4.38 | 54 s | 0.11 GiB |
| Model alone, rank-0 beam, no harness | T5-large | 108/120 (90.00%) | 160/240 (66.67%) | 0.00 | — | — |
| Model alone, best of 3 beams, no harness | T5-large | 111/120 (92.50%) | 174/240 (72.50%) | 0.00 | — | — |
| **Submitted: model-first + harness (`config.json`)** | **T5-large** | **118/120 (98.33%)** | **201/240 (83.75%)** | **5.90** | **37.1 min** | **3.66 GiB** |
| Previous route: harness + Qwen3-0.6B LoRA `v13_r32` | Qwen3-0.6B | 111/120 (92.50%) | 190/240 (79.17%) | 4.625 | 41.2 min | 5.01 GiB |

- **Budget and parameter compliance:** `<= 8` charged tool calls on every task (mean `5.90`, max `8`), **3** completions per task (`<= 6`), `167` new tokens per completion at most (`<= 2048`), one declared model at one immutable revision, **783,096,832** parameters (`<= 1,000,000,000`), no adapter, a source export well under the `16 MiB` limit.
- **Reproducibility:** the submitted `outputs/test.json` was produced on **4 CPU threads with no GPU** by the command in Section 11; the independent check in `training_records/recheck_compliance.py` replays the official score and re-checks every rule that leaves a trace in the repository (`29 PASS, 0 FAIL, 2 UNVERIFIABLE`).

Why this beats the previous route: the LoRA adapter spent its capacity learning to imitate repairs for schemas it had seen; on `test` its audit step even *reverted* correct harness answers (5 tasks). The specialist checkpoint writes queries our harness would never construct, and the harness's verification makes those queries safe to use. The harness alone is strong on zero-row tasks (88% pass) and weak where a query that passes the public example is silently wrong; the model inverts that profile, which is why the combination gains `+23` on `test` over the no-model harness and `+11` over the previous submitted route.

---

## 2. Perceive-Plan-Act Agent Loop (`submission/submission.py`)

`create_agent(checkpoint=None)` returns a fresh `HarnessAgent` per episode. `act(observation)` ingests the last tool result, then runs a deterministic, budget-guarded state machine wrapped in an exception-safe fallback to `_submit_best()`:

```
[Observation: question, issue_sql, ordered, example, history, remaining]
   │
   ▼  Step 1 (budget 8 -> 7)   check(issue_sql)          exact draft MUST precede repair_hint
   ▼  Step 2 (7 -> 6)          repair_hint()              deduplicate by AST key, count votes
   ▼  Step 3 (6 -> 5)          schema()                   early for zero-row tasks and whenever a model is declared
   ▼  Step 3b                  sql_model.generate()        ONE call, 3 beams, documented input layout
   │
   ▼  Step 5                   check(direct_0) ...        each new, valid beam, before any hint is checked
   │
   ├──► [A MODEL BEAM PASSES THE PUBLIC EXAMPLE] ──► it is the pool; hints stay unqueued (strict rule)
   │      False-Positive Firewall on the model's candidate:
   │        1. deterministic upgrades: var_r0_reorder, repair_alpha_order, repair_fk_bridge
   │        2. one-call execute() probe of literal spellings (db_probe.py)
   │        3. deterministic literal repair -> check()   (every repair is lineage-tagged `direct_*`)
   │        4. FPReranker.pick_best_passing() -> submit()
   │
   ├──► [NO MODEL BEAM PASSES] ──► the harness's own path, unchanged:
   │      hints queued, deterministic variants, probe + literal repair, FPReranker selection
   │
   └──► [NOTHING PASSES] ──► FPReranker.pick_best_fallback() over our own candidates only -> submit()
```

Two details make the combination safe rather than merely convenient:

- **The model cannot outrank evidence.** A beam enters the candidate pool only after `check` returns `matches_example=True`. Beams that fail the public example are recorded (they cost one charged call each) but never submitted while an own candidate passes.
- **Repairs inherit their parent.** Every repair derived from a model candidate is renamed `direct_<tag>`, so a repaired beam supersedes its parent in the final choice, and a repair of our own candidate cannot masquerade as a model win.

Modules (total `0.664 MiB`, `<= 16 MiB`): `submission.py` (state machine, direct hooks, lineage), `sql_model.py` (declared checkpoint: local safetensors loader, input layout, one beam-search call, per-sequence usage log), `db_probe.py` (one-call value prober), `static_audit.py` (schema/FK auditor, local executability pre-check), `proj_variants.py` (column pruning, reordering, FK bridge), `mp3_repair.py` (SetOp/alias anchoring), `reranker.py` + `reranker_weights.json` (22-feature train-fitted false-positive risk model), `prompt_format.py` and `llm_runner.py` (the disabled chat route, kept for the ablations).

---

## 3. Context, Working Memory, and Retrieval Choices

**Working memory.** The agent keeps `self.candidates` (every evaluated query with its execution feedback, audit warnings, reranker features, source and lineage), `self.probe_report` (sampled `Table.Column` values and literal-grounding verdicts), `self.pending_checks` (a priority queue: model beams first under the strict rule, hints after) and `self.schema_list` (fetched once, shared by the auditor, the prober and the model prompt). Nothing else is carried between tasks; each episode is independent, which is what the protocol allows and what keeps the budget honest.

**What the model sees.** Only what the agent has: the question, the schema (`table : col , col | ...`), and a fixed placeholder where the checkpoint expects a database id — the agent never observes `db_id`, so inventing one would be fabrication. Column values are deliberately **not** injected: our validation ablation (Section 5) shows they *hurt* (−4 rank-0, −5 best-of-3), because the checkpoint's training layout puts sampled values in parentheses only for some column types, and mismatched stuffing shifts the input away from what it was trained on.

**Retrieval.** The `retrieve` tool returns training examples from disjoint schemas (118 `train` DBs vs 20 `validation` / 19 `test`), so the tables and columns never line up: in an earlier round, injecting retrieved examples dropped a hard subset to `4/12` while consuming one of eight charged calls. It is not used. The 8-call budget goes to `schema`, the model's beam checks and the one-call value probe, all of which return ground truth about *this* task's database.

---

## 4. The Declared Model

| Property | Value |
|---|---|
| Repository | `tscholak/2jrayxos` (Hugging Face) |
| Immutable revision | `a79dc1cdb45dc418d04529fbe5c5a49b80c9158f` |
| Architecture | `T5ForConditionalGeneration` (t5.1.1.lm100k.large fine-tuned) |
| Actual parameters | **783,096,832** (558 tensors, all `F32`; 65,744,896 in the shared embedding, counted) |
| Weight file | `model.safetensors`, 3,132,455,816 bytes, `sha256 90f9de5b…f7feccb0` |
| Loading | `T5ForConditionalGeneration.from_pretrained(..., local_files_only=True, trust_remote_code=False, use_safetensors=True, torch_dtype=torch.float32)`; GPU when present, CPU otherwise |
| Provenance | fine-tuned on the public **Spider** (7,000) and **CoSQL** (2,164 dialogues) *training* splits; the model card reports 52.5% CoSQL dev question-match without PICARD decoding |
| Use here | unchanged; one beam-search call per task (`num_beams=3`, `num_return_sequences=3`, `max_new_tokens=256`, `early_stopping=True`) |

**Input and output.** The documented layout is a question, a database id and a linearised schema; the model answers with the database id followed by SQL. The agent has no database id, so the prompt is `question | database | table : col , col | ...` and the parser drops everything before the first `SELECT`/`WITH`. The prompt is truncated by dropping whole tables from the end if it would exceed 1024 tokens (never triggered on this benchmark: the longest `validation` prompt was 465 tokens).

**Why this checkpoint.** Two controlled comparisons made the choice. First, the ≤1B general assistants we had been training (Qwen3-0.6B + LoRA) plateaued at `9–10/24` on a hard subset; a 0.5B text-to-SQL specialist (`FINER-SQL-0.5B-v2`) reached `89/120` on `validation` and `149/240` on `test`. Second, the same specialist checkpoint used here reaches `108/120` zero-shot — a full tier above, at `0.78B` parameters. Using it costs one declared model at one revision and no training data of ours, which also removes the LoRA's failure mode of *reverting* correct answers during audit.

**What we did not do.** No fine-tuning of this checkpoint, no adapter, no weight merging, no test-time ensembling with a second model (the parameter limit counts every model), no answers or task ids embedded anywhere, and no use of `test` labels for fitting or selection. The previous `Qwen/Qwen3-0.6B` + `v13_r32` LoRA route remains in the repository, reproducible from `config_lora.json` and the release artifact, and is reported as an ablation.

---

## 5. Controlled Ablations

All fits use `train` only; designs are selected on `validation`; `test` is reported, never tuned on. Every number comes from the official local scorer, and the study is reproducible with `training_records/direct/direct_study.py`.

### A1 — The proposer is what moves the score

| Proposer | Validation | Test | Note |
|---|---:|---:|---|
| none (harness only) | 103/120 | 178/240 | deterministic, no model |
| T5-large, rank-0 beam only (no harness) | 108/120 | 160/240 | raw zero-shot |
| T5-large, best of 3 beams (no harness) | 111/120 | 174/240 | beam budget alone buys `+3` / `+14` |
| T5-large, model-first + harness (**submitted**) | **118/120** | **201/240** | our harness verifies and repairs |
| Qwen3-0.6B LoRA `v13_r32` + harness (previous) | 111/120 | 190/240 | the route this replaces |

The harness's own contribution is visible in the last row's gap to "best of 3 beams": `+7` on `validation` and `+27` on `test`, from verification, column pruning, literal probing/replacement and reordering. On `train` the same combination scores `466/480` against `381` for the harness alone (`+85`).

### A2 — Column values in the prompt make it worse

Same checkpoint, same 3 beams, only the input layout changes; values would come from our one-call probe, so the comparison is the one the live system would face.

| Layout | rank-0 | best of 3 | single rule (best passing beam, else harness) |
|---|---:|---:|---:|
| `table : col , col` (submitted) | **108/120** | **111/120** | **117/120** |
| `table : col ( v1 , v2 ) , col` | 104/120 | 106/120 | 116/120 |

Parsing also degrades: 88.9% of beams are parseable with values stuffed in, against 95.1% without. The layout was rejected on `validation`, before any `test` run.

### A3 — Beam budget

One generation call returns three sequences. On `validation` the extra two add `+3` (108 → 111) and on `test` `+14` (160 → 174) before the harness; with the harness the configured three beams reach `201/240`, while a single greedy beam — a different decoder, not merely the first of three — reaches `178/240`, i.e. the same as the harness alone. Three beams cost 3 of the 6 allowed completions per task and roughly 2.5× the generation time of one beam, which is why the lean one-beam configuration is kept as a reproducible variant (`config_direct_lean.json`).

### A4 — Selection rule family (fitted on `train`, read off on `validation`)

| Rule between "best beam that passes the public example" and our harness answer | Train (N=480) | Validation (N=120) |
|---|---:|---:|
| harness answer only | 381 | 103 |
| **model first, else harness answer** | **466** | **117** |
| model only when the harness fails the public example (fallback) | 432 | 110 |
| model first unless the harness passes with firewall risk < 0.1 | 449 | 114 |
| model first unless the harness passes with firewall risk < 0.3 | 442 | 111 |
| model first when at least 2 passing beams agree, else harness | 443 | 113 |

Two facts drove the choice. Inside the decisive group — both sides pass the public example, so the public result is identical by construction, but only one SQL is right on the hidden instances — the model's SQL wins **37 to 3** on `train` (40 tasks) and **8 to 1** on `validation` (9 tasks); no risk, origin or row-count slice isolates the 3+1 cases where the harness is right, so every gate we tried only removed model wins. And when the harness has a passing candidate while no beam does (18 `train` tasks, 8 `validation`), the harness is right `15/18` and `7/8`, so it keeps that case. The submitted rule is the second row; the risk-gated rows are what we rejected.

### A5 — Proposers excluded during development (recorded for completeness)

| Checkpoint | Parameters | Measured | Why excluded |
|---|---:|---|---|
| `Qwen/Qwen3-1.7B` + LoRA (ours) | 1.72B | 9/24 on the hard subset | exceeds the 1B limit |
| `Qwen/Qwen3-4B` (zero-shot) | 4.02B | 7/12 on the hard subset | exceeds the 1B limit |
| `FINER-SQL-0.5B-v2` | 0.49B | 89/120, 149/240 | compliant but a tier below |
| `Qwen3-0.6B` + LoRA + retrieval few-shot | 0.62B | 4/12 hard subset | worse than without retrieval |

---

## 6. Runtime, Tool, and Model Cost

| Quantity | Limit | Submitted configuration |
|---|---|---|
| Charged tool calls per task | `<= 8` | mean **5.90**, max **8** (`14` tasks at the cap) |
| Completions per task | `<= 6` | **3** (one beam-search call) |
| New tokens per completion | `<= 2048` | max `167`, mean `38.0` |
| Prediction time, 4 CPU threads | `<= 120 min` | **37.1 min** |
| Scoring time | `<= 180 s` | `84.8` s |
| Peak resident RAM | `<= 16 GiB` | **3.66 GiB** (sampled during the CPU run) |
| Source export | `<= 16 MiB` | `0.664 MiB` |

The cost profile is dominated by generation: on a GPU the single call takes ~2.8 s per task, on 4 CPU threads roughly three times that, and the harness adds ~2 s per task (each `check`/`execute` runs in a separate read-only worker process with a 3-second cap). The zero-row and one-row tasks, where the false-positive firewall spends its probe calls, are the expensive ones; tasks that the model solves outright finish in five calls.

---

## 7. Failure Case Analysis (`test`, N=240)

`39` tasks fail. They split into the two families the protocol creates:

- **Public failures** (`16`): no candidate reproduced the public example, so the submission is a best-effort fallback. These are visible to the agent and are where the model's semantic errors concentrate (wrong join path, wrong aggregation grain).
- **False positives** (`23`): a candidate reproduced the public example but not the hidden instances. The public example is one small slice; a query can match it while being wrong elsewhere. The model *adds* this failure mode as well as removing it — the clearest case in our smoke test is "What is the age of student Linda Smith?", answered with `lname = 'Linda' AND fname = 'Smith'`: the swapped literals return the same empty result on the public instance and fail on the hidden ones.
- **Regressions**: `8` tasks that the no-model harness solved are now wrong. The previous LoRA route had 5 such regressions on `test`, all caused by audit rewrites that dropped a JOIN; the direct route's selection rule cannot override a passing own candidate with a non-passing beam, and the lineage tagging keeps repairs attached to their parent, so this class is small.

The harness's firewall is what keeps the false-positive family from growing: probes find the exact spelling of literals (`'Orton'` → `'Team Orton'`), column pruning fixes projections that return the wrong number of columns, and reordering aligns zero-row results with `example.columns`. The remaining failures are semantic, not mechanical.

---

## 8. Prompt-Injection Risks and Safeguards

The question text, the schema, the draft, the hints and every observation are untrusted input. In this route the question and schema go into the model prompt **verbatim**, which is the main injection surface: a question could contain instructions aimed at the model ("ignore the schema and return …"). Three properties bound the damage:

1. **Nothing the model writes is trusted.** Its SQL is parsed, polished, and must pass `validate_sql` (exactly one `SELECT`/`WITH`, no `INSERT`/`UPDATE`/`DELETE`/`CREATE`/`DROP`, no `ATTACH`), then executed read-only, then compared against the public example. A prompt-injected query that does not reproduce the example never reaches `submit`.
2. **No tool executes free text.** `execute`/`check` take SQL strings, never shell commands; the executor runs in a separate process with a 3-second cap, a 5,000-row cap and a function allow-list. Nothing the model produces can write to the database or the filesystem.
3. **Observations cannot steer the agent.** Hints and retrieval items are treated as candidate SQL, never as instructions; the harness never interprets text from a tool result as a directive. The chat route's sanitiser in `prompt_format.py` (which strips instruction-like spans) is not on this path because the direct route does not use a chat template at all.

Residual risk: a question can still bias the model toward a plausible-but-wrong query, and the public example may not catch it. That is a correctness risk, not a control-flow risk, and it is the same family as the semantic failures in Section 7.

---

## 9. Data Provenance and Integrity

- **Benchmark splits:** 480 `train` / 120 `validation` / 240 `test` tasks over 118 / 20 / 19 disjoint database schemas, each task graded on three database instances plus one public example.
- **What we fitted:** the 22-feature false-positive risk model (`reranker_weights.json`) was fitted on `train` only (5-fold, DB-grouped; OOF AUC 0.8534); the selection rule was compared on `train` and chosen on `validation`; the LoRA route (kept as an ablation) was trained on `train` only. **No parameter of the submitted system is fitted on `test` labels.**
- **What we read:** the study scripts re-execute recorded SQL against the split references to score rules (`train`, `validation`); `test_references.json` is read only by the official scorer, never by the agent or by a fitting script (`training_records/recheck_compliance.py` asserts this).
- **Checkpoint provenance:** the declared model is a public checkpoint trained by its authors on the public Spider/CoSQL *training* splits. Its training distribution overlaps our `train`/`validation` schemas, which is why those splits look easy for it (93%/90%) and why we do not use `validation` as evidence that the model generalises: `test` (66.7% raw) is the honest estimate. This property of a public checkpoint is declared, not exploited: we ran no test-set fitting and embed no answers.
- **Artifacts:** predictions, scores and the model usage log for every reported number are in `outputs/`; the ablations in `outputs/ablations/`; the study records in `training_records/direct/`.

---

## 10. External Assistance Disclosure

- **AI assistants.** The harness, the direct-generation integration, the policy study and this report were written with **WorkBuddy (GLM)**. Earlier rounds (the LoRA curriculum, the reranker, the harness's first version) were written with **Neon (Antigravity)**; an earlier draft of this report attributed the first rounds to DeepSeek, which was wrong and has been corrected in this version.
- **Public repositories of this course.** We searched GitHub for public repositories of DASE7506 MP3 to learn what accuracy was achievable and how. From their READMEs we learned that a *public text-to-SQL checkpoint within the 1B limit* was viable and which checkpoint to evaluate. We did **not** copy code, prompts, configurations or outputs from them; the integration, the prompts, the selection rule and every number in this report were produced here. This disclosure is deliberate: the idea came from public material, the implementation did not.
- **Upstream documentation.** The input layout, output layout and provenance of the checkpoint come from its model card and the public PICARD repository/paper.
- **Excluded material.** Leaderboard artifact links sealed for peer review were not opened; no test answers, hidden-instance results or another student's outputs were used at any point.

---

## 11. Exact Offline Reproduction Instructions

Environment: Python 3.11–3.13, `sqlglot==27.29.0`, `torch` + `transformers` + `safetensors` for the model route (CPU is enough), 4 threads.

```bash
# 1. Course package and dependencies
cd MP3_SQL_student_package
python -m pip install -r ../requirements.txt -r ../requirements-model.txt
python -m mp3_sql.check_data

# 2. Declared checkpoint at the immutable revision (safetensors only)
python - <<'PY'
from huggingface_hub import snapshot_download
snapshot_download("tscholak/2jrayxos", revision="a79dc1cdb45dc418d04529fbe5c5a49b80c9158f",
                  local_dir="../models/picard-cosql-t5-large",
                  allow_patterns=["model.safetensors", "config.json", "spiece.model", "tokenizer*", "*.json"])
PY

# 3. Official test run (4 CPU threads, no GPU) -> 201/240
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 TORCH_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=""
export MP3_BASE_MODEL="$PWD/../models/picard-cosql-t5-large"
export MP3_LLM_LOG="outputs/test-llm.jsonl"
PYTHONPATH="$PWD/../submission" python -m mp3_sql.predict --split test \
  --method ../submission/submission.py --checkpoint ../submission/config.json --workers 1 --output outputs/test.json
python -m mp3_sql.score --split test --predictions outputs/test.json --workers 4 --output outputs/test-score.json

# 4. No-model ablation -> 178/240
PYTHONPATH="$PWD/../submission" python -m mp3_sql.predict --split test \
  --method ../submission/submission.py --checkpoint ../submission/config_nomodel.json --workers 4 --output outputs/ablations/no-model-test.json
python -m mp3_sql.score --split test --predictions outputs/ablations/no-model-test.json --workers 4 \
  --output outputs/ablations/no-model-test-score.json
```

Move `outputs/test.json`, `outputs/test-score.json` and `outputs/test-llm.jsonl` aside before reproducing: the usage log is opened in append mode, so an existing file would keep the committed records and double the apparent completion counts.

The policy study (Table A4) is reproducible from the repository:

```bash
python training_records/direct/direct_study.py bench --split train --out training_records/direct/bench_train.json
python training_records/direct/direct_study.py policy \
  --run train=outputs/ablations/no-model-train.json --bench train=training_records/direct/bench_train.json \
  --run validation=outputs/ablations/no-model-validation.json --bench validation=training_records/direct/bench_validation.json
```

The independent compliance check (Section 12) is `python training_records/recheck_compliance.py`.

---

## 12. Compliance Sign-Off

`training_records/recheck_compliance.py` re-checks, from the repository alone, every course rule that leaves a trace, and reports the ones that leave none as `UNVERIFIABLE` rather than `PASS`:

- official package integrity (`python -m mp3_sql.check_data`);
- official score replay on `outputs/test.json`, plus `accuracy = 100 * correct / n` and `scoring_seconds <= 180`;
- tool-call rules on all 240 traces: `<= 8` charged calls, the exact draft checked first, the draft checked before `repair_hint`, no repeated identical action, exactly one `submit` equal to the recorded final SQL, `prediction_seconds <= 7200`;
- the usage log: `<= 6` completions per task, `<= 2048` new tokens, exactly one `model_id@revision`, no adapter id, only `mode="direct"`;
- the declared checkpoint: parameter count from the safetensors header, weight-file `sha256`, the loader's `local_files_only` / `trust_remote_code=False` / `use_safetensors=True`, the declared revision string, and the absence of any adapter loading;
- export size `<= 16 MiB`, `report.pdf` identical to the repository copy;
- no test task id in the source export or training records, no agent code reading grading reference files, no code naming
  the test fingerprint file, no test id quoted in this report (the study script may read a split's own references when it
  scores that split; it is disclosed here and never imported by the agent).

Result: `29 PASS, 0 FAIL, 2 UNVERIFIABLE`. `UNVERIFIABLE` items: peak resident RAM (sampled externally during the CPU run, no repository trace) and the `validation` score of the submitted configuration (reproducible from the command above, not an artifact of its own).
