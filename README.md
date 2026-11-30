# DASE7506 Mini-Project 3: Execution-Grounded Verification of a Declared Text-to-SQL Checkpoint

An execution-grounded SQL repair agent that combines a deterministic Perceive-Plan-Act harness (`submission/`) with **one declared public model used unchanged**: `tscholak/2jrayxos` (T5-large, **783,096,832** parameters, immutable revision `a79dc1c…`). The model proposes; the harness verifies every candidate against the public example, probes the database for literal spellings, repairs deterministically, and decides what to submit. No adapter, no fine-tuning, no second model.

## Official Results (4 CPU Threads, 3-Instance Grading)

| System | Route | Validation (N=120) | Test (N=240) | Mean tools | 4-CPU time | Peak RSS |
|---|---|---:|---:|---:|---:|---:|
| Starter Baseline (`issue_sql` draft) | No LLM | 47/120 (39.17%) | 88/240 (36.67%) | 0.00 | 37 s (score) | — |
| No-model harness (`config_nomodel.json`) | No LLM | 103/120 (85.83%) | 178/240 (74.17%) | 4.38 | 54 s | 0.11 GiB |
| Model alone, rank-0 beam | T5-large | 108/120 (90.00%) | 160/240 (66.67%) | 0.00 | — | — |
| Model alone, best of 3 beams | T5-large | 111/120 (92.50%) | 174/240 (72.50%) | 0.00 | — | — |
| **Submitted (`submission/` + declared checkpoint)** | **Live LLM** | **118/120 (98.33%)** | **201/240 (83.75%)** | **5.90** | **37.1 min** | **3.66 GiB** |
| Previous route (`Qwen/Qwen3-0.6B` + LoRA `v13_r32`, kept as ablation) | Live LLM | 111/120 (92.50%) | 190/240 (79.17%) | 4.63 | 41.2 min | 5.01 GiB |

- **Budget & parameter compliance:** `<= 8` charged tool calls per task (mean `5.90`, max `8`), **3** completions per task (`<= 6`), `167` new tokens per completion at most (`<= 2048`), one declared model at one immutable revision, **783,096,832** parameters (`<= 1,000,000,000`, embeddings counted), no adapter, and a source export well under the `16 MiB` limit.

## Repository Layout

```text
DASE7506-MP3/
├── README.md                     # Reproduction & submission guide
├── report.md / report.pdf        # Technical report (method, 5 ablations, cost, failures, safety, provenance)
├── requirements.txt              # Core harness dependency (sqlglot==27.29.0)
├── requirements-model.txt        # Model runtime dependencies (torch, transformers, safetensors)
├── submission/                   # Self-contained agent export (<= 16 MiB)
│   ├── submission.py             # create_agent(checkpoint=None) & HarnessAgent state machine
│   ├── config.json               # Submitted configuration (model-first, 3 beams, 2 checks)
│   ├── config_nomodel.json       # No-model ablation configuration
│   ├── config_direct_fallback.json / config_direct_lean.json   # Ablation configurations
│   ├── config_lora.json          # Previous LoRA route (kept, disabled in config.json)
│   ├── sql_model.py              # Declared checkpoint: local safetensors loader, input layout, usage log
│   ├── db_probe.py               # Single-call execute() DB value prober & literal repairer
│   ├── static_audit.py           # Schema/FK validator, audit flags, local executability pre-check
│   ├── proj_variants.py          # Column pruning, reordering, FK bridge, GROUP BY repair
│   ├── mp3_repair.py             # SetOperation & alias-aware schema anchoring
│   ├── reranker.py               # Train-fitted false-positive risk model (22 features)
│   ├── reranker_weights.json     # Its weights (train-only, OOF AUC 0.8534)
│   ├── prompt_format.py          # Chat-route prompt builder (unused on the submitted route)
│   ├── llm_runner.py             # Chat-route loader & KV-shared sampling (unused on the submitted route)
│   └── report.pdf                # Bundled copy of the technical report
├── outputs/                      # Official predictions, scores and the model usage log
│   ├── test.json / test-score.json / test-llm.jsonl          # submitted run, 201/240
│   ├── validation.json / validation-score.json / validation-llm.jsonl
│   └── ablations/                # no-model runs on train / validation / test
└── training_records/             # Train-only records
    ├── direct/direct_study.py    # bench (generate) + policy (rule tables) study
    ├── direct/bench_train.json / bench_validation.json / policy_tables.json
    ├── recheck_compliance.py     # Independent compliance re-check (Section 12 of the report)
    ├── compliance_recheck_2026-11-30.json
    └── ...                       # LoRA-era builders/trainers kept for reproducibility of the ablation
```

## Immutable Release Artifacts

- **v1.1.0 (this submission):** source export ZIP — `https://github.com/abccase/DASE7506-MP3/releases/download/v1.1.0/source-submission-v1.1.0.zip`
- **v1.0.0 (previous route, kept for the ablation):** source ZIP and the `v13_r32` LoRA adapter —
  <https://github.com/abccase/DASE7506-MP3/releases/tag/v1.0.0>

## Offline Reproduction (4 CPU Threads)

### 1. Provision dependencies and the declared checkpoint
Place the official course package at `MP3_SQL_student_package/` and fetch the checkpoint at its immutable revision (safetensors only; no remote code):

```bash
cd MP3_SQL_student_package
python -m pip install -r ../requirements.txt -r ../requirements-model.txt
python -m mp3_sql.check_data
python - <<'PY'
from huggingface_hub import snapshot_download
snapshot_download("tscholak/2jrayxos", revision="a79dc1cdb45dc418d04529fbe5c5a49b80c9158f",
                  local_dir="../models/picard-cosql-t5-large",
                  allow_patterns=["model.safetensors", "config.json", "spiece.model", "tokenizer*", "*.json"])
PY
```

### 2. Official test evaluation (`201/240 = 83.75%`)

Move the committed `outputs/test.json`, `outputs/test-score.json` and `outputs/test-llm.jsonl` aside before reproducing: the usage log is opened in append mode, so an existing file would keep the committed records and make the completion counts look twice as large.

**Linux (bash):**
```bash
cd MP3_SQL_student_package
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 TORCH_NUM_THREADS=4
export CUDA_VISIBLE_DEVICES=""
export MP3_BASE_MODEL="$PWD/../models/picard-cosql-t5-large"
export MP3_LLM_LOG="outputs/test-llm.jsonl"

PYTHONPATH="$PWD/../submission" python -m mp3_sql.predict \
  --split test --method ../submission/submission.py \
  --checkpoint ../submission/config.json --workers 1 \
  --output outputs/test.json

python -m mp3_sql.score --split test --predictions outputs/test.json \
  --workers 4 --output outputs/test-score.json
```

**Windows (PowerShell):**
```powershell
Set-Location MP3_SQL_student_package
$env:OMP_NUM_THREADS="4"; $env:MKL_NUM_THREADS="4"; $env:OPENBLAS_NUM_THREADS="4"; $env:TORCH_NUM_THREADS="4"
$env:CUDA_VISIBLE_DEVICES=""
$env:MP3_BASE_MODEL="$PWD\..\models\picard-cosql-t5-large"
$env:MP3_LLM_LOG="outputs\test-llm.jsonl"
$env:PYTHONPATH="$PWD\..\submission"

.\.venv\Scripts\python.exe -m mp3_sql.predict --split test --method ..\submission\submission.py --checkpoint ..\submission\config.json --workers 1 --output outputs\test.json
.\.venv\Scripts\python.exe -m mp3_sql.score --split test --predictions outputs\test.json --workers 4 --output outputs\test-score.json
```

### 3. No-model ablation (`178/240 = 74.17%`)
```bash
cd MP3_SQL_student_package
PYTHONPATH="$PWD/../submission" python -m mp3_sql.predict --split test \
  --method ../submission/submission.py --checkpoint ../submission/config_nomodel.json --workers 4 \
  --output outputs/ablations/no-model-test.json
python -m mp3_sql.score --split test --predictions outputs/ablations/no-model-test.json --workers 4 \
  --output outputs/ablations/no-model-test-score.json
```

### 4. Selection-rule study (train fit, validation selection)
```bash
python training_records/direct/direct_study.py bench --split train --out training_records/direct/bench_train.json
python training_records/direct/direct_study.py policy \
  --run train=outputs/ablations/no-model-train.json --bench train=training_records/direct/bench_train.json \
  --run validation=outputs/ablations/no-model-validation.json --bench validation=training_records/direct/bench_validation.json
```

### 5. Independent compliance check
```bash
python training_records/recheck_compliance.py
```
