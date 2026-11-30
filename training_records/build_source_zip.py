"""Build the immutable source export ZIP for the submission.

Contents: README, report (md + pdf), requirements, the submission export (code, configurations and
the bundled report), the official and ablation outputs that the report cites, and the training
records. Byte-for-byte identical to what `git archive` would produce for those paths, minus caches.

Usage (repository root):
    python training_records/build_source_zip.py --out dist/source-submission-v1.1.0.zip
"""
from __future__ import annotations

import argparse
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FILES = [
    ".gitignore", "README.md", "report.md", "report.pdf", "requirements.txt", "requirements-model.txt",
]
FOLDERS = ["submission", "training_records"]
OUTPUT_FILES = [
    "outputs/test.json", "outputs/test-score.json", "outputs/test-llm.jsonl",
    "outputs/validation.json", "outputs/validation-score.json", "outputs/validation-llm.jsonl",
    "outputs/ablations/no-model-test.json", "outputs/ablations/no-model-test-score.json",
    "outputs/ablations/no-model-validation.json", "outputs/ablations/no-model-validation-score.json",
]
SKIP_PARTS = {"__pycache__", "_pdf_work"}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=ROOT / "dist/source-submission-v1.1.0.zip")
    args = parser.parse_args()
    entries: list[Path] = [ROOT / name for name in FILES]
    for folder in FOLDERS:
        entries += sorted(p for p in (ROOT / folder).rglob("*") if p.is_file() and not SKIP_PARTS & set(p.parts))
    entries += [ROOT / name for name in OUTPUT_FILES]
    missing = [str(p.relative_to(ROOT)) for p in entries if not p.is_file()]
    if missing:
        raise SystemExit("missing files: " + ", ".join(missing))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(args.out, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for path in entries:
            archive.write(path, path.relative_to(ROOT).as_posix())
    raw = sum(p.stat().st_size for p in entries)
    print(f"{len(entries)} files, {raw / 2**20:.2f} MiB uncompressed, {args.out.stat().st_size / 2**20:.2f} MiB zipped")
    print(f"limit 16 MiB -> {'OK' if args.out.stat().st_size <= 16 * 2**20 else 'TOO LARGE'}: {args.out}")


if __name__ == "__main__":
    main()
