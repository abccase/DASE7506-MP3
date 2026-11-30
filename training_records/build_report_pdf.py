"""Render `report.md` to a self-contained HTML page and print it to PDF with headless Chrome.

Usage (repository root, official `.venv`, needs the `markdown` package and Google Chrome):
    python training_records/build_report_pdf.py            # build + overflow probe + screenshots, no install
    python training_records/build_report_pdf.py --install  # also replace report.pdf and submission/report.pdf

Outputs in `training_records/_pdf_work/`: `report.html` (self-contained), `report.new.pdf`, `_probe.json`,
`_shot_<offset>.png` (one from the top, one around every wide or overflowing block, one at the end).
"""
import argparse
import html
import json
import re
import shutil
import subprocess
from pathlib import Path

import markdown

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "training_records" / "_pdf_work"
WORK.mkdir(parents=True, exist_ok=True)
CHROME = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
CONTENT_PX = 673  # A4 width (210 mm) minus two 14 mm margins, at 96 dpi
VIEW_PX = 1300

STYLE = """
@page { size: A4; margin: 14mm; }
html { -webkit-print-color-adjust: exact; }
body { margin: 0; font: 10pt/1.5 "Segoe UI", "Microsoft YaHei", system-ui, sans-serif; color: #1a1a1a; }
h1 { font-size: 19pt; line-height: 1.28; margin: 0 0 10pt; }
h2 { font-size: 14pt; margin: 18pt 0 6pt; padding-bottom: 3pt; border-bottom: 0.6pt solid #bbb; break-after: avoid; }
h3 { font-size: 11.5pt; margin: 12pt 0 4pt; break-after: avoid; }
p { margin: 0 0 6pt; }
table { width: 100%; border-collapse: collapse; margin: 6pt 0 10pt; font-size: 7.6pt; line-height: 1.36; }
thead { display: table-header-group; }
tr { break-inside: avoid; }
th, td { border: 0.5pt solid #8a8a8a; padding: 2pt 3pt; vertical-align: top; text-align: left; overflow-wrap: anywhere; }
code { font-family: Consolas, "Courier New", monospace; font-size: 0.9em; background: #f2f2f2; padding: 0 1px; overflow-wrap: anywhere; }
pre { margin: 4pt 0 8pt; padding: 5pt 6pt; border: 0.5pt solid #d5d5d5; background: #f7f7f7;
      font-size: 7.8pt; line-height: 1.36; white-space: pre-wrap; word-break: break-all; break-inside: avoid; }
pre code { background: none; padding: 0; font-size: 1em; }
ul, ol { margin: 0 0 6pt; padding-left: 17pt; }
li { margin: 0 0 2pt; }
hr { border: 0; border-top: 0.5pt solid #ccc; margin: 12pt 0; }
a { color: #0b4f8a; text-decoration: none; overflow-wrap: anywhere; }
"""

PROBE = """<script>
(function () {
  var out = {height: document.documentElement.scrollHeight, width: document.documentElement.scrollWidth,
             tables: [], pre: []};
  document.querySelectorAll('table').forEach(function (t) {
    out.tables.push({cols: t.rows[0].cells.length, rows: t.rows.length,
                     top: Math.round(t.getBoundingClientRect().top + window.scrollY),
                     overflow: t.scrollWidth > t.clientWidth + 1});
  });
  document.querySelectorAll('pre').forEach(function (p) {
    out.pre.push({top: Math.round(p.getBoundingClientRect().top + window.scrollY),
                  overflow: p.scrollWidth > p.clientWidth + 1});
  });
  document.title = 'PROBE' + JSON.stringify(out);
})();
</script>"""


def page(body: str, extra_head: str = "", wrapper: str | None = None, tail: str = "") -> str:
    content = body if wrapper is None else wrapper.replace("{body}", body)
    return ('<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">'
            '<title>DASE7506 MP3 Technical Report</title>'
            f"<style>{STYLE}{extra_head}</style></head><body>{content}{tail}</body></html>")


def chrome(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--hide-scrollbars", *args],
                          capture_output=True, text=True, encoding="utf-8", errors="ignore", timeout=240)


def url(path: Path) -> str:
    return path.resolve().as_uri()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--install", action="store_true")
    args = parser.parse_args()

    body = markdown.markdown((ROOT / "report.md").read_text(encoding="utf-8"),
                            extensions=["tables", "fenced_code"])
    source = page(body)
    (WORK / "report.html").write_text(source, encoding="utf-8")

    probe_page = WORK / "_probe.html"
    probe_page.write_text(page(body, f"body {{ width: {CONTENT_PX}px; }}", tail=PROBE), encoding="utf-8")
    dumped = chrome(f"--window-size={CONTENT_PX},1200", "--dump-dom", url(probe_page)).stdout
    match = re.search(r"<title>PROBE(.*?)</title>", dumped, flags=re.S)
    if not match:
        raise SystemExit("probe failed: no title in dumped DOM")
    probe = json.loads(html.unescape(match.group(1)))
    (WORK / "_probe.json").write_text(json.dumps(probe, indent=1), encoding="utf-8")
    print(f"content height {probe['height']}px, document width {probe['width']}px (limit {CONTENT_PX})")
    print(f"tables: {len(probe['tables'])} | max cols {max(t['cols'] for t in probe['tables'])} | "
          f"overflowing tables {sum(t['overflow'] for t in probe['tables'])} | "
          f"overflowing code blocks {sum(p['overflow'] for p in probe['pre'])}")
    for index, table in enumerate(probe["tables"], 1):
        if table["cols"] >= 8 or table["overflow"]:
            print(f"  wide table #{index}: cols={table['cols']} rows={table['rows']} top={table['top']} overflow={table['overflow']}")

    chrome(f"--no-pdf-header-footer", f"--print-to-pdf={WORK / 'report.new.pdf'}", url(WORK / "report.html"))
    pdf = (WORK / "report.new.pdf").read_bytes()
    pages = re.findall(rb"/Type\s*/Pages[^>]*?/Count\s+(\d+)", pdf, flags=re.S)
    print(f"pdf: {len(pdf)} bytes, pages {pages[0].decode() if pages else '?'}")

    offsets = {0, max(0, probe["height"] - VIEW_PX)}
    for block in probe["tables"] + probe["pre"]:
        if block.get("cols", 0) >= 8 or block["overflow"]:
            offsets.add(max(0, block["top"] - 60))
    shots = []
    for offset in sorted(offsets):
        shot_page = WORK / f"_shot_{offset}.html"
        wrapper = '<div style="height:{h}px;overflow:hidden"><div style="margin-top:-{o}px">{body}</div></div>'
        wrapper = wrapper.replace("{h}", str(VIEW_PX)).replace("{o}", str(offset))
        shot_page.write_text(page(body, f"body {{ width: {CONTENT_PX}px; }}", wrapper), encoding="utf-8")
        target = WORK / f"_shot_{offset}.png"
        chrome(f"--screenshot={target}", f"--window-size={CONTENT_PX},{VIEW_PX}",
               "--force-device-scale-factor=1.4", url(shot_page))
        if target.exists():
            shots.append(target)
        shot_page.unlink()
    print("screenshots:", ", ".join(str(s.relative_to(ROOT)) for s in shots))

    if args.install:
        for target in (ROOT / "report.pdf", ROOT / "submission/report.pdf"):
            shutil.copyfile(WORK / "report.new.pdf", target)
        print("installed report.pdf and submission/report.pdf")


if __name__ == "__main__":
    main()
