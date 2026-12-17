"""Build the submitted report: report/report.docx and report/report.pdf.

Two passes, so that the contents page carries real page numbers in both the Word file and the PDF:
  1. combine.py --final, then convert.js with placeholder page numbers; LibreOffice renders it to PDF, and the page of
     each level-1 and level-2 heading is read off the PDF text;
  2. convert.js again with those page numbers, and the final PDF. The contents page has the same number of lines in
     both passes, so no page moves between them; the script checks this.

Usage: python report/tools/build_final.py [--node-modules DIR] [--date "January 2027"]
Needs: node with the npm package docx (NODE_PATH, or --node-modules), LibreOffice (soffice), pdftotext (poppler).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TOOLS = ROOT / "report" / "tools"


def headings(md: Path) -> list[str]:
    return [re.sub(r"[`*]", "", m.group(2)) for l in md.read_text().splitlines()
            if (m := re.match(r"(#{1,2}) (.*)", l))]


def norm(s: str) -> str:
    return " ".join(s.split())


def pdf_pages(pdf: Path) -> list[list[str]]:
    text = subprocess.run(["pdftotext", "-layout", str(pdf), "-"], check=True, capture_output=True, text=True).stdout
    return [[norm(l) for l in page.splitlines() if l.strip()] for page in text.split("\f")]


def find_pages(pdf: Path, heads: list[str]) -> dict[str, int]:
    pages = pdf_pages(pdf)
    # skip the title page and the contents pages: body starts after the last page whose first line is "Contents"
    # or that continues the list (every line ends in a page number)
    start = next(i for i, p in enumerate(pages) if p and p[0] == "Contents")
    while start + 1 < len(pages) and pages[start + 1] and all(re.search(r"\d+$", l) for l in pages[start + 1][:-1]):
        start += 1
    found, at = {}, start + 1
    for h in heads:
        key = norm(h)[:40]
        for i in range(at, len(pages)):
            if any(l.startswith(key) for l in pages[i]):
                found[h] = i + 1  # 1-based, as printed in the footer
                at = i
                break
        else:
            raise SystemExit(f"heading not found in the PDF: {h!r}")
    return found


def convert(md: Path, docx: Path, toc: Path | None, env: dict) -> None:
    cmd = ["node", str(TOOLS / "convert.js"), str(md), str(docx), str(ROOT), "final"] + ([str(toc)] if toc else [])
    subprocess.run(cmd, check=True, env=env, stdout=subprocess.DEVNULL)
    subprocess.run(["zip", "-q", "-d", str(docx), "*/"], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def to_pdf(docx: Path, outdir: Path) -> Path:
    subprocess.run(["soffice", "--headless", "--convert-to", "pdf", "--outdir", str(outdir), str(docx)], check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return outdir / (docx.stem + ".pdf")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--node-modules", help="directory holding the npm package docx (sets NODE_PATH)")
    ap.add_argument("--date", help="date on the title page (default: January 2027)")
    args = ap.parse_args()
    env = dict(os.environ)
    if args.node_modules:
        env["NODE_PATH"] = args.node_modules
    if args.date:
        env["REPORT_DATE"] = args.date

    out_docx, out_pdf = ROOT / "report" / "report.docx", ROOT / "report" / "report.pdf"
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        md = tmp / "report.md"
        subprocess.run([sys.executable, str(TOOLS / "combine.py"), str(ROOT), str(md), "--final"], check=True,
                       stdout=subprocess.DEVNULL)
        heads = headings(md)

        first = tmp / "pass1" / "report.docx"
        first.parent.mkdir()
        convert(md, first, None, env)
        pages = find_pages(to_pdf(first, first.parent), heads)
        toc = tmp / "toc.json"
        toc.write_text(json.dumps(pages))

        convert(md, out_docx, toc, env)
        pdf = to_pdf(out_docx, tmp)
        check = find_pages(pdf, heads)
        if check != pages:
            moved = {h: (pages[h], check[h]) for h in heads if pages[h] != check[h]}
            raise SystemExit(f"page numbers moved between passes: {moved}")
        shutil.move(pdf, out_pdf)
    n = len(pdf_pages(out_pdf)) - 1
    print(f"wrote {out_docx.relative_to(ROOT)} and {out_pdf.relative_to(ROOT)} ({n} pages, {len(heads)} contents entries)")


if __name__ == "__main__":
    main()
