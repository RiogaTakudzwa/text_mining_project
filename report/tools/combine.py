"""Combine the report section drafts into one markdown file for the Word build.

Usage: python combine.py <repo root> <out.md> [--final]
  default  the review draft: an "About this draft" page with what is still open; one heading level per section file
  --final  the submitted report: no About page; chapters 3-6 get their own headings, with sections one level down;
           the two halves of 4.3 and of 6.1 become one section each. Warns if any [TO FILL] / [TO CHECK] is left.
"""
import re, sys
from pathlib import Path
root = Path(sys.argv[1]); out = Path(sys.argv[2]); final = "--final" in sys.argv[3:]
secs = ["0_abstract.md", "1_introduction.md", "2_related_work.md",
        "3.1-3.2_data.md", "3.3_machine_translation.md", "3.4_exploratory_analysis.md",
        "4.1_preprocessing.md", "4.2_representations.md", "4.3_sparse_baseline.md", "4.3_xlmr.md", "4.4_clustering.md",
        "5.1-5.2_protocol_and_leakage.md", "5.3_metrics.md", "5.4_implementation_and_tooling.md",
        "6.1_h1_xlmr_and_error_analysis.md", "6.1_sparse_and_summary.md", "6.2_rq2_clustering.md",
        "6.3_representations.md", "7_discussion.md", "8_limitations.md", "9_conclusion.md", "references.md",
        "appendix_a_resources.md", "appendix_b_reproducibility.md"]
notes = {
 "6.1_h1_xlmr_and_error_analysis.md": "*Intervals and McNemar tests come from `results/metrics/classification_*.csv` (paired bootstrap over test sentences, 2,000 resamples, seed 0; exact McNemar).*",
}
# figures cited by file name in a section's text: inserted once, after the first paragraph that cites them
figs = {
 "audit_mt_flags_by_label.png": "Figure 1. Share of NLLB-600M translations with an automatic failure flag, by gold label (flagged / all, above each bar).",
 "audit_label_mix.png": "Figure 2. Label mix per ParlaSent subset (Negative / Neutral / Positive).",
 "audit_annotator_agreement.png": "Figure 3. Share of sentences on which both annotators gave the final label, per subset and final label.",
 "audit_sentence_length.png": "Figure 4. Sentence length in XLM-R tokens per subset (box: middle half; whiskers: 1st–99th percentile). Dashed line: the 128-token input limit.",
 "ea_errors_vs_changes.png": "Figure 7. Share of translations with a major error, among sentences whose label changed and a random sample of unchanged ones (95% Wilson intervals).",
 "ea_changes_by_confidence.png": "Figure 8. Share of sentences whose label changes after translation, by the model's confidence on the original.",
 "ea_label_mix.png": "Figure 9. Predicted label mix of the per-language models against the gold labels: trained on originals reading originals, the same model reading translations, and a model trained on translations reading translations.",
 "cl_coassign_by_k.png": "Figure 10. Chance-corrected co-assignment of (original, translation) pairs by k, LaBSE and fine-tuned XLM-R (k-means within each fold; mean and range over 5 folds × 5 seeds).",
 "cl_umap.png": "Figure 11. UMAP projection of one fold's originals and MADLAD translations in LaBSE and in the fine-tuned XLM-R space.",
 "cl_structure_by_k.png": "Figure 12. Structure in each space by k: silhouette and NMI with the gold labels.",
 "cl_dendrograms.png": "Figure 13. Ward dendrograms of one fold's Czech originals in each space.",
}
about = """# About this draft

This file puts the drafted sections in report order for one review pass. The repository (`report/sections/`) is the source of truth: changes agreed in review go back into those files, and this file is rebuilt from them (`report/tools/combine.py`, then `convert.js`).

Marked **[TO FILL]** or **[TO CHECK]**: content that waits on other parts of the work. Figures are numbered in report order (1–13); table numbers follow the section (Table 6.1a, …).

| Section | Writer | Still open |
|---|---|---|
| Abstract | Takudzwa | review together |
| 1 Introduction | Takudzwa | – |
| 2 Related work | Takudzwa | a clustering paragraph, if needed (Giorgio) |
| 3.1–3.2 Data, 3.4 Exploratory analysis | Giorgio | – |
| 3.3 Machine translation | Takudzwa | – |
| 4.1 Preprocessing, 4.3 sparse baseline, 4.4 Clustering | Giorgio | – |
| 4.2 Representations, 4.3 XLM-R | Takudzwa | – |
| 5.1–5.2 Protocol and leakage | Takudzwa | – |
| 5.3 Metrics | Giorgio | – |
| 5.4 Implementation details and tooling | Takudzwa | Giorgio's machine and AI use |
| 6.1 RQ1 (XLM-R, error analysis; sparse baseline) | Takudzwa; Giorgio (6.1.5–6.1.6) | – |
| 6.2 RQ2 clustering | Giorgio | one [TO CHECK] in 6.2.5 |
| 6.3 Representations compared | Takudzwa | review by Giorgio |
| 7 Discussion | Takudzwa | review together; shorten 6.1.4 and 6.2.7 once agreed |
| 8 Limitations | Takudzwa | clustering items (Giorgio) |
| 9 Conclusion and future work | Takudzwa | review together |
| References | Takudzwa | clustering references (Giorgio) |
| Appendix A Resources and licences | Takudzwa | – |
| Appendix B Reproducibility | Takudzwa | – |
"""
# final build: chapter headings, inserted before the first file of each chapter; files of chapters 3-6 move one level down
chapters = {"3.1-3.2_data.md": "# 3. Data", "4.1_preprocessing.md": "# 4. Methods",
            "5.1-5.2_protocol_and_leakage.md": "# 5. Experimental setup", "6.1_h1_xlmr_and_error_analysis.md": "# 6. Results"}
in_chapter = lambda f: f[0] in "3456"
# final build: headings replaced outright (after the move down); an empty list drops the heading
renamed = {
    "## 4.3 Classification models: the sparse baseline": ["## 4.3 Classification models", "", "### 4.3.1 The sparse baseline"],
    "## 4.3 Classification models: XLM-R": ["### 4.3.2 XLM-R"],
    "## 6.1 RQ1: Does the sentiment label survive translation? (XLM-R and error analysis)":
        ["## 6.1 RQ1: Does the sentiment label survive translation?"],
    "## 6.1 RQ1, continued: the sparse baseline, and baseline vs XLM-R": [],
}

parts = [] if final else [about]
placed = set()
for f in secs:
    lines = (root / "report/sections" / f).read_text().splitlines()
    body, intro, noted = [], True, False
    for l in lines:
        if intro and (l.startswith("> ") or not l.strip()):
            continue
        intro = False if not l.startswith("# ") else intro
        body.append(l)
        if l.startswith("# ") and f in notes and not noted:
            body += ["", notes[f], ""]; noted = True
    if final:
        moved = []
        if f in chapters:
            moved += [chapters[f], ""]
        for l in body:
            if in_chapter(f) and re.match(r"#{1,3} ", l):
                l = "#" + l
            moved += renamed.get(l, [l])
        body = moved
    # paragraphs: insert figures after the paragraph that cites them
    text = "\n".join(body)
    paras = re.split(r"\n\s*\n", text)
    res, skip = [], False
    for j, p in enumerate(paras):
        if skip:
            skip = False
            continue
        # a figure placed in the section file: its link is relative to report/sections/, and its caption is the
        # paragraph after it; convert.js wants one image line whose alt text is the caption
        m = re.fullmatch(r"!\[[^\]]*\]\(\.\./\.\./([^)]+)\)", p.strip())
        if m:
            nxt = paras[j + 1].strip() if j + 1 < len(paras) else ""
            cap = " ".join(nxt.strip("*").split()) if nxt.startswith("*Figure") else ""
            res.append(f"![{cap}]({m.group(1)})")
            skip = bool(cap)
            continue
        res.append(p)
        for name, cap in figs.items():
            if name in p and not p.startswith("*Figure") and name not in placed:
                res.append(f"![{cap}](results/figures/{name})")
                placed.add(name)
    parts.append("\n\n".join(res))
out.write_text("\n\n".join(parts) + "\n")
print(out, len(out.read_text()))
if final:
    left = [l for l in out.read_text().splitlines() if "[TO FILL" in l or "[TO CHECK" in l]
    if left:
        print(f"WARNING: {len(left)} [TO FILL] / [TO CHECK] markers left in the final build:", file=sys.stderr)
        for l in left:
            print("   ", l[:120], file=sys.stderr)
