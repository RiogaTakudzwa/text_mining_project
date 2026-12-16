"""Combine the report section drafts into one markdown file for the Word build."""
import re, sys
from pathlib import Path
root = Path(sys.argv[1]); out = Path(sys.argv[2])
secs = ["1_introduction.md", "2_related_work.md", "3.3_machine_translation.md", "4.2_representations.md", "4.3_xlmr.md", "5.1-5.2_protocol_and_leakage.md", "5.4_implementation_and_tooling.md",
        "6.1_h1_xlmr_and_error_analysis.md", "6.3_representations.md", "8_limitations.md", "references.md",
        "appendix_a_resources.md", "appendix_b_reproducibility.md"]
notes = {
 "4.3_xlmr.md": "*The sparse baseline (TF-IDF + logistic regression, D05) is the other half of this section and is not drafted yet.*",
 "6.1_h1_xlmr_and_error_analysis.md": "*The sparse-baseline rows and the combined Tables 2–3 of the outline are still to add (Giorgio). Intervals and McNemar tests come from `results/metrics/classification_*.csv` (paired bootstrap over test sentences, 2,000 resamples, seed 0; exact McNemar).*",
}
figs = {
 "ea_errors_vs_changes.png": "Figure [n]. Share of translations with a major error, among sentences whose label changed and a random sample of unchanged ones (95% Wilson intervals).",
 "ea_changes_by_confidence.png": "Figure [n]. Share of sentences whose label changes after translation, by the model's confidence on the original.",
 "ea_label_mix.png": "Figure [n]. Predicted label mix of the per-language models against the gold labels: trained on originals reading originals, the same model reading translations, and a model trained on translations reading translations.",
}
about = """# About this draft

Seven sections of the report are drafted. This file puts them in report order for one review pass. The repository (`report/sections/`) is the source of truth: changes agreed in review go back into those files, and this file is rebuilt from them.

Marked **[TO FILL]**: content that waits on other parts of the work. Marked Figure **[n]**: figure numbers, to set once the report's figure list is final. Table numbers follow the section (Table 6.1a, …).

| Section | Writer | Main sources | Still open |
|---|---|---|---|
| 3.3 Machine translation | Takudzwa | D02, D12, D14, D16, D18–D20 | figure number |
| 4.3 Classification models: XLM-R | Takudzwa | D04, D06, D15, D21, D22 | the sparse baseline half (Giorgio); published XLM-R-ParlaSent numbers |
| 5.1–5.2 Protocol and leakage | Takudzwa | D03, D05, D06, D15, D25 | 5.2 point 4 to update for D27 (clustering within each fold) |
| 5.4 Implementation details and tooling | Takudzwa | D10, D12, D19–D22, D24 | Giorgio's machine and AI use; clustering runtime after D27 |
| 6.1 RQ1: XLM-R results and error analysis | Takudzwa | D22, D23 | sparse rows (Giorgio); 6.1.4 may move to Section 7; published XLM-R-ParlaSent numbers |
| Appendix A Resources and licences | Takudzwa | D12, D19, D20, D24, O7 | – |
| Appendix B Reproducibility | Takudzwa | D10, D12, D15, D16, D18, D21 | exact library versions; metrics files; runtimes per profile |

Not drafted yet: 1 Introduction, 2 Related work, 3.1–3.2 and 3.4 Data (Giorgio), 4.1 Preprocessing and 4.4 Clustering (Giorgio), 4.2 Representations (Takudzwa), 5.3 Metrics (Giorgio), 6.2 RQ2 clustering, 7 Discussion, 8 Limitations, 9 Conclusion.
"""
parts = [about]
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
            if name in p and not p.startswith("*Figure"):
                res.append(f"![{cap}](results/figures/{name})")
    parts.append("\n\n".join(res))
out.write_text("\n\n".join(parts) + "\n")
print(out, len(out.read_text()))
