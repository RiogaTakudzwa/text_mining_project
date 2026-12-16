"""Combine the report section drafts into one markdown file for the Word build."""
import re, sys
from pathlib import Path
root = Path(sys.argv[1]); out = Path(sys.argv[2])
secs = ["1_introduction.md", "2_related_work.md", "3.3_machine_translation.md", "4.2_representations.md", "4.3_xlmr.md", "5.1-5.2_protocol_and_leakage.md", "5.4_implementation_and_tooling.md",
        "6.1_h1_xlmr_and_error_analysis.md", "6.3_representations.md", "8_limitations.md", "references.md",
        "appendix_a_resources.md", "appendix_b_reproducibility.md"]
notes = {
 "4.3_xlmr.md": "*The sparse baseline (TF-IDF + logistic regression, D05) is the other half of this section, in Giorgio's file (#16).*",
 "6.1_h1_xlmr_and_error_analysis.md": "*The sparse baseline and the combined table (6.1.5–6.1.6) are in Giorgio's file (#16). Intervals and McNemar tests come from `results/metrics/classification_*.csv` (paired bootstrap over test sentences, 2,000 resamples, seed 0; exact McNemar).*",
}
figs = {
 "ea_errors_vs_changes.png": "Figure [n]. Share of translations with a major error, among sentences whose label changed and a random sample of unchanged ones (95% Wilson intervals).",
 "ea_changes_by_confidence.png": "Figure [n]. Share of sentences whose label changes after translation, by the model's confidence on the original.",
 "ea_label_mix.png": "Figure [n]. Predicted label mix of the per-language models against the gold labels: trained on originals reading originals, the same model reading translations, and a model trained on translations reading translations.",
}
about = """# About this draft

This file puts the drafted sections in report order for one review pass. The repository (`report/sections/`) is the source of truth: changes agreed in review go back into those files, and this file is rebuilt from them (`report/tools/combine.py`, then `convert.js`).

Marked **[TO FILL]**: content that waits on other parts of the work. Marked Figure **[n]**: figure numbers, to set once the report's figure list is final. Table numbers follow the section (Table 6.1a, …).

| Section | Writer | Still open |
|---|---|---|
| 1 Introduction | Takudzwa | the RQ2 contribution (after the 6.2 rewrite) |
| 2 Related work | Takudzwa | a clustering paragraph, if needed (Giorgio) |
| 3.3 Machine translation | Takudzwa | figure numbers |
| 4.2 Representations | Takudzwa | – |
| 4.3 Classification models: XLM-R | Takudzwa | the sparse-baseline half is in Giorgio's file (#16) |
| 5.1–5.2 Protocol and leakage | Takudzwa | 5.2 point 4 to update for D27 |
| 5.4 Implementation details and tooling | Takudzwa | Giorgio's machine and AI use; clustering runtime after D27 |
| 6.1 RQ1: XLM-R results and error analysis | Takudzwa | 6.1.4 may move to Section 7; second-seed noise floor |
| 6.3 Representations compared | Takudzwa | review by Giorgio |
| 8 Limitations | Takudzwa | clustering items (Giorgio) |
| References | Takudzwa | clustering references (Giorgio) |
| Appendix A Resources and licences | Takudzwa | – |
| Appendix B Reproducibility | Takudzwa | exact library versions; runtimes per profile |

In Giorgio's open pull request (#16), not in this file yet: 3.1–3.2 and 3.4 Data, 4.1 Preprocessing, the sparse half of 4.3, 4.4 Clustering, 5.3 Metrics, 6.1.5–6.1.6 (sparse baseline), 6.2 RQ2 clustering. Not drafted yet: 7 Discussion, 9 Conclusion, Abstract (after the 6.2 rewrite).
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
