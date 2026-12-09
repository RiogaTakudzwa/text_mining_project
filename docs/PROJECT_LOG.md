# Project log

A short diary of what each of us did, so the other can pull the repo and catch up without a call.
**Newest entry first.** One entry per person per working day, written at the end of the day and committed with that day's
work (or on its own, straight to `main`: it's only this file).

**When you pull:** read every entry since your last one. Anything under **For you** needs your attention.
The details live elsewhere. This file only points to them: decisions in [DECISIONS.md](DECISIONS.md), data findings
in [DATA_NOTES.md](DATA_NOTES.md), plans in [WORKPLAN.md](WORKPLAN.md).

**Template** (leave out the parts with nothing to say)
```
## YYYY-MM-DD · Name
**Done:** what changed, with PR numbers
**Decided:** Dxx: one line each
**For you (other person):** what you need to read, review, or do differently, and why
**Open questions:** things to settle together
**Next:** what you'll do next
```

---

## 2026-12-09 · Takudzwa

**Done**
- Merged #1–#4 into `main`:
  - **#1 Canonical table:** `data/processed/parlasent.parquet` is built from ParlaSent, pinned to one dataset revision. `setup_env.py` now downloads the data (step 6/6; skip it with `--skip-data`).
  - **#2 Translations:** NLLB-200 600M translations, CZ/SL → EN, committed in `data/translations/nllb600m/`. They take about 3 min on the GPU and are deterministic.
  - **#3 Folds:** `data/folds/assignments.csv` holds 5 folds, with a leakage check in `data.py`.
  - **#4 Audit:** a translation QA script (`check_translations.py`), plus the audit notebook `notebooks/data_audit.ipynb` and its figures in `results/figures/audit_*.png`.
- Opened **#5 LLM fidelity check**. Claude reads each source sentence and its English translation and lists the translation errors. It is calibrated with planted errors (D18). The real run waits on API credentials and a cost check (about $10).
- Opened **#6 Report drafts**:
  - drafts of 3.3 Machine translation, 5.1–5.2 Protocol and leakage, and Appendix B, in `report/sections/`;
  - the outline updated to point at them;
  - this log.

**Decided**
- D12: NLLB decoding is beam 4, fp32, no sampling, max 256 new tokens.
- D13: `uid = <lang>-<orig_split>-<document_id>-<sentence_id>`, because ParlaSent reuses ID pairs across splits.
- D14: Transcriber notes (`[[...]]`) are moved out of `sentence` into `notes`, not deleted. Rows that are only a note are marked `note_only`.
- D15: 5 folds, stratified and grouped (by document and near-duplicates), made per language, then combined. Dev is a tenth of each fold's training part. SK, BCS and the additional test sets are always train.
- D16: Translation QA flags failures and never filters them (91 of 5,176 flagged).
- D17: Models learn the 3-class `label`. The 6-level `label6` is kept for the error analysis.
- D18 (in #5): Translation fidelity is checked by an LLM that sees the source. Sentiment is not checked before the experiment, because that is H1.

**For you (Giorgio)**
- Read [DATA_NOTES.md](DATA_NOTES.md), especially "For the classical track: what to do" (items 1–8). Short version:
  - use `sentence`, not `sentence_raw`;
  - drop `note_only` rows;
  - read the folds from `assignments.csv`; never re-split;
  - the 3-class `label` is the target.
- Please review #5 and #6. In #6, 5.2 asks you to confirm one thing: TF-IDF, SVD and scalers are fitted on each fold's training part only.
- The audit notebook has the label mix, annotator agreement and sentence lengths, which may save you some EDA work.

**Open questions**
- O4: how to compare with the published XLM-R-ParlaSent numbers.
- O5: should we add a translate-train sparse condition?
- O8: how to ship the XLM-R out-of-fold embeddings.
- O9: Azure?

**Next**
- Reading literature on sentiment preservation under MT, for Related work and the error analysis.
- The LLM judge's real run: a 10-request pilot first, then the full run.
- `classify_xlmr.py` (settle O4 and O8 first), `embed.py` (LaBSE), pin `requirements.txt`.

## 2026-12-07 · Takudzwa

**Done:** project scaffold, environment setup (`setup_env.py`), pipeline runner (`run_pipeline.py`), the work split by
hardware (WORKPLAN §4), and decisions D01–D11.
