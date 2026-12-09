# Data notes: what we found in ParlaSent

**Figures:** [notebooks/data_audit.ipynb](../notebooks/data_audit.ipynb) shows most of what's below as charts (label mix, annotator agreement, lengths, translation quality). The PNGs are in `results/figures/audit_*.png`.

Things we learned about the data that affect the code downstream. The *why* behind each choice is in [DECISIONS.md](DECISIONS.md).
Add to this file whenever you find something new.

## For the classical track: what to do

1. **Read `sentence`, not `sentence_raw`.** `sentence` has the transcriber notes taken out (D14).
2. **Drop `note_only` rows first:** `table = table[~table.note_only]`. There are 29 of them (CZ 24, EN 5), and their `sentence` is empty. They have no translations, and they will not be in the folds.
3. **Join on `uid`, never on `(document_id, sentence_id)`.** Those IDs repeat across splits (see below).
4. **Labels are already integers:** `Negative=0, Neutral=1, Positive=2` (`src.common.LABELS`). The 6-level annotation behind each one is in `label6` (e.g. `M_Negative` = mixed, leaning negative; `P_Neutral` = no sentiment, leaning positive), with each annotator's own label in `annotator1` and `annotator2`.
5. **Translation quality flags:** `data/translations/nllb600m/qa.csv` flags 91 likely MT failures (D16). Don't drop them by default; report with and without.
6. **Translations:** `data/translations/nllb600m/{CZ,SL}.jsonl`, keyed by `uid`, one row per non-note-only sentence. `src_text` equals the table's `sentence`.
7. **Folds:** `data/folds/assignments.csv` (`fold, uid, role`). For fold *k*, train each language's model on that language's `role == "train"` rows. Tune on `dev`, and predict `test`. Fold *k*'s EN model also scores the translations of fold *k*'s CZ/SL test sentences. SK, BCS and the additional test sets appear only as `train`: ignore them unless you want them (D15).
8. **For the EDA notebook:** the table is a better starting point than loading ParlaSent from Hugging Face, because it has the uids and the cleaning. Run `python -m src.data --config configs/data.yaml`.

## Transcriber notes (D14)

Some sentences contain bracketed text that is not speech:

| | Example | Meaning |
|---|---|---|
| CZ timestamps | `[[(12.20 hodin)]]` | "12:20", the time in the session record |
| CZ stage directions | `[[(V sále je hlučno.)]]` | "It is noisy in the hall" |
| CZ interjections | `[[(Z pléna: Rozvrátili!)]]` | "From the floor: They wrecked it!" |
| SL omissions | `[[...]]`, `[[Izklop mikrofona.` | text left out; "microphone switched off" |
| EN (Hansard) | `—[Interruption.]`, `—[Official Report, 22/1/18; col. 834.]` | interruption; reference to another record |

- **Counts:** 88 sentences contain notes (CZ 55, SL 17, EN 16). SK and BCS have none.
- **Where the notes go:** they are now in the `notes` column, verbatim, with their brackets.
- **Why it matters:** on note-only input NLLB hallucinates. Every CZ timestamp became *"This Regulation shall enter into force on the twentieth day following that of its publication in the Official Journal of the European Union."*
- **Some notes carry sentiment cues** that annotators saw, for example `[[(s úsměvem)]]` ("with a smile"). Worth checking `notes` when a label change looks odd.

## IDs repeat across splits (D13)

- In each subset, all 546 dev and test rows reuse the `(document_id, sentence_id)` pair of an unrelated train row, with a different speaker and date. Within one split the pair is unique.
- So `uid = <lang>-<orig_split>-<document_id>-<sentence_id>`, e.g. `CZ-train-200-457`.
- For grouped folds (O1), group by `(orig_split, document_id)`. Most documents have only one sentence anyway.

## Duplicates and label noise (D15)

- **Near-duplicates.** Three pairs of near-identical sentences (ignoring case and punctuation) come from different documents: two in CZ, including the MPs' oath, and one in EN. Each pair is kept in the same fold, so neither copy can leak into the other's training data.
- **Label noise.** The EN pair has different labels (Negative vs Neutral): the same quote, annotated twice.
- **BCS notes.** BCS marks transcriber notes with slashes rather than brackets: `… /Govornik nije uključen, ne razumije se./…` ("speaker not switched on, can't be understood"). These aren't cleaned, since BCS is training data only.

## How the dataset was built (Mochtak, Rupnik & Ljubešić 2023, §3)

- **The label mix isn't natural.** Main subsets were sampled with sentiment seed words, about a third each with negative seed words, positive seed words and neither, so class proportions don't reflect real parliamentary speech. The additional test sets (`orig_split = addtest`, EN and BCS) are random samples, and their labels differ (e.g. EN addtest has more Neutral than EN).
- **Length filter.** Only sentences in the middle 50% of length (first to third quartile, in tokens) were kept, and moderators' sentences were excluded.
- **Labels.** Annotators used a 6-level scale. Its two "no sentiment" levels map to Neutral. The additional test sets have one annotator (`annotator1` only) and no split.
- **BCS** pools the Croatian, Serbian and Bosnian parliaments (`country` = HR/SRB/BiH). No field says which variety a sentence is in. The text is Latin script (1 sentence has Cyrillic).
- **`ruling`** is unreliable in EN (D08).

## Practical tips

- **VS Code search skips `data/raw/` and `data/processed/`** because they're git-ignored. Turn off "Use Exclude Settings and Ignore Files" in the search panel to search them.
- **The raw jsonl files store accented letters as `\uXXXX` codes** (`Pekarová`), so a search for a word with diacritics won't match there. The translation files store plain UTF-8.
