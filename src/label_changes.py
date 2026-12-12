"""Find the sentences whose predicted label changes after translation, for the H1 error analysis (D19, D22, D23).

Owner: Neural track (Takudzwa)  (see docs/WORKPLAN.md)
Reads:  data/processed/parlasent.parquet, results/predictions/<model>.csv
Writes: results/error_analysis/label_changes.csv   one row per CZ/SL test sentence: gold labels, each model's
                                                   prediction and confidence on the original and the translation,
                                                   and whether it changed
        results/error_analysis/judge_scope.csv     uids whose label changes under the main model, for
                                                   `judge_translations.py --scope` (D19)
        results/error_analysis/label_changes_config.yaml

A label change is the same model, the same sentence, a different text: the original vs its translation by the MT
system in the config. The main model is the per-language XLM-R trained on originals (D22): it holds each language's
label mix fixed, so its changes come from the text and not from pooling languages. The pooled model's changes are
kept in the table for comparison but not judged by default.
"""
from __future__ import annotations

from src.common import LABELS, ROOT, Paths, load_config, save_config


def main(config_path: str, smoke: bool = False) -> None:
    paths = Paths(smoke=smoke)
    cfg = load_config(config_path)

    import pandas as pd

    table = pd.read_parquet(paths.table).set_index("uid")
    mt = f"mt-{cfg['mt_system']}"
    parts = []
    for lang in cfg["langs"]:
        rows = table[table["lang"] == lang][["lang", "label", "label6", "annotator1", "annotator2"]]
        for model, stem in cfg["models"].items():
            p = pd.read_csv(paths.predictions(stem.format(lang=lang.lower())))
            p = p[(p["lang"] == lang) & p["variant"].isin(["orig", mt])]
            probs = p[["p_neg", "p_neu", "p_pos"]].to_numpy()
            p = p.assign(conf=probs.max(axis=1))
            wide = p.pivot(index="uid", columns="variant", values=["pred", "conf"])
            out = pd.DataFrame({f"{model}_orig": wide[("pred", "orig")], f"{model}_mt": wide[("pred", mt)],
                                f"{model}_conf_orig": wide[("conf", "orig")].round(4),
                                f"{model}_conf_mt": wide[("conf", mt)].round(4)})
            out[f"{model}_changed"] = out[f"{model}_orig"] != out[f"{model}_mt"]
            rows = rows.join(out, how="inner")
        parts.append(rows)
    df = pd.concat(parts).rename_axis("uid").reset_index()
    names = dict(enumerate(LABELS))
    for col in ["label"] + [f"{m}_{v}" for m in cfg["models"] for v in ("orig", "mt")]:
        df[col] = df[col].map(names)

    out_dir = paths.results / "error_analysis"
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "label_changes.csv", index=False)
    main_model = cfg["main_model"]
    scope = df.loc[df[f"{main_model}_changed"], ["uid", "lang"]]
    scope.to_csv(out_dir / "judge_scope.csv", index=False)
    save_config(cfg, out_dir, name="label_changes_config.yaml")

    print(f"Label changes, original vs {mt}:")
    for model in cfg["models"]:
        print(f"  {model:10}", df.groupby("lang")[f"{model}_changed"].agg(["sum", "mean"]).round(3).to_dict("index"))
    print(f"Wrote {(out_dir / 'label_changes.csv').relative_to(ROOT)} ({len(df)} sentences) and judge_scope.csv "
          f"({len(scope)} changes under '{main_model}')")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True, help="configs/<name>.yaml")
    parser.add_argument("--smoke", action="store_true", help="tiny subset, writes under */smoke/")
    args = parser.parse_args()
    main(args.config, args.smoke)
