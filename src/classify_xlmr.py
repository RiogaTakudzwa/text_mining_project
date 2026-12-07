"""Fine-tune XLM-R-base once per fold; write out-of-fold predictions and embeddings.

Owner: Neural track (Takudzwa)  (see docs/WORKPLAN.md)
Reads:  parlasent.parquet, assignments.csv, translations
Writes: results/predictions/xlmr.csv, results/embeddings/xlmr_oof/
"""


from src.common import Paths


def main(config_path: str, smoke: bool = False) -> None:
    paths = Paths(smoke=smoke)  # all file locations come from here; smoke mode uses a tiny subset
    raise NotImplementedError


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True, help="configs/<name>.yaml")
    parser.add_argument("--smoke", action="store_true", help="tiny subset, writes under */smoke/")
    args = parser.parse_args()
    main(args.config, args.smoke)
