"""Per-language preprocessing for sparse models only (tokenise, lowercase, stop-words, lemmatise).

Owner: Classical track (Giorgio)  (see docs/WORKPLAN.md)
Reads:  data/processed/parlasent.parquet, data/translations/
Writes: cached preprocessed text (data/processed/)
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
