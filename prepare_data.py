"""Create the fixed holdout split with IDs kept together."""

import argparse
from pathlib import Path

from sklearn.model_selection import StratifiedGroupKFold

from data import GROUP, ROOT, SEED, TARGET, clean_source, split_summary, verify_partitions, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="The original lab dataset CSV.")
    parser.add_argument("--output-dir", type=Path, default=ROOT)
    args = parser.parse_args()

    data, audit = clean_source(args.input)
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    train_index, test_index = next(splitter.split(data, data[TARGET], groups=data[GROUP]))
    train, test = data.iloc[train_index], data.iloc[test_index]
    verify_partitions(train, test)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    train.to_csv(args.output_dir / "Train.csv", index=False)
    test.to_csv(args.output_dir / "test.csv", index=False)
    audit.update({"seed": SEED, "holdout_fold": 0, "overlapping_ids": 0,
                  "train": split_summary(train), "test": split_summary(test)})
    write_json(args.output_dir / "results" / "data_summary.json", audit)
    print(f"Train.csv  {len(train):,} rows in {train[GROUP].nunique():,} ID groups")
    print(f"test.csv   {len(test):,} rows in {test[GROUP].nunique():,} ID groups")
    print("Shared IDs: 0")


if __name__ == "__main__":
    main()
