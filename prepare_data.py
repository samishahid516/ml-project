"""Create the fixed holdout split with IDs kept together."""

import argparse
from pathlib import Path

from sklearn.model_selection import GroupShuffleSplit

from data import DATA_DIR, GROUP, ROOT, SEED, TARGET, clean_source, split_summary, verify_partitions
from data import write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DATA_DIR / "dataset.csv",
                        help="The original lab dataset CSV.")
    parser.add_argument("--output-dir", type=Path, default=DATA_DIR)
    args = parser.parse_args()

    data, audit = clean_source(args.input)
    splitter = GroupShuffleSplit(n_splits=100, test_size=0.2, random_state=SEED)
    for attempt, (train_index, test_index) in enumerate(
        splitter.split(data, groups=data[GROUP]), start=1
    ):
        train, test = data.iloc[train_index], data.iloc[test_index]
        if set(train[TARGET]) == set(test[TARGET]) == set(data[TARGET]):
            break
    else:
        raise ValueError("Could not create an ID-disjoint split containing every VA group.")
    train, test = data.iloc[train_index], data.iloc[test_index]
    verify_partitions(train, test)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    train.to_csv(args.output_dir / "Train.csv", index=False)
    test.to_csv(args.output_dir / "test.csv", index=False)
    audit.update({"seed": SEED, "splitter": "GroupShuffleSplit",
                  "holdout_attempt": attempt, "overlapping_ids": 0,
                  "train": split_summary(train), "test": split_summary(test)})
    write_json(ROOT / "results" / "data_summary.json", audit)
    print(f"Train.csv  {len(train):,} rows in {train[GROUP].nunique():,} ID groups")
    print(f"test.csv   {len(test):,} rows in {test[GROUP].nunique():,} ID groups")
    print("Shared IDs: 0")


if __name__ == "__main__":
    main()
