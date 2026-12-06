import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from src.config import PROCESSED_DIR, DATASET_FILE, SPLIT_FILE, RANDOM_SEED


def split_by_star(y, groups, seed=RANDOM_SEED):
    """70/20/10 train/val/test split, grouped by star and stratified by label.

    Fold 0 is test (10%), folds 1-2 are val (20%), folds 3-9 are train (70%).
    """
    sgkf = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=seed)
    fold = np.empty(len(y), dtype=int)
    for k, (_, idx) in enumerate(sgkf.split(np.zeros(len(y)), y, groups)):
        fold[idx] = k

    test_i = np.where(fold == 0)[0]
    val_i = np.where(np.isin(fold, [1, 2]))[0]
    train_i = np.where(fold >= 3)[0]
    return train_i, val_i, test_i


def main():
    d = np.load(PROCESSED_DIR / DATASET_FILE)
    y, groups = d["label"], d["kepid"]

    train_i, val_i, test_i = split_by_star(y, groups)

    n = len(y)
    for name, idx in [("train", train_i), ("val", val_i), ("test", test_i)]:
        print(f"{name:5s}: {len(idx):5d} ({len(idx) / n:.1%}), "
              f"positive rate {y[idx].mean():.3f}, stars {len(np.unique(groups[idx]))}")

    tr, va, te = (set(groups[i]) for i in (train_i, val_i, test_i))
    assert not (tr & va or tr & te or va & te), "star leaked across splits"
    print("no star shared across splits")

    np.savez(PROCESSED_DIR / SPLIT_FILE, train=train_i, val=val_i, test=test_i)
    print("saved", PROCESSED_DIR / SPLIT_FILE)


if __name__ == "__main__":
    main()