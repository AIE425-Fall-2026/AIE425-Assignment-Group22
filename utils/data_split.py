# AIE425 Intelligent Recommender Systems - Group 22, Fall 2026-2027
# Hazem Mohamed Aboelrous - 223105573
# Ahmed Nabil Hasan - 223103503
# Hussien Naser Mahdy - 223103491
"""The single train/validation/test split shared by all assignment sections.

    python utils/data_split.py      creates the split once; later runs only verify it

Later code must call load_data_split(), which reads the saved files and never re-splits.
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from utils.data_preprocessing import load_clean_ratings, save_json  # noqa: E402

SEED = 425
TEST_FRACTION = 0.20              # of all ratings
VALIDATION_FRACTION = 0.20        # of the ratings left after removing test
NAMES = ["train", "validation", "test"]
KEYS = ["user_id", "book_id"]
PROCEDURE = [
    "Clean ratings with load_clean_ratings() and sort by (user_id, book_id).",
    "Shuffle all rows once with numpy.random.default_rng(425).",
    "Protect the first shuffled row of every user and of every book; protected rows stay in train.",
    "Test = first round(0.20 x N) unprotected rows in shuffled order.",
    "Validation = next round(0.20 x (N - test)) unprotected rows.",
    "Train = all other rows.",
]


def split_dir(root=ROOT) -> Path:
    return Path(root) / "dataset" / "splits"


def make_split(ratings: pd.DataFrame):
    """Constrained random edge split: every user and book keeps at least one training rating."""
    data = ratings.sort_values(KEYS).reset_index(drop=True)
    n = len(data)
    order = np.random.default_rng(SEED).permutation(n)
    shuffled = data.iloc[order]
    protected = (~shuffled.user_id.duplicated() | ~shuffled.book_id.duplicated()).to_numpy()
    free = order[~protected]
    n_test = round(TEST_FRACTION * n)
    n_validation = round(VALIDATION_FRACTION * (n - n_test))
    n_test = min(n_test, len(free))                       # coverage takes priority
    n_validation = min(n_validation, len(free) - n_test)
    label = np.zeros(n, dtype=np.int8)
    label[free[:n_test]] = 2
    label[free[n_test:n_test + n_validation]] = 1
    parts = [data[label == i] for i in range(3)]
    return parts, int(protected.sum())


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_data_split(root=ROOT):
    """Return (train_df, validation_df, test_df) from the saved files."""
    folder = split_dir(root)
    summary_file = folder / "split_summary.json"
    if not summary_file.exists():
        raise FileNotFoundError("No saved split. Run: python utils/data_split.py")
    hashes = json.loads(summary_file.read_text(encoding="utf-8"))["sha256"]
    frames = []
    for name in NAMES:
        path = folder / f"{name}.csv"
        if _sha256(path) != hashes[name]:
            raise ValueError(f"{path.name} has changed since the split was created.")
        frames.append(pd.read_csv(path))
    return tuple(frames)


def verify_split(parts, ratings) -> dict:
    """Check partitioning and coverage; return the measured statistics."""
    train, validation, test = parts
    combined = pd.concat(parts, ignore_index=True)
    assert len(combined) == len(ratings), "row counts do not add up"
    assert not combined.duplicated(KEYS).any(), "a user-book pair occurs twice"
    a = combined.sort_values(KEYS).to_numpy()
    b = ratings[["user_id", "book_id", "rating"]].sort_values(KEYS).to_numpy()
    assert np.array_equal(a, b), "split rows differ from the cleaned data"
    stats = {"total_cleaned_observations": len(ratings)}
    for name, part in zip(NAMES, parts):
        stats[f"{name}_observations"] = len(part)
    for name, part in zip(NAMES, parts):
        stats[f"{name}_percent"] = 100 * len(part) / len(ratings)
    stats["validation_percent_of_non_test"] = 100 * len(validation) / (len(train) + len(validation))
    for name, part in zip(NAMES, parts):
        stats[f"{name}_unique_users"] = part.user_id.nunique()
        stats[f"{name}_unique_items"] = part.book_id.nunique()
    for name, part in [("test", test), ("validation", validation)]:
        stats[f"{name}_users_absent_from_train"] = len(set(part.user_id) - set(train.user_id))
        stats[f"{name}_items_absent_from_train"] = len(set(part.book_id) - set(train.book_id))
    assert stats["test_users_absent_from_train"] == 0
    assert stats["test_items_absent_from_train"] == 0
    return stats


def main():
    ratings, _, _ = load_clean_ratings(ROOT)
    folder = split_dir()
    if (folder / "split_summary.json").exists():
        verify_split(load_data_split(), ratings)
        print("Existing split verified; nothing was regenerated.")
        return
    folder.mkdir(parents=True, exist_ok=True)
    parts, protected = make_split(ratings)
    stats = verify_split(parts, ratings)
    for name, part in zip(NAMES, parts):
        part.to_csv(folder / f"{name}.csv", index=False, lineterminator="\n")
    stats.update(random_seed=SEED, protected_training_rows=protected, procedure=PROCEDURE,
                 numpy_version=np.__version__,
                 sha256={name: _sha256(folder / f"{name}.csv") for name in NAMES})
    save_json(stats, folder / "split_summary.json")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
