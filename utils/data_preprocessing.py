# AIE425 Intelligent Recommender Systems - Group 22, Fall 2026-2027
# Hazem Mohamed Aboelrous - 223105573
# Ahmed Nabil Hasan - 223103503
# Hussien Naser Mahdy - 223103491
"""Reusable loading, validation and cleaning for Goodbooks-10k (all assignment sections)."""
import json
import logging
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

LOG = logging.getLogger(__name__)
KEYS = ["user_id", "book_id"]
COLUMNS = KEYS + ["rating"]


def save_json(obj, path: Path) -> None:
    """Write JSON, converting NumPy scalar types."""
    Path(path).write_text(
        json.dumps(obj, indent=2, default=lambda v: v.item()), encoding="utf-8")


def find_ratings_file(root: Path) -> Path:
    """Find ratings.csv under dataset/, extracting goodbooks-10k.zip first if needed."""
    data_dir = root / "dataset"
    found = sorted(data_dir.rglob("ratings.csv"))
    if not found:
        archives = [p for p in (data_dir / "goodbooks-10k.zip", root / "goodbooks-10k.zip") if p.exists()]
        if not archives:
            raise FileNotFoundError("Put ratings.csv or goodbooks-10k.zip in the dataset/ folder.")
        with zipfile.ZipFile(archives[0]) as archive:
            archive.extractall(data_dir)
        found = sorted(data_dir.rglob("ratings.csv"))
    if not found:
        raise FileNotFoundError("ratings.csv was not found in the archive.")
    return found[0]


def load_clean_ratings(root: Path):
    """Return (clean ratings, validation summary, removed rows with reasons).

    Policy: rows with missing, non-numeric, non-integer or out-of-range (1-5) values
    are removed; exact duplicates are collapsed to one row; user-book pairs with
    CONFLICTING ratings are removed entirely (no basis for choosing one).
    Nothing is imputed, and missing ratings are never treated as zero.
    """
    path = find_ratings_file(root)
    LOG.info("Loading %s", path.relative_to(root))
    raw = pd.read_csv(path)
    absent = set(COLUMNS) - set(raw.columns)
    if absent:
        raise ValueError(f"ratings.csv lacks columns: {sorted(absent)}")
    removed = []
    summary = {
        "source_file": path.relative_to(root).as_posix(),
        "columns": list(raw.columns),
        "original_dtypes": {c: str(t) for c, t in raw.dtypes.items()},
        "records_before_cleaning": len(raw),
        "missing_values": {c: int(raw[c].isna().sum()) for c in COLUMNS},
    }
    data = raw[COLUMNS].apply(pd.to_numeric, errors="coerce")

    def drop(mask, reason, key):
        nonlocal data
        summary[key] = int(mask.sum())
        if mask.any():
            removed.append(raw.loc[data.index[mask], COLUMNS].assign(reason=reason))
            data = data[~mask]

    drop(data.isna().any(axis=1), "missing or non-numeric", "rows_removed_missing_or_non_numeric")
    drop((data % 1 != 0).any(axis=1), "non-integer value", "rows_removed_non_integer")
    drop(~data.rating.between(1, 5), "rating outside 1-5", "rows_removed_out_of_range")
    drop(data.duplicated(COLUMNS), "exact duplicate", "rows_removed_exact_duplicates")
    drop(data.duplicated(KEYS, keep=False), "conflicting duplicate", "rows_removed_conflicting_duplicates")
    data = data.astype({"user_id": np.int32, "book_id": np.int32, "rating": np.int8}).reset_index(drop=True)
    if data.empty:
        raise ValueError("No valid ratings remain after cleaning.")
    summary.update(records_after_cleaning=len(data), records_removed=len(raw) - len(data),
                   rating_min=int(data.rating.min()), rating_max=int(data.rating.max()))
    log = pd.concat(removed) if removed else pd.DataFrame(columns=COLUMNS + ["reason"])
    return data, summary, log
