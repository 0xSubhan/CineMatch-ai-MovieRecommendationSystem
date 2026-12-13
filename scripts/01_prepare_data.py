"""Phase 1 pipeline: clean raw Kaggle CSVs, persist processed pickles, and generate EDA assets."""

from __future__ import annotations

import sys

from cinematch.data_prep import prepare_data
from cinematch.eda import generate_eda_assets


def main() -> int:
    try:
        movies, ratings, summary = prepare_data()
    except FileNotFoundError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    generate_eda_assets(movies, ratings)
    print(
        f"PHASE 1 OK: users={summary['n_users']} movies={summary['n_movies']} "
        f"ratings={summary['n_ratings']} sparsity={summary['sparsity'] * 100:.2f}%"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
