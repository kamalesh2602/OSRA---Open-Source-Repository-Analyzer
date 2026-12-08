"""Status-aware preprocessing for OSRA repository datasets.

Two input formats are supported:

* **Legacy** datasets (the checked-in 250-repository snapshot) have no
  collection metadata.  They keep the historical preprocessing behaviour,
  including ``fillna(0)`` for API-derived counts.  This is retained only for
  backward compatibility; those zeros cannot be distinguished from failed
  requests.
* **Fresh** datasets written by ``collect_data.py`` include
  ``collection_status``, per-subresource ``*_status`` / ``*_complete`` columns
  and ``snapshot_timestamp``.  For these, a numeric zero is preserved only when
  the collector explicitly reported ``ok``/``empty``.  Failed, forbidden,
  unauthorized, rate-limited or incomplete requests stay missing (``NaN``)
  and are never converted to zero.

Incomplete rows are excluded by default.  Use ``--incomplete-policy keep`` to
retain them with ``NaN`` values for downstream inspection.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import pandas as pd

from ml.utils.feature_transformer import COLLECTION_METADATA_COLUMNS

BASE_DIR = Path(__file__).resolve().parent.parent

DEFAULT_INPUT_FILE = BASE_DIR / "data" / "raw" / "repository_dataset.csv"
DEFAULT_OUTPUT_FILE = BASE_DIR / "data" / "processed" / "processed_dataset.csv"

# The checked-in 250-repository dataset must never be used as an output path.
LEGACY_RAW_FILE = BASE_DIR / "data" / "raw" / "repository_dataset.csv"

# Statuses that mean "the request finished successfully".  ``empty`` is a
# genuine empty result and therefore a genuine zero.
SUCCESS_STATUSES = {"ok", "empty"}

# API-derived feature -> collector subresource that produced it.
API_FEATURES = {
    "contributors": "contributors",
    "releases": "releases",
    "branches": "branches",
    "readme_size": "readme",
}

BOOL_COLUMNS = [
    "has_wiki",
    "has_projects",
    "has_issues",
    "has_pages",
    "archived",
    "disabled",
]

DATE_COLUMNS = [
    "created_at",
    "updated_at",
    "pushed_at",
]

INCOMPLETE_POLICIES = ("exclude", "keep")


def _as_bool_series(series: pd.Series) -> pd.Series:
    """Interpret collector completeness flags (bool or CSV string)."""
    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False).astype(bool)

    return (
        series.astype(str)
        .str.strip()
        .str.lower()
        .isin({"true", "1", "yes"})
    )


def is_status_aware(df: pd.DataFrame) -> bool:
    """Return True when a dataframe carries fresh-collector metadata."""
    return any(column in df.columns for column in COLLECTION_METADATA_COLUMNS)


def _resource_missing_mask(df: pd.DataFrame, resource: str) -> pd.Series:
    """Rows where ``resource`` cannot be trusted to hold a genuine value."""
    missing = pd.Series(False, index=df.index)

    status_column = f"{resource}_status"
    complete_column = f"{resource}_complete"

    if status_column in df.columns:
        statuses = df[status_column].astype(str).str.strip().str.lower()
        missing |= ~statuses.isin(SUCCESS_STATUSES)
    elif "collection_status" in df.columns:
        # No per-resource detail: only a fully complete row is trustworthy.
        missing |= (
            df["collection_status"].astype(str).str.strip().str.lower()
            != "complete"
        )

    if complete_column in df.columns:
        missing |= ~_as_bool_series(df[complete_column])

    return missing


def apply_status_aware_missing(df: pd.DataFrame) -> pd.DataFrame:
    """Set API-derived features to NaN unless collection succeeded.

    Genuine zeros (status ``ok``/``empty`` with a complete page walk) are kept.
    Failed/forbidden/unauthorized/rate-limited/incomplete requests never become
    zero.
    """
    df = df.copy()

    for feature, resource in API_FEATURES.items():
        if feature not in df.columns:
            continue

        values = pd.to_numeric(df[feature], errors="coerce")
        missing = _resource_missing_mask(df, resource)
        # A success status without a value is still not a usable measurement.
        missing |= values.isna()

        df[feature] = values.where(~missing)

    return df


def incomplete_row_mask(df: pd.DataFrame) -> pd.Series:
    """Rows that are not fully collected or that lack an API-derived value."""
    incomplete = pd.Series(False, index=df.index)

    if "collection_status" in df.columns:
        incomplete |= (
            df["collection_status"].astype(str).str.strip().str.lower()
            != "complete"
        )

    for feature, resource in API_FEATURES.items():
        if feature not in df.columns:
            continue
        incomplete |= _resource_missing_mask(df, resource)
        incomplete |= pd.to_numeric(df[feature], errors="coerce").isna()

    return incomplete


def _guard_output(output_path: Path, overwrite: bool) -> None:
    resolved = output_path.resolve()

    if resolved == LEGACY_RAW_FILE.resolve():
        raise SystemExit(
            "Refusing to write preprocessing output over the checked-in "
            f"250-repository raw dataset at {LEGACY_RAW_FILE}.\n"
            "Choose a processed output path."
        )

    if resolved.exists() and not overwrite:
        raise SystemExit(
            f"Output already exists: {resolved}\n"
            "Choose a new --output path, or pass --overwrite explicitly."
        )


def _atomic_write_csv(df: pd.DataFrame, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_name(output_path.name + ".tmp")
    df.to_csv(temporary, index=False)
    os.replace(temporary, output_path)


def preprocess(
    input_file: str | Path | None = None,
    output_file: str | Path | None = None,
    overwrite: bool = False,
    incomplete_policy: str = "exclude",
) -> pd.DataFrame:
    """Preprocess a legacy or freshly collected dataset.

    Returns the processed dataframe.  The output CSV is written atomically and
    never replaces an existing file unless ``overwrite=True``.
    """
    if incomplete_policy not in INCOMPLETE_POLICIES:
        raise ValueError(
            "incomplete_policy must be one of "
            f"{', '.join(INCOMPLETE_POLICIES)} (got {incomplete_policy!r})"
        )

    input_path = Path(input_file) if input_file is not None else DEFAULT_INPUT_FILE
    output_path = (
        Path(output_file) if output_file is not None else DEFAULT_OUTPUT_FILE
    )

    _guard_output(output_path, overwrite)

    df = pd.read_csv(input_path)
    status_aware = is_status_aware(df)

    print(df["category"].value_counts())

    # Remove duplicates
    df.drop_duplicates(
        subset=["owner", "repository"],
        inplace=True,
    )

    if status_aware:
        df = apply_status_aware_missing(df)
        excluded = incomplete_row_mask(df)
        excluded_count = int(excluded.sum())
        if incomplete_policy == "exclude":
            df = df.loc[~excluded].copy()
    else:
        # Legacy fallback: preserve the historical fillna(0) behaviour so old
        # datasets continue to work.  Documented as semantically different.
        df["contributors"] = df["contributors"].fillna(0)
        df["releases"] = df["releases"].fillna(0)
        df["readme_size"] = df["readme_size"].fillna(0)
        excluded_count = 0

    # Fill categorical/identity values that have always had textual defaults.
    df["language"] = df["language"].fillna("Unknown")
    df["license"] = df["license"].fillna("No License")

    # Convert booleans (tolerates CSV strings such as "False")
    for col in BOOL_COLUMNS:
        df[col] = _as_bool_series(df[col]).astype(int)

    # Convert dates
    for col in DATE_COLUMNS:
        df[col] = pd.to_datetime(df[col], utc=True)

    df.reset_index(drop=True, inplace=True)

    report = {
        "dataset_type": "fresh" if status_aware else "legacy",
        "input_file": str(input_path),
        "output_file": str(output_path),
        "rows": int(len(df)),
        "excluded_incomplete_rows": excluded_count,
        "incomplete_policy": incomplete_policy if status_aware else "legacy_fillna_zero",
        "api_missing_counts": {
            feature: int(df[feature].isna().sum())
            for feature in API_FEATURES
            if feature in df.columns
        },
        "snapshot_timestamps": (
            sorted(
                {
                    str(value)
                    for value in df["snapshot_timestamp"].dropna().unique()
                }
            )
            if "snapshot_timestamp" in df.columns
            else []
        ),
    }
    df.attrs["preprocess_report"] = report

    _atomic_write_csv(df, output_path)

    if status_aware:
        print(
            "Dataset type: fresh collector output "
            "(status-aware missing-data handling)."
        )
        print(
            f"Incomplete policy: {incomplete_policy} "
            f"({excluded_count} row(s) excluded)."
        )
    else:
        print(
            "Dataset type: legacy (no collection status columns). "
            "Historical fillna(0) behaviour is preserved."
        )
        print(
            "Note: legacy zeros may include failed API requests and are not "
            "equivalent to fresh-collector zeros."
        )

    print("Preprocessing completed.")
    print(f"Rows written: {len(df)}")
    print(f"Saved to: {output_path}")

    return df


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Preprocess a legacy or status-aware OSRA repository dataset "
            "without converting failed API requests into zero values."
        )
    )
    parser.add_argument(
        "--input",
        default=str(DEFAULT_INPUT_FILE),
        help="Raw dataset CSV (default: %(default)s)",
    )
    parser.add_argument(
        "--output",
        default=str(DEFAULT_OUTPUT_FILE),
        help="Processed destination CSV (default: %(default)s)",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow replacing an existing output file.",
    )
    parser.add_argument(
        "--incomplete-policy",
        choices=INCOMPLETE_POLICIES,
        default="exclude",
        help=(
            "How to handle rows with failed/incomplete API-derived features. "
            "exclude drops them; keep retains them with NaN values "
            "(default: %(default)s)."
        ),
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    preprocess(
        input_file=args.input,
        output_file=args.output,
        overwrite=args.overwrite,
        incomplete_policy=args.incomplete_policy,
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
