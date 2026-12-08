from pathlib import Path

import joblib
import pandas as pd
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from ml.utils.feature_transformer import (
    drop_non_feature_columns,
    engineer_features,
    resolve_reference_timestamp,
)
from sklearn.decomposition import PCA

# ---------------------------------------------------
# Paths
# ---------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = BASE_DIR / "data" / "processed" / "processed_dataset.csv"
OUTPUT_FILE = BASE_DIR / "data" / "processed" / "feature_dataset.csv"

ARTIFACTS_DIR = BASE_DIR / "artifacts"

SCALER_FILE = ARTIFACTS_DIR / "scaler.pkl"
ENCODER_FILE = ARTIFACTS_DIR / "encoder.pkl"
FEATURE_COLUMNS_FILE = ARTIFACTS_DIR / "feature_columns.pkl"
PCA_FILE = ARTIFACTS_DIR / "pca.pkl"


def feature_engineering():

    # ---------------------------------------------------
    # Load Dataset
    # ---------------------------------------------------
    df = pd.read_csv(INPUT_FILE)

    # ---------------------------------------------------
    # Reduce Language Categories
    # ---------------------------------------------------
    top_languages = [
        "Python",
        "JavaScript",
        "TypeScript",
        "Java",
        "C",
        "C++",
        "Go",
        "Rust",
    ]

    df["language"] = df["language"].apply(
        lambda x: x if x in top_languages else "Other"
    )

    # ---------------------------------------------------
    # Apply Feature Engineering
    # ---------------------------------------------------
    # Use the collection snapshot (or the fixed legacy anchor) instead of the
    # current system time so the feature matrix is reproducible.
    reference_timestamp = resolve_reference_timestamp(df)
    df = engineer_features(
        df,
        reference_timestamp=reference_timestamp,
    )

    # ---------------------------------------------------
    # Encode ONLY Language
    # ---------------------------------------------------
    encoder = OneHotEncoder(
        sparse_output=False,
        handle_unknown="ignore",
    )

    encoded = encoder.fit_transform(
        df[["language"]]
    )

    encoded_df = pd.DataFrame(
        encoded,
        columns=encoder.get_feature_names_out(
            ["language"]
        ),
    )

    # ---------------------------------------------------
    # Drop Unused Columns
    # ---------------------------------------------------
    # Includes collection status/completeness/page columns and the snapshot
    # timestamp.  They are audit metadata, never model features.
    df = drop_non_feature_columns(df)

    missing_columns = sorted(
        df.columns[df.isna().any()].tolist()
    )
    if missing_columns:
        raise ValueError(
            "Feature matrix contains missing values in: "
            + ", ".join(missing_columns)
            + "\nRun preprocessing with --incomplete-policy exclude so failed "
            "or incomplete API requests are not treated as zero."
        )

    # ---------------------------------------------------
    # Merge Encoded Features
    # ---------------------------------------------------
    df = pd.concat(
        [
            df.reset_index(drop=True),
            encoded_df.reset_index(drop=True),
        ],
        axis=1,
    )

    # ---------------------------------------------------
    # Save Feature Columns
    # ---------------------------------------------------
    feature_columns = list(df.columns)

    print(f"\nFeature Count : {len(feature_columns)}")

    # ---------------------------------------------------
# Scale Features
# ---------------------------------------------------
    scaler = StandardScaler()

    scaled = scaler.fit_transform(df)

# ---------------------------------------------------
# PCA
# ---------------------------------------------------
    pca = PCA(
        n_components=0.95,
        random_state=42,
    )

    pca_features = pca.fit_transform(scaled)

    print(
        f"PCA Components : {pca.n_components_}"
    )

    feature_df = pd.DataFrame(
        pca_features,
        columns=[
            f"PC{i+1}"
            for i in range(pca.n_components_)
        ],
    )

    print(
    f"Explained Variance : "
    f"{pca.explained_variance_ratio_.sum():.4f}"
)
    
    # ---------------------------------------------------
    # Save Artifacts
    # ---------------------------------------------------
    ARTIFACTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    joblib.dump(
        scaler,
        SCALER_FILE,
    )

    joblib.dump(
        encoder,
        ENCODER_FILE,
    )
    joblib.dump(
    pca,
    PCA_FILE,
)
    print(
    f"Explained Variance : "
    f"{pca.explained_variance_ratio_.sum():.4f}"
)

    joblib.dump(
        feature_columns,
        FEATURE_COLUMNS_FILE,
    )

    # ---------------------------------------------------
    # Save Dataset
    # ---------------------------------------------------
    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    feature_df.to_csv(
        OUTPUT_FILE,
        index=False,
    )

    # ---------------------------------------------------
    # Summary
    # ---------------------------------------------------
    print("\nFeature Engineering Completed")
    print("-" * 50)
    print(f"Repositories : {feature_df.shape[0]}")
    print(f"Features     : {feature_df.shape[1]}")
    print(f"\nDataset saved to:\n{OUTPUT_FILE}")
    print("\nArtifacts saved:")
    print(f"  • {SCALER_FILE.name}")
    print(f"  • {ENCODER_FILE.name}")
    print(f"  • {FEATURE_COLUMNS_FILE.name}")


if __name__ == "__main__":
    feature_engineering()