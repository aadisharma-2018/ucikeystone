import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from fairlearn.datasets import fetch_diabetes_hospital
from sdv.metadata import SingleTableMetadata
from sdv.single_table import CTGANSynthesizer, GaussianCopulaSynthesizer


def load_real_data() -> pd.DataFrame:
    """Load the Fairlearn Diabetes 130-Hospitals dataset as a pandas DataFrame (includes target)."""
    bunch = fetch_diabetes_hospital(as_frame=True)
    # Fairlearn returns a dict-like "bunch" with a combined frame (features + target).
    df = bunch["frame"].copy()
    return df


def build_metadata(df: pd.DataFrame) -> SingleTableMetadata:
    """Create and auto-detect SDV SingleTableMetadata from the dataframe."""
    metadata = SingleTableMetadata()
    metadata.detect_from_dataframe(data=df)
    return metadata


def train_synthesizer(
    df: pd.DataFrame,
    metadata: SingleTableMetadata,
    model_name: str,
    epochs: int = 100,
):
    """Train an SDV synthesizer."""
    model_name = model_name.lower().strip()

    if model_name == "gaussian_copula":
        synthesizer = GaussianCopulaSynthesizer(metadata)
    elif model_name == "ctgan":
        synthesizer = CTGANSynthesizer(metadata, epochs=epochs)
    else:
        raise ValueError("model_name must be one of: gaussian_copula, ctgan")

    synthesizer.fit(df)
    return synthesizer


def sample_synthetic(synthesizer, n: int) -> pd.DataFrame:
    """Sample n synthetic rows from a trained synthesizer."""
    return synthesizer.sample(num_rows=n)


def _print_missing_rates(real_df: pd.DataFrame, synth_df: pd.DataFrame) -> None:
    real_miss = real_df.isna().mean().sort_values(ascending=False)
    synth_miss = synth_df.isna().mean().reindex(real_miss.index).fillna(0.0)

    out = pd.DataFrame({"real_missing_rate": real_miss, "synth_missing_rate": synth_miss})
    print("\n--- Missing rates (real vs synthetic) ---")
    print(out.to_string())


def _print_numeric_stats(real_df: pd.DataFrame, synth_df: pd.DataFrame) -> None:
    numeric_cols = real_df.select_dtypes(include=[np.number]).columns.tolist()
    if not numeric_cols:
        print("\n--- Numeric stats ---\nNo numeric columns detected.")
        return

    rows = []
    for col in numeric_cols:
        r = real_df[col]
        s = synth_df[col] if col in synth_df.columns else pd.Series(dtype=float)

        rows.append(
            {
                "column": col,
                "real_mean": float(r.mean()) if r.notna().any() else np.nan,
                "real_std": float(r.std(ddof=1)) if r.notna().any() else np.nan,
                "synth_mean": float(s.mean()) if s.notna().any() else np.nan,
                "synth_std": float(s.std(ddof=1)) if s.notna().any() else np.nan,
            }
        )

    out = pd.DataFrame(rows).set_index("column")
    print("\n--- Numeric col mean/std (real vs synthetic) ---")
    print(out.to_string())


def _print_categorical_topk(real_df: pd.DataFrame, synth_df: pd.DataFrame, k: int = 5) -> None:
    cat_cols = real_df.select_dtypes(exclude=[np.number]).columns.tolist()
    if not cat_cols:
        print("\n--- Categorical frequencies ---\nNo categorical columns detected.")
        return

    print("\n--- Categorical top-5 value frequencies (real vs synthetic) ---")
    for col in cat_cols:
        print(f"\nColumn: {col}")
        real_counts = (
            real_df[col]
            .astype("object")
            .fillna("<NA>")
            .value_counts(normalize=True)
            .head(k)
        )
        synth_counts = (
            synth_df[col]
            .astype("object")
            .fillna("<NA>")
            .value_counts(normalize=True)
            .head(k)
            if col in synth_df.columns
            else pd.Series(dtype=float)
        )

        print("Real (top-5, fraction):")
        print(real_counts.to_string())
        print("Synthetic (top-5, fraction):")
        print(synth_counts.to_string())


def evaluate_quick(real_df: pd.DataFrame, synth_df: pd.DataFrame) -> None:
    """Basic, fast console sanity checks for MVP."""
    print("\n--- Columns ---")
    print(list(real_df.columns))

    print("\n--- Real dtypes ---")
    print(real_df.dtypes.to_string())

    print("\n--- Synthetic dtypes ---")
    # Align to real columns where possible to make comparison easier.
    synth_dtypes = synth_df.dtypes.reindex(real_df.columns)
    print(synth_dtypes.to_string())

    _print_missing_rates(real_df, synth_df)
    _print_numeric_stats(real_df, synth_df)
    _print_categorical_topk(real_df, synth_df, k=5)


def _ensure_parent_dir(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="MVP: generate synthetic tabular data from Fairlearn diabetes hospital dataset using SDV."
    )
    parser.add_argument("--rows", type=int, default=5000, help="Number of synthetic rows to generate.")
    parser.add_argument(
        "--out",
        type=str,
        default="data/synthetic.csv",
        help="Output path for synthetic CSV (relative to synth_mvp/).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="gaussian_copula",
        choices=["gaussian_copula", "ctgan"],
        help="Synthesizer model to train.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=100,
        help="CTGAN epochs (only used when --model ctgan).",
    )
    parser.add_argument(
        "--real-sample-out",
        type=str,
        default="data/real_sample.csv",
        help="Output path for real sample CSV (relative to synth_mvp/).",
    )
    parser.add_argument(
        "--real-sample-rows",
        type=int,
        default=5000,
        help="Number of rows to save in the real sample CSV.",
    )
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent
    out_path = (project_root / args.out).resolve()
    real_sample_path = (project_root / args.real_sample_out).resolve()

    print("Loading real dataset (Fairlearn: diabetes_hospital)...")
    real_df = load_real_data()

    print(f"\nSaving real sample ({min(args.real_sample_rows, len(real_df))} rows) to: {real_sample_path}")
    _ensure_parent_dir(real_sample_path)
    real_df.sample(n=min(args.real_sample_rows, len(real_df)), random_state=42).to_csv(real_sample_path, index=False)

    print("\nBuilding SDV metadata (auto-detect)...")
    metadata = build_metadata(real_df)

    print(f"\nTraining synthesizer: {args.model}")
    if args.model == "ctgan":
        print(f"CTGAN epochs: {args.epochs}")
    synthesizer = train_synthesizer(real_df, metadata, args.model, epochs=args.epochs)

    print(f"\nSampling {args.rows} synthetic rows...")
    synth_df = sample_synthetic(synthesizer, args.rows)

    print(f"\nSaving synthetic data to: {out_path}")
    _ensure_parent_dir(out_path)
    synth_df.to_csv(out_path, index=False)

    print("\nRunning quick evaluation (console)...")
    evaluate_quick(real_df, synth_df)

    print("\nDone.")


if __name__ == "__main__":
    main()