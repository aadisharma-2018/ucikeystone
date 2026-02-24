
import subprocess
import sys
from pathlib import Path

import pandas as pd


def run_cmd(args, cwd: Path) -> None:
    print(f"\n$ {' '.join(args)}")
    subprocess.run(args, cwd=str(cwd), check=True)


def assert_csv_shape(path: Path, expected_rows: int) -> None:
    df = pd.read_csv(path)
    assert df.shape[0] == expected_rows, f"{path} has {df.shape[0]} rows, expected {expected_rows}"
    assert df.shape[1] > 0, f"{path} has 0 columns"
    print(f"OK: {path.name} shape={df.shape}")


def main() -> None:
    root = Path(__file__).resolve().parent
    data_dir = root / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    # GaussianCopula smoke run
    out1 = data_dir / "synthetic_smoke_gaussian.csv"
    real1 = data_dir / "real_sample_smoke.csv"
    run_cmd(
        [
            sys.executable,
            "synthesize.py",
            "--rows",
            "200",
            "--out",
            str(out1.relative_to(root)),
            "--model",
            "gaussian_copula",
            "--real-sample-out",
            str(real1.relative_to(root)),
            "--real-sample-rows",
            "200",
        ],
        cwd=root,
    )
    assert_csv_shape(out1, expected_rows=200)
    assert_csv_shape(real1, expected_rows=200)

    # CTGAN smoke run (keep very small to stay fast)
    out2 = data_dir / "synthetic_smoke_ctgan.csv"
    run_cmd(
        [
            sys.executable,
            "synthesize.py",
            "--rows",
            "200",
            "--out",
            str(out2.relative_to(root)),
            "--model",
            "ctgan",
            "--epochs",
            "2",
        ],
        cwd=root,
    )
    assert_csv_shape(out2, expected_rows=200)

    print("\nSmoke tests passed.")


if __name__ == "__main__":
    main()