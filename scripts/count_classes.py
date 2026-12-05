import sys
from pathlib import Path
import pandas as pd


def count_class_values(csv_path: Path, class_col: str = "classe", taxo_cols: list[str] | None = None) -> None:
    if taxo_cols is None:
        taxo_cols = ["ordre", "famille", "genre", "espece"]

    df = pd.read_csv(csv_path, low_memory=False)
    for col in [class_col] + [c for c in taxo_cols if c in df.columns]:
        df[col] = df[col].apply(lambda v: v.strip() if isinstance(v, str) else v)

    print(f"=== EFFECTIFS DE \x27{class_col}\x27 (total = {len(df)} lignes) ===")
    vc = df[class_col].fillna("<MANQUANT>").value_counts()
    for val, cnt in vc.items():
        pct = 100.0 * cnt / len(df)
        print(f"  - {val}: {cnt} ({pct:.1f}%)")

    for col in taxo_cols:
        if col not in df.columns:
            continue
        print(f"\n=== RÉPARTITION DE \x27{col}\x27 PAR \x27{class_col}\x27 ===")
        ct = pd.crosstab(
            df[class_col].fillna("<MANQUANT>"),
            df[col].fillna("<MANQUANT>"),
            margins=True,
        )
        print(ct.to_string())


if __name__ == "__main__":
    csv_file = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/workspace/data/raw/dataset_nacre_train.csv")
    count_class_values(csv_file)
