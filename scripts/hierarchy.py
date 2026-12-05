import sys
from pathlib import Path
import pandas as pd


def audit_taxonomic_hierarchy(csv_path: Path) -> None:
    df = pd.read_csv(csv_path, low_memory=False)
    levels = ["classe", "ordre", "famille", "genre", "espece"]

    for col in levels:
        if col not in df.columns:
            raise ValueError(f"Colonne manquante : {col}")
        df[col] = (
            df[col]
            .apply(lambda v: v.strip() if isinstance(v, str) else "<MANQUANT>")
            .fillna("<MANQUANT>")
        )

    pairs = [
        ("classe", "ordre"),
        ("ordre", "famille"),
        ("famille", "genre"),
        ("genre", "espece"),
    ]

    for parent, child in pairs:
        print(f"=== {parent.upper()} -> {child.upper()} ===")
        ct = pd.crosstab(df[parent], df[child], margins=True)
        print(ct.to_string())

        # Détecte si une même valeur enfant apparaît sous plusieurs parents (hors 'Inconnu')
        known = df[df[child] != "Inconnu"]
        multi_parents = known.groupby(child)[parent].nunique()
        shared = multi_parents[multi_parents > 1]

        print(f"\n[{child} connus présents sous >1 {parent}] : {len(shared)}")
        for val in shared.index:
            breakdown = df[df[child] == val].groupby(parent).size().to_dict()
            print(f"  - {child}='{val}' -> {breakdown}")
        print()

    # Vérifie si un nom de famille est contenu comme sous-chaîne dans un autre nom de famille
    fams = sorted(df["famille"].unique())
    print("=== VÉRIFICATION D'INCLUSION TEXTUELLE ENTRE FAMILLES ===")
    found_sub = False
    for f1 in fams:
        for f2 in fams:
            if f1 != f2 and f1 != "Inconnu" and f2 != "Inconnu" and f1.lower() in f2.lower():
                print(f"  - '{f1}' est inclus dans '{f2}'")
                found_sub = True
    if not found_sub:
        print("  Aucune inclusion textuelle détectée entre noms de familles connus.")


if __name__ == "__main__":
    target_csv = (
        Path(sys.argv[1])
        if len(sys.argv) > 1
        else Path("/workspace/data/raw/dataset_nacre_train.csv")
    )
    audit_taxonomic_hierarchy(target_csv)