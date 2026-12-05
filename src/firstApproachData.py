import pandas as pd
from sklearn.model_selection import GroupKFold

TAXO_COLS = ["classe", "ordre", "famille", "genre", "espece"]


def audit_taxonomie(df: pd.DataFrame, cols: list[str] = TAXO_COLS) -> None:
    """Affiche, dans l'ordre taxonomique, les valeurs et effectifs de chaque colonne."""
    for col in cols:
        if col not in df.columns:
            print(f"[{col}] -> colonne absente du DataFrame")
            continue

        vc_all = df[col].fillna("MANQUANT").value_counts(dropna=False)
        known_mask = df[col].notna() & (df[col].astype(str).str.strip().str.lower() != "inconnu")
        n_known = known_mask.sum()

        print(f"\n=== {col.upper()} | connus (hors 'Inconnu') : {n_known}/{len(df)} ===")
        for val, cnt in vc_all.items():
            pct = 100.0 * cnt / len(df)
            print(f"  - {val}: {cnt} ({pct:.1f}%)")


def build_group_key(df: pd.DataFrame) -> pd.Series:
    """Construit un identifiant de groupe anti-fuite à affiner selon les colonnes réelles."""
    parts = []
    for c in ["lot", "individu", "piece"]:
        if c in df.columns:
            parts.append(df[c].fillna("NA").astype(str).str.strip())
    if not parts:
        raise ValueError("Aucune colonne de regroupement ('lot', 'individu', 'piece') trouvée.")
    # Exemple : regrouper par lot + individu (à ajuster selon l'audit des données)
    if len(parts) >= 2:
        return parts[0] + "_" + parts[1]
    return parts[0]


def make_group_splits(df: pd.DataFrame, y_col: str, n_splits: int = 5):
    """Génère des indices (train_idx, val_idx) sans fuite entre groupes."""
    groups = build_group_key(df)
    valid_df = df.dropna(subset=[y_col]).reset_index(drop=True)
    valid_groups = groups.loc[valid_df.index].reset_index(drop=True)
    y = valid_df[y_col]

    n_groups = valid_groups.nunique()
    splits_count = min(n_splits, n_groups)
    gkf = GroupKFold(n_splits=splits_count)
    return valid_df, y, list(gkf.split(valid_df, y, groups=valid_groups))