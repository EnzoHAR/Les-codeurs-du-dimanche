import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def detect_taxonomic_columns(df: pd.DataFrame) -> list[str]:
    """Détecte automatiquement les colonnes hiérarchiques dans l'ordre du plus large au plus fin."""
    candidates = [
        "classe", "class",
        "ordre", "order",
        "famille", "family",
        "genre", "genus",
        "espece", "espèce", "species",
        "sous_classe", "subclass",
    ]
    lower_map = {c.lower(): c for c in df.columns}
    found = [lower_map[k] for k in candidates if k in lower_map]
    if len(found) < 2:
        raise ValueError(
            f"Colonnes taxonomiques insuffisantes détectées ({found}). "
            f"Colonnes disponibles : {list(df.columns)}"
        )
    return found


def pick_feature_columns(df: pd.DataFrame, tax_cols: list[str], group_col: str | None) -> list[str]:
    """Sélectionne les colonnes numériques de features en excluant labels, IDs et groupes."""
    exclude = set(tax_cols)
    if group_col:
        exclude.add(group_col)
    for col in df.columns:
        cl = col.lower()
        if cl in {"id", "image_id", "individu_id", "indiv_id", "split", "fold"} or cl.endswith("_id"):
            exclude.add(col)

    num_cols = [c for c in df.columns if c not in exclude and pd.api.types.is_numeric_dtype(df[c])]
    if not num_cols:
        raise ValueError("Aucune colonne numérique de features trouvée.")
    return num_cols


def build_parent_map(df: pd.DataFrame, parent_col: str, child_col: str) -> dict[str, str]:
    """Associe chaque valeur enfant à son parent unique (ou le plus fréquent)."""
    sub = df[[child_col, parent_col]].dropna()
    counts = sub.groupby([child_col, parent_col]).size().reset_index(name="n")
    counts = counts.sort_values("n", ascending=False).drop_duplicates(subset=[child_col])
    return dict(zip(counts[child_col].astype(str), counts[parent_col].astype(str)))


def main():
    parser = argparse.ArgumentParser(description="Descente taxonomique et contrôle de hiérarchie")
    parser.add_argument("--input", required=True, help="Chemin vers le CSV de features + labels")
    parser.add_argument("--group-col", default=None, help="Colonne individu pour split sans fuite (ex: individu_id)")
    parser.add_argument("--threshold", type=float, default=0.55, help="Seuil minimum pour descendre d'un niveau")
    parser.add_argument("--levels", nargs="+", default=None, help="Niveaux ordonnés du plus large au plus fin")
    args = parser.parse_args()

    df = pd.read_csv(args.input)
    tax_cols = args.levels if args.levels else detect_taxonomic_columns(df)
    feat_cols = pick_feature_columns(df, tax_cols, args.group_col)

    # Nettoyage minimal sur les niveaux taxonomiques
    df = df.dropna(subset=tax_cols).copy()
    for col in tax_cols:
        df[col] = df[col].astype(str)

    X = df[feat_cols].fillna(0.0).to_numpy()
    groups = df[args.group_col].astype(str).to_numpy() if args.group_col else None

    if groups is not None:
        splitter = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=42)
        train_idx, test_idx = next(splitter.split(X, df[tax_cols[-1]], groups))
    else:
        rng = np.random.default_rng(42)
        perm = rng.permutation(len(df))
        cut = int(0.75 * len(df))
        train_idx, test_idx = perm[:cut], perm[cut:]

    X_train, X_test = X[train_idx], X[test_idx]
    df_train, df_test = df.iloc[train_idx].reset_index(drop=True), df.iloc[test_idx].reset_index(drop=True)

    # Entraînement d'un classifieur par niveau taxonomique
    models = {}
    raw_preds = {}
    raw_probs = {}

    for lvl in tax_cols:
        y_tr = df_train[lvl].to_numpy()
        y_te = df_test[lvl].to_numpy()
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
        clf.fit(X_train, y_tr)
        models[lvl] = clf
        raw_probs[lvl] = clf.predict_proba(X_test)
        raw_preds[lvl] = clf.classes_[np.argmax(raw_probs[lvl], axis=1)]

    # Contrôle de cohérence hiérarchique sur les prédictions indépendantes
    print(f"Niveaux évalués (du large au fin) : {' -> '.join(tax_cols)}")
    print(f"Nombre de lignes test : {len(df_test)} | Seuil descente : {args.threshold}\n")

    for i in range(1, len(tax_cols)):
        parent_lvl = tax_cols[i - 1]
        child_lvl = tax_cols[i]
        child_to_parent = build_parent_map(df, parent_lvl, child_lvl)

        expected_parents = np.array([child_to_parent.get(c, "") for c in raw_preds[child_lvl]])
        actual_parents = raw_preds[parent_lvl]
        violations = np.mean(expected_parents != actual_parents) * 100.0
        print(f"Incohérence brute [{parent_lvl} <- {child_lvl}] : {violations:.1f}% des prédictions")

    # Descente taxonomique conditionnelle avec seuil d'arrêt
    descent_preds = {lvl: [] for lvl in tax_cols}
    stopped_at = []

    for row_i in range(len(df_test)):
        parent_factor = 1.0
        stopped = False

        for lvl_i, lvl in enumerate(tax_cols):
            clf = models[lvl]
            classes = clf.classes_
            probs = raw_probs[lvl][row_i].copy()

            if lvl_i > 0:
                prev_lvl = tax_cols[lvl_i - 1]
                child_to_parent = build_parent_map(df, prev_lvl, lvl)
                chosen_parent = descent_preds[prev_lvl][row_i]

                if chosen_parent.startswith("STOP_"):
                    descent_preds[lvl].append(f"STOP_{lvl}")
                    continue

                # Pénalise les enfants qui n'appartiennent pas au parent retenu
                mask = np.array([child_to_parent.get(c, "") == chosen_parent for c in classes])
                if mask.any():
                    probs = np.where(mask, probs * parent_factor, 0.0)
                    if probs.sum() > 0:
                        probs = probs / probs.sum()

            best_idx = int(np.argmax(probs))
            best_prob = float(probs[best_idx])
            best_label = str(classes[best_idx])

            if best_prob < args.threshold and not stopped:
                stopped = True
                stopped_at.append(lvl)
                descent_preds[lvl].append(f"STOP_{lvl}({best_prob:.2f})")
            elif stopped:
                descent_preds[lvl].append(f"STOP_{lvl}")
            else:
                descent_preds[lvl].append(best_label)
                parent_factor = best_prob

        if not stopped:
            stopped_at.append("LEAF_REACHED")

    print("\n--- Comparaison par niveau (prédiction brute vs descente hiérarchique) ---")
    for lvl in tax_cols:
        y_true = df_test[lvl].to_numpy()
        y_raw = raw_preds[lvl]
        # Évalue uniquement les lignes où la descente a donné un label explicite
        y_desc = np.array(descent_preds[lvl])
        valid_mask = ~np.char.startswith(y_desc, "STOP_")

        acc_raw = accuracy_score(y_true, y_raw)
        f1_raw = f1_score(y_true, y_raw, average="macro", zero_division=0)

        if valid_mask.sum() > 0:
            acc_desc = accuracy_score(y_true[valid_mask], y_desc[valid_mask])
            f1_desc = f1_score(y_true[valid_mask], y_desc[valid_mask], average="macro", zero_division=0)
            cov = valid_mask.mean() * 100.0
            print(
                f"{lvl:12s} | Brut: acc={acc_raw:.3f}, f1_macro={f1_raw:.3f} | "
                f"Descente (couv={cov:.1f}%): acc={acc_desc:.3f}, f1_macro={f1_desc:.3f}"
            )
        else:
            print(f"{lvl:12s} | Brut: acc={acc_raw:.3f}, f1_macro={f1_raw:.3f} | Descente: 0% couvert")

    stop_series = pd.Series(stopped_at).value_counts(normalize=True) * 100.0
    print("\nRépartition des points d'arrêt de la descente :")
    for k, v in stop_series.items():
        print(f"  - {k}: {v:.1f}%")


if __name__ == "__main__":
    main()