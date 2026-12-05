import argparse
from collections import Counter
import json
from pathlib import Path
import time
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
import timm
import torch

LEVELS = ["classe", "ordre", "famille", "genre", "espece"]

# Graphe strict issu du schéma taxonomique (sans "Inconnu")
SCHEMA_CHILDREN: dict[tuple[str, str], list[str]] = {
    ("ROOT", "classe"): ["Bivalve", "Gasteropode"],
    # Bivalve
    ("classe:Bivalve", "ordre"): ["Ostreida", "Pectinida", "Pteriida", "Unionoida", "Veneroida"],
    ("ordre:Ostreida", "famille"): [],
    ("ordre:Pectinida", "famille"): ["Anomiidae"],
    ("famille:Anomiidae", "genre"): ["Anomia"],
    ("genre:Anomia", "espece"): [],
    ("ordre:Pteriida", "famille"): ["Pteriidae"],
    ("famille:Pteriidae", "genre"): ["Pinctada"],
    ("genre:Pinctada", "espece"): ["maxima", "margaritifera"],
    ("ordre:Unionoida", "famille"): ["Margaritiferidae"],
    ("famille:Margaritiferidae", "genre"): ["Margaritifera"],
    ("genre:Margaritifera", "espece"): ["margaritifera"],
    ("ordre:Veneroida", "famille"): ["Veneridae"],
    ("famille:Veneridae", "genre"): [],
    # Gasteropode
    ("classe:Gasteropode", "ordre"): ["Lepetellida", "Trochida"],
    ("ordre:Lepetellida", "famille"): ["Haliotidae"],
    ("famille:Haliotidae", "genre"): ["Haliotis"],
    ("genre:Haliotis", "espece"): ["tuberculata"],
    ("ordre:Trochida", "famille"): ["Calliostomatidae", "Trochidae"],
    ("famille:Calliostomatidae", "genre"): ["Calliostoma"],
    ("genre:Calliostoma", "espece"): [],
    ("famille:Trochidae", "genre"): ["Trochus", "Monodonta"],
    ("genre:Trochus", "espece"): ["niloticus"],
    ("genre:Monodonta", "espece"): [],
}


def softmax(scores: np.ndarray, temp: float = 1.0) -> np.ndarray:
    z = (scores - np.max(scores)) / max(temp, 1e-8)
    exp_z = np.exp(z)
    return exp_z / np.sum(exp_z)


def is_known_label(val: object) -> bool:
    if val is None or pd.isna(val):
        return False
    s = str(val).strip().lower()
    return s not in {"", "inconnu", "unknown", "nan", "none"}


def filter_micro_only(X: np.ndarray, df: pd.DataFrame) -> tuple[np.ndarray, pd.DataFrame]:
    """Filtre X et df pour ne conserver que les lignes de modalité 'micro'."""
    if "modalite" in df.columns:
        mod_s = df["modalite"].fillna("").astype(str).str.strip().str.lower()
    elif "modality" in df.columns:
        mod_s = df["modality"].fillna("").astype(str).str.strip().str.lower()
    elif "rel_path" in df.columns:
        paths_s = df["rel_path"].fillna("").astype(str).str.lower()
        mod_s = pd.Series(
            np.where(
                paths_s.str.contains("macro"),
                "macro",
                np.where(paths_s.str.contains("micro"), "micro", "autre"),
            ),
            index=df.index,
        )
    else:
        raise ValueError("Impossible de filtrer 'micro' : colonne modalité ou rel_path absente.")

    micro_mask = (mod_s == "micro").to_numpy()
    if len(X) != len(df):
        raise ValueError(f"Incohérence de taille : len(X)={len(X)} != len(df)={len(df)}")

    X_micro = X[micro_mask]
    df_micro = df.loc[micro_mask].copy().reset_index(drop=True)
    print(f"[FILTER] Modalité 'micro' uniquement : {len(df_micro)} images gardées, shape={X_micro.shape}", flush=True)
    return X_micro, df_micro


def load_or_extract_embeddings(
    df: pd.DataFrame,
    embeddings_path: Path | None,
    images_root: Path,
    model_name: str = "resnet50d",
    batch_size: int = 16,
) -> tuple[np.ndarray, pd.DataFrame]:
    """Charge X_*.npy si présent et compatible avec df, sinon extrait via timm et sauvegarde."""
    if embeddings_path is not None and embeddings_path.exists():
        X_loaded = np.load(embeddings_path)
        if len(X_loaded) == len(df):
            print(f"[CACHE] Embeddings chargés depuis {embeddings_path} : {X_loaded.shape}", flush=True)
            return X_loaded, df.reset_index(drop=True)
        print(
            f"[WARN] Taille embeddings ({len(X_loaded)}) != lignes CSV ({len(df)}). Nouvelle extraction...",
            flush=True,
        )

    if "rel_path" not in df.columns:
        raise ValueError(
            "Colonne 'rel_path' absente et embeddings introuvables. "
            "Passez --embeddings data/processed/X_resnet50d.npy ou un CSV avec features numériques."
        )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[INFO] Device : {device} | Extraction {model_name} sur {len(df)} images...", flush=True)
    model = timm.create_model(model_name, pretrained=True, num_classes=0).to(device)
    model.eval()
    cfg = timm.data.resolve_model_data_config(model)
    transform = timm.data.create_transform(**cfg, is_training=False)

    feats: list[np.ndarray] = []
    batch_tensors: list[torch.Tensor] = []
    kept_indices: list[int] = []

    with torch.no_grad():
        for idx, rel in enumerate(df["rel_path"]):
            p = images_root / str(rel)
            try:
                with Image.open(p) as im:
                    batch_tensors.append(transform(im.convert("RGB")))
                kept_indices.append(idx)
            except Exception as e:
                print(f"[SKIP] {rel} -> {type(e).__name__}: {e}", flush=True)

            if len(batch_tensors) == batch_size:
                x = torch.stack(batch_tensors).to(device)
                feats.append(model(x).cpu().numpy())
                batch_tensors = []

        if batch_tensors:
            x = torch.stack(batch_tensors).to(device)
            feats.append(model(x).cpu().numpy())

    X = np.vstack(feats) if feats else np.empty((0, 0), dtype=np.float32)
    df_kept = df.iloc[kept_indices].copy().reset_index(drop=True)

    if embeddings_path is not None and len(X) > 0:
        embeddings_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(embeddings_path, X)
        print(f"[SAVE] Embeddings enregistrés dans {embeddings_path}", flush=True)

    return X, df_kept


def get_feature_cols(df: pd.DataFrame) -> list[str]:
    exclude = set(LEVELS) | {"rel_path", "file_exists", "file_readable", "group_id"}
    for col in df.columns:
        cl = col.lower()
        if cl in {"id", "image_id", "individu_id", "indiv_id", "split", "fold"} or cl.endswith("_id"):
            exclude.add(col)
    return [c for c in df.columns if c not in exclude and pd.api.types.is_numeric_dtype(df[c])]


def audit_level_groups(df: pd.DataFrame, level: str, group_col: str) -> dict[str, int]:
    """Compte le nombre de groupes distincts par classe connue à un niveau donné."""
    if group_col not in df.columns:
        return {}
    sub = df[df[level].apply(is_known_label)].copy()
    sub["_lbl"] = sub[level].astype(str).str.strip()
    sub["_grp"] = sub[group_col].fillna("unknown_group").astype(str).str.strip()
    counts = sub.groupby("_lbl")["_grp"].nunique().sort_values(ascending=False)
    return {str(k): int(v) for k, v in counts.items()}


def oof_scores_group_kfold(
    X: np.ndarray,
    df: pd.DataFrame,
    level: str,
    group_col: str,
    n_splits: int = 5,
    c_val: float = 1.0,
    max_iter: int = 1000,
) -> tuple[list[str], np.ndarray]:
    """
    Calcule des log-probabilités hors-fold (out-of-fold) avec StandardScaler + LogisticRegression
    en GroupKFold (sans fuite de groupe) et en excluant 'Inconnu' à l'entraînement.
    """
    t0 = time.time()
    y_series = df[level].fillna("Inconnu").astype(str).str.strip()
    y_all = np.asarray(y_series.to_numpy(), dtype=str)
    known_mask = np.array([is_known_label(v) for v in y_all], dtype=bool)
    known_classes = np.unique(y_all[known_mask])

    if len(known_classes) < 2:
        raise ValueError(f"Moins de 2 classes connues pour '{level}' : {known_classes}")

    classes_list = [str(c) for c in known_classes]
    scores_all = np.full((len(df), len(classes_list)), -1e9, dtype=np.float64)

    groups = df[group_col].fillna("unknown_group").astype(str).to_numpy() if group_col in df.columns else None
    unique_groups = np.unique(groups[known_mask]) if groups is not None else np.array([])

    if groups is not None and len(unique_groups) >= 2:
        splits = min(n_splits, len(unique_groups))
        gkf = GroupKFold(n_splits=splits)
        split_iter = gkf.split(X, y_all, groups=groups)
    else:
        gss = GroupShuffleSplit(n_splits=n_splits, test_size=0.2, random_state=42)
        dummy_groups = groups if groups is not None else np.arange(len(df))
        split_iter = gss.split(X, y_all, groups=dummy_groups)

    for tr_idx, va_idx in split_iter:
        tr_known = tr_idx[known_mask[tr_idx]]
        if len(np.unique(y_all[tr_known])) < 2 or len(va_idx) == 0:
            continue

        scaler = StandardScaler()
        X_tr = scaler.fit_transform(X[tr_known])
        X_va = scaler.transform(X[va_idx])

        clf = LogisticRegression(max_iter=max_iter, C=c_val)
        clf.fit(X_tr, y_all[tr_known])

        va_probs = clf.predict_proba(X_va)
        va_log_probs = np.log(np.clip(va_probs, 1e-12, 1.0))

        for col_i, cls_label in enumerate(clf.classes_):
            cls_str = str(cls_label)
            if cls_str in classes_list:
                target_idx = classes_list.index(cls_str)
                scores_all[va_idx, target_idx] = va_log_probs[:, col_i]

    missing_rows = np.all(scores_all <= -1e8, axis=1)
    if np.any(missing_rows) and np.any(known_mask):
        scaler = StandardScaler()
        X_k = scaler.fit_transform(X[known_mask])
        clf_full = LogisticRegression(max_iter=max_iter, C=c_val)
        clf_full.fit(X_k, y_all[known_mask])
        full_log_probs = np.log(np.clip(clf_full.predict_proba(scaler.transform(X[missing_rows])), 1e-12, 1.0))
        scores_all[missing_rows] = -1e9
        for col_i, cls_label in enumerate(clf_full.classes_):
            cls_str = str(cls_label)
            if cls_str in classes_list:
                scores_all[missing_rows, classes_list.index(cls_str)] = full_log_probs[:, col_i]

    print(
        f"[DONE] niveau='{level}' | {len(classes_list)} classes connues | {time.time() - t0:.1f}s",
        flush=True,
    )
    return classes_list, scores_all


def aggregate_by_group(
    df: pd.DataFrame,
    classes_list: list[str],
    scores_all: np.ndarray,
    group_col: str,
) -> np.ndarray:
    """Agrège les log-probabilités par groupe (moyenne par group_id)."""
    if group_col not in df.columns:
        return scores_all
    tmp = pd.DataFrame(scores_all, columns=classes_list)
    tmp["_grp"] = df[group_col].fillna("unknown_group").astype(str).to_numpy()
    grp_means = tmp.groupby("_grp")[classes_list].transform("mean")
    return grp_means.to_numpy()


def descend_row_hard(
    row_idx: int,
    classes_by_lvl: dict[str, list[str]],
    scores_by_lvl: dict[str, np.ndarray],
    temp: float,
) -> tuple[dict[str, str | None], dict[str, dict[str, float] | None]]:
    """Descente hiérarchique stricte par choix maximal (argmax) à chaque niveau."""
    preds: dict[str, str | None] = {lvl: None for lvl in LEVELS}
    probs_out: dict[str, dict[str, float] | None] = {lvl: None for lvl in LEVELS}
    parent_key = "ROOT"

    for lvl in LEVELS:
        allowed = SCHEMA_CHILDREN.get((parent_key, lvl), [])
        if not allowed:
            break

        classes_list = classes_by_lvl[lvl]
        row_scores = scores_by_lvl[lvl][row_idx]
        valid_indices = [
            idx for idx, c in enumerate(classes_list) if c in allowed and is_known_label(c)
        ]
        if not valid_indices:
            break

        sub_scores = np.array([row_scores[idx] for idx in valid_indices], dtype=float)
        sub_classes = [classes_list[idx] for idx in valid_indices]
        sub_probs = softmax(sub_scores, temp=temp)

        best_pos = int(np.argmax(sub_probs))
        chosen = sub_classes[best_pos]

        preds[lvl] = chosen
        probs_out[lvl] = dict(zip(sub_classes, np.round(sub_probs, 4)))
        parent_key = f"{lvl}:{chosen}"

    return preds, probs_out


def descend_row_soft(
    row_idx: int,
    classes_by_lvl: dict[str, list[str]],
    scores_by_lvl: dict[str, np.ndarray],
    temp: float,
) -> tuple[dict[str, str | None], dict[str, dict[str, float] | None]]:
    """
    Descente hiérarchique douce : pondère la probabilité conditionnelle de chaque nœud
    par la probabilité marginale de son parent dans l'arbre taxonomique.
    """
    preds: dict[str, str | None] = {lvl: None for lvl in LEVELS}
    probs_out: dict[str, dict[str, float] | None] = {lvl: None for lvl in LEVELS}
    node_masses: dict[str, float] = {"ROOT": 1.0}

    for lvl in LEVELS:
        candidate_mass: dict[str, float] = {}

        for parent_key, p_mass in list(node_masses.items()):
            if p_mass <= 0.0:
                continue
            allowed = SCHEMA_CHILDREN.get((parent_key, lvl), [])
            if not allowed:
                continue

            classes_list = classes_by_lvl[lvl]
            row_scores = scores_by_lvl[lvl][row_idx]
            valid_indices = [
                idx for idx, c in enumerate(classes_list) if c in allowed and is_known_label(c)
            ]
            if not valid_indices:
                continue

            sub_scores = np.array([row_scores[idx] for idx in valid_indices], dtype=float)
            sub_classes = [classes_list[idx] for idx in valid_indices]
            cond_probs = softmax(sub_scores, temp=temp)

            for c_name, c_prob in zip(sub_classes, cond_probs):
                mass = float(p_mass * c_prob)
                candidate_mass[c_name] = candidate_mass.get(c_name, 0.0) + mass

        if not candidate_mass:
            break

        total_mass = sum(candidate_mass.values())
        norm_probs = {
            k: round(v / total_mass, 4) if total_mass > 0 else 0.0
            for k, v in candidate_mass.items()
        }
        best_child = max(candidate_mass.items(), key=lambda kv: kv[1])[0]
        preds[lvl] = best_child
        probs_out[lvl] = norm_probs

        next_masses: dict[str, float] = {}
        for c_name, mass in candidate_mass.items():
            if mass > 0.0:
                next_masses[f"{lvl}:{c_name}"] = mass
        node_masses = next_masses

    return preds, probs_out


def majority_vote(values: list[str]) -> str:
    counts = Counter(values)
    return sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]


def extract_group_predictions(
    df: pd.DataFrame,
    preds_by_lvl: dict[str, list[str | None]],
    level: str,
    group_col: str,
) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Retourne (groupes_évalués, y_true_groupe, y_pred_groupe)."""
    if group_col not in df.columns:
        return [], np.array([]), np.array([])

    grp_series = df[group_col].fillna("unknown_group").astype(str).str.strip()
    groups_true: dict[str, str] = {}
    groups_preds: dict[str, list[str]] = {}

    for i in range(len(df)):
        t_val = df.loc[i, level]
        p_val = preds_by_lvl[level][i]
        if not is_known_label(t_val) or p_val is None:
            continue
        g = grp_series.iloc[i]
        t_str = str(t_val).strip()
        if g in groups_true and groups_true[g] != t_str:
            groups_true.pop(g, None)
            groups_preds.pop(g, None)
            continue
        if g not in groups_true:
            groups_true[g] = t_str
        groups_preds.setdefault(g, []).append(str(p_val))

    eval_groups = sorted([g for g in groups_true if groups_preds.get(g)])
    if not eval_groups:
        return [], np.array([]), np.array([])

    y_true_g = np.array([groups_true[g] for g in eval_groups], dtype=str)
    y_pred_g = np.array([majority_vote(groups_preds[g]) for g in eval_groups], dtype=str)
    return eval_groups, y_true_g, y_pred_g


def compute_metrics_subset(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    allowed_classes: set[str] | None = None,
) -> tuple[int, float | None, float | None, list[str], np.ndarray]:
    """Calcule (n_samples, acc, f1_macro, labels, confusion_mat) optionnellement filtré sur allowed_classes."""
    if len(y_true) == 0:
        return 0, None, None, [], np.zeros((0, 0), dtype=int)

    if allowed_classes is not None:
        mask = np.array([str(v) in allowed_classes for v in y_true], dtype=bool)
        y_t = y_true[mask]
        y_p = y_pred[mask]
    else:
        y_t = y_true
        y_p = y_pred

    if len(y_t) == 0:
        return 0, None, None, [], np.zeros((0, 0), dtype=int)

    acc = float(accuracy_score(y_t, y_p))
    f1 = float(f1_score(y_t, y_p, average="macro", zero_division=0))
    labels = sorted(list(set(np.unique(y_t)) | set(np.unique(y_p))))
    cm = confusion_matrix(y_t, y_p, labels=labels)
    return int(len(y_t)), round(acc, 4), round(f1, 4), labels, cm


def generate_visual_results(
    plots_dir: Path,
    summary: dict[str, dict],
    group_eval_cache: dict[str, dict],
) -> None:
    """Génère les visualisations clés pour illustrer l'impact des classes >= 2 individus et les matrices de confusion."""
    plots_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams["figure.dpi"] = 140

    # 1. Comparaison Macro-F1 (groupe) : toutes classes connues vs classes >= 2 individus
    lvls_present = [lvl for lvl in LEVELS if summary.get(lvl, {}).get("grp_f1_macro") is not None]
    if lvls_present:
        f1_all = [summary[lvl]["grp_f1_macro"] for lvl in lvls_present]
        f1_ge2 = [
            summary[lvl]["grp_f1_ge2_indiv"]
            if summary[lvl].get("grp_f1_ge2_indiv") is not None
            else np.nan
            for lvl in lvls_present
        ]

        x = np.arange(len(lvls_present))
        width = 0.36
        fig, ax = plt.subplots(figsize=(8.5, 4.5))
        bars1 = ax.bar(x - width / 2, f1_all, width, label="Toutes classes connues (≥1 ind.)", color="#64748b")
        bars2 = ax.bar(x + width / 2, f1_ge2, width, label="Classes avec ≥2 individus", color="#0ea5e9")

        ax.set_ylabel("Macro-F1 (niveau individu / groupe)")
        ax.set_title("Impact de l'exclusion des taxons à 1 seul individu sur le Macro-F1")
        ax.set_xticks(x)
        ax.set_xticklabels(lvls_present)
        ax.set_ylim(0, 1.05)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.legend()

        for b in bars1:
            h = b.get_height()
            if not np.isnan(h):
                ax.text(b.get_x() + b.get_width() / 2, h + 0.02, f"{h:.2f}", ha="center", va="bottom", fontsize=8)
        for b in bars2:
            h = b.get_height()
            if not np.isnan(h):
                ax.text(b.get_x() + b.get_width() / 2, h + 0.02, f"{h:.2f}", ha="center", va="bottom", fontsize=8)

        fig.tight_layout()
        fig.savefig(plots_dir / "01_f1_tous_vs_ge2_individus.png")
        plt.close(fig)

    # 2. Effectifs d'individus par taxon (avec seuil à 2 individus)
    fig, axes = plt.subplots(1, len(LEVELS), figsize=(4.2 * len(LEVELS), 4.5), sharey=False)
    if len(LEVELS) == 1:
        axes = [axes]
    for ax, lvl in zip(axes, LEVELS):
        g_counts = summary.get(lvl, {}).get("groups_per_taxon", {})
        if not g_counts:
            ax.set_title(f"{lvl} (vide)")
            ax.axis("off")
            continue
        taxa = list(g_counts.keys())[::-1]
        vals = [g_counts[t] for t in taxa]
        colors = ["#10b981" if v >= 2 else "#ef4444" for v in vals]

        ax.barh(taxa, vals, color=colors)
        ax.axvline(2, color="#111827", linestyle="--", linewidth=1.2, label="Seuil ≥2 ind.")
        ax.set_title(f"{lvl}")
        ax.set_xlabel("Nb individus")
        ax.tick_params(axis="y", labelsize=8)
        ax.grid(axis="x", linestyle="--", alpha=0.35)
        if lvl == LEVELS[0]:
            ax.legend(loc="lower right", fontsize=8)

    fig.suptitle("Nombre d'individus par taxon (rouge = 1 individu, vert = ≥2 individus)", y=1.02)
    fig.tight_layout()
    fig.savefig(plots_dir / "02_effectifs_individus_par_taxon.png", bbox_inches="tight")
    plt.close(fig)

    # 3. Matrices de confusion au niveau groupe (par niveau taxonomique)
    valid_cm_lvls = [
        lvl for lvl in LEVELS if group_eval_cache.get(lvl, {}).get("cm_all") is not None
        and len(group_eval_cache[lvl]["labels_all"]) > 0
    ]
    if valid_cm_lvls:
        cols_grid = min(3, len(valid_cm_lvls))
        rows_grid = int(np.ceil(len(valid_cm_lvls) / cols_grid))
        fig, axes = plt.subplots(rows_grid, cols_grid, figsize=(5.2 * cols_grid, 4.6 * rows_grid))
        axes_arr = np.atleast_1d(axes).ravel()

        for idx_ax, ax in enumerate(axes_arr):
            if idx_ax >= len(valid_cm_lvls):
                ax.axis("off")
                continue
            lvl = valid_cm_lvls[idx_ax]
            cm = group_eval_cache[lvl]["cm_all"]
            labels = group_eval_cache[lvl]["labels_all"]

            im = ax.imshow(cm, cmap="Blues", aspect="auto")
            ax.set_title(f"Matrice confusion (groupe) — {lvl}")
            ax.set_xticks(np.arange(len(labels)))
            ax.set_yticks(np.arange(len(labels)))
            ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
            ax.set_yticklabels(labels, fontsize=8)
            ax.set_xlabel("Prédit")
            ax.set_ylabel("Vrai")

            thresh = cm.max() / 2.0 if cm.size > 0 and cm.max() > 0 else 0.5
            for r in range(cm.shape[0]):
                for c in range(cm.shape[1]):
                    val = int(cm[r, c])
                    ax.text(
                        c,
                        r,
                        str(val),
                        ha="center",
                        va="center",
                        color="white" if val > thresh else "black",
                        fontsize=8,
                    )
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

        fig.tight_layout()
        fig.savefig(plots_dir / "03_matrices_confusion_groupes.png", bbox_inches="tight")
        plt.close(fig)

    print(f"[VISUELS] Graphiques enregistrés dans {plots_dir}", flush=True)


def main():
    parser = argparse.ArgumentParser(
        description="Descente taxonomique stricte sans Inconnu + analyse >=2 individus + matrices de confusion"
    )
    parser.add_argument(
        "--input",
        default="data/processed/df_kept_resnet50d.csv",
        help="CSV d'entrée (défaut: data/processed/df_kept_resnet50d.csv)",
    )
    parser.add_argument(
        "--embeddings",
        default="data/processed/X_resnet50d.npy",
        help="Fichier .npy des embeddings (chargé automatiquement s'il existe)",
    )
    parser.add_argument("--images-root", default="data/raw", help="Racine images si extraction nécessaire")
    parser.add_argument("--model", default="resnet50d", help="Nom modèle timm si extraction nécessaire")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--group-col", default="group_id", help="Colonne de regroupement (défaut: group_id)")
    parser.add_argument("--splits", type=int, default=5, help="Nombre de splits GroupKFold")
    parser.add_argument("--c-val", type=float, default=1.0, help="Régularisation C de LogisticRegression")
    parser.add_argument("--max-iter", type=int, default=1000, help="Nombre max d'itérations LogisticRegression")
    parser.add_argument("--temp", type=float, default=1.0, help="Température du softmax")
    parser.add_argument(
        "--agg-group",
        action="store_true",
        help="Agrège les scores par group_col avant la descente taxonomique",
    )
    parser.add_argument(
        "--soft-descent",
        action="store_true",
        help="Utilise une descente douce pondérée par la masse de probabilité du parent",
    )
    parser.add_argument("--output-csv", default="reports/taxonomie_micro_preds.csv")
    parser.add_argument("--output-json", default="reports/taxonomie_micro_summary.json")
    parser.add_argument("--confusion-json", default="reports/taxonomie_micro_confusion.json")
    parser.add_argument("--plots-dir", default="reports/taxonomie_visuels")
    parser.add_argument("--no-plots", action="store_true", help="Désactive la génération des graphiques")
    parser.add_argument(
        "--reuse-saved",
        action="store_true",
        help="Recharge directement output-csv et output-json s'ils existent sans recalculer",
    )
    args = parser.parse_args()

    out_csv = Path(args.output_csv)
    out_json = Path(args.output_json)
    cm_json = Path(args.confusion_json)
    plots_dir = Path(args.plots_dir)

    if args.reuse_saved and out_csv.exists() and out_json.exists():
        print(f"[CACHE] Rechargement depuis {out_csv} et {out_json}", flush=True)
        print(out_json.read_text(encoding="utf-8"))
        return

    df = pd.read_csv(Path(args.input), low_memory=False)
    missing_lvls = [c for c in LEVELS if c not in df.columns]
    if missing_lvls:
        raise ValueError(f"Colonnes manquantes : {missing_lvls}. Disponibles : {list(df.columns)}")

    emb_path = Path(args.embeddings) if args.embeddings else None
    if emb_path is not None and emb_path.exists():
        X, df = load_or_extract_embeddings(
            df=df,
            embeddings_path=emb_path,
            images_root=Path(args.images_root),
            model_name=args.model,
            batch_size=args.batch_size,
        )
    else:
        num_cols = get_feature_cols(df)
        if len(num_cols) >= 64:
            print(f"[INFO] Utilisation de {len(num_cols)} colonnes numériques du CSV comme features.", flush=True)
            X = df[num_cols].fillna(0.0).to_numpy()
        else:
            X, df = load_or_extract_embeddings(
                df=df,
                embeddings_path=emb_path,
                images_root=Path(args.images_root),
                model_name=args.model,
                batch_size=args.batch_size,
            )

    # Exclusion stricte de toute donnée 'macro' (et 'autre') avant entraînement et descente
    X, df = filter_micro_only(X, df)

    classes_by_lvl: dict[str, list[str]] = {}
    scores_by_lvl: dict[str, np.ndarray] = {}
    group_counts_by_lvl: dict[str, dict[str, int]] = {}

    for lvl in LEVELS:
        group_counts_by_lvl[lvl] = audit_level_groups(df, lvl, args.group_col)
        cls_list, sc_mat = oof_scores_group_kfold(
            X=X,
            df=df,
            level=lvl,
            group_col=args.group_col,
            n_splits=args.splits,
            c_val=args.c_val,
            max_iter=args.max_iter,
        )
        if args.agg_group:
            sc_mat = aggregate_by_group(df, cls_list, sc_mat, args.group_col)
        classes_by_lvl[lvl] = cls_list
        scores_by_lvl[lvl] = sc_mat

    n_rows = len(df)
    preds_by_lvl: dict[str, list[str | None]] = {lvl: [None] * n_rows for lvl in LEVELS}
    probs_by_lvl: dict[str, list[dict[str, float] | None]] = {lvl: [None] * n_rows for lvl in LEVELS}

    descend_fn = descend_row_soft if args.soft_descent else descend_row_hard
    for i in range(n_rows):
        row_preds, row_probs = descend_fn(i, classes_by_lvl, scores_by_lvl, args.temp)
        for lvl in LEVELS:
            preds_by_lvl[lvl][i] = row_preds[lvl]
            probs_by_lvl[lvl][i] = row_probs[lvl]

    mode_str = f"agg_group={args.agg_group}, soft_descent={args.soft_descent}"
    summary: dict[str, dict] = {}
    confusion_dump: dict[str, dict] = {}
    group_eval_cache: dict[str, dict] = {}

    print(
        f"\nÉvaluation MICRO sur {n_rows} lignes (GroupKFold sur '{args.group_col}', sans 'Inconnu' | {mode_str}) :\n"
    )
    print(
        f"{'Niveau':10s} | {'n_grp':>5s} | {'grp_f1(all)':>11s} | {'n_ge2':>5s} | {'grp_f1(>=2)':>11s} | {'img_f1(>=2)':>11s}"
    )
    print("-" * 74)

    for lvl in LEVELS:
        g_counts = group_counts_by_lvl.get(lvl, {})
        ge2_classes = {k for k, v in g_counts.items() if v >= 2}
        singleton_taxa = [k for k, v in g_counts.items() if v == 1]

        # Niveau IMAGE
        eval_img = [
            (str(df.loc[i, lvl]).strip(), str(preds_by_lvl[lvl][i]).strip())
            for i in range(n_rows)
            if preds_by_lvl[lvl][i] is not None and is_known_label(df.loc[i, lvl])
        ]
        y_true_img = np.array([r[0] for r in eval_img], dtype=str) if eval_img else np.array([])
        y_pred_img = np.array([r[1] for r in eval_img], dtype=str) if eval_img else np.array([])

        n_img_all, img_acc_all, img_f1_all, labels_img_all, cm_img_all = compute_metrics_subset(
            y_true_img, y_pred_img, allowed_classes=None
        )
        n_img_ge2, img_acc_ge2, img_f1_ge2, _, _ = compute_metrics_subset(
            y_true_img, y_pred_img, allowed_classes=ge2_classes
        )

        # Niveau GROUPE
        _, y_true_grp, y_pred_grp = extract_group_predictions(df, preds_by_lvl, lvl, args.group_col)
        n_grp_all, grp_acc_all, grp_f1_all, labels_grp_all, cm_grp_all = compute_metrics_subset(
            y_true_grp, y_pred_grp, allowed_classes=None
        )
        n_grp_ge2, grp_acc_ge2, grp_f1_ge2, labels_grp_ge2, cm_grp_ge2 = compute_metrics_subset(
            y_true_grp, y_pred_grp, allowed_classes=ge2_classes
        )

        print(
            f"{lvl:10s} | {n_grp_all:5d} | "
            f"{(f'{grp_f1_all:.3f}' if grp_f1_all is not None else 'N/A'):>11s} | "
            f"{n_grp_ge2:5d} | "
            f"{(f'{grp_f1_ge2:.3f}' if grp_f1_ge2 is not None else 'N/A'):>11s} | "
            f"{(f'{img_f1_ge2:.3f}' if img_f1_ge2 is not None else 'N/A'):>11s}"
        )
        if singleton_taxa:
            print(f"           [INFO] Taxons à 1 groupe en '{lvl}' (exclus du score >=2) : {singleton_taxa}", flush=True)

        if len(labels_grp_all) > 0:
            print(f"           [CM GROUPE {lvl}] labels={labels_grp_all}")
            print(cm_grp_all)

        summary[lvl] = {
            "n_img_all": n_img_all,
            "img_acc_all": img_acc_all,
            "img_f1_macro_all": img_f1_all,
            "n_img_ge2_indiv": n_img_ge2,
            "img_acc_ge2_indiv": img_acc_ge2,
            "img_f1_ge2_indiv": img_f1_ge2,
            "n_groups_all": n_grp_all,
            "grp_acc_all": grp_acc_all,
            "grp_f1_macro": grp_f1_all,
            "n_groups_ge2_indiv": n_grp_ge2,
            "grp_acc_ge2_indiv": grp_acc_ge2,
            "grp_f1_ge2_indiv": grp_f1_ge2,
            "classes_ge2_indiv": sorted(list(ge2_classes)),
            "groups_per_taxon": g_counts,
            "singleton_taxa": singleton_taxa,
        }

        confusion_dump[lvl] = {
            "group_all": {"labels": labels_grp_all, "matrix": cm_grp_all.tolist()},
            "group_ge2_indiv": {"labels": labels_grp_ge2, "matrix": cm_grp_ge2.tolist()},
            "image_all": {"labels": labels_img_all, "matrix": cm_img_all.tolist()},
        }
        group_eval_cache[lvl] = {
            "labels_all": labels_grp_all,
            "cm_all": cm_grp_all,
        }

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    cm_json.parent.mkdir(parents=True, exist_ok=True)

    rows_out = []
    for i in range(n_rows):
        row_dict = {"index": i}
        if args.group_col in df.columns:
            row_dict[args.group_col] = df.loc[i, args.group_col]
        for lvl in LEVELS:
            true_val = df.loc[i, lvl]
            row_dict[f"true_{lvl}"] = str(true_val).strip() if is_known_label(true_val) else "Inconnu"
            row_dict[f"pred_{lvl}"] = preds_by_lvl[lvl][i]
            chosen_p = preds_by_lvl[lvl][i]
            row_dict[f"prob_{lvl}"] = (
                probs_by_lvl[lvl][i][chosen_p] if chosen_p is not None and probs_by_lvl[lvl][i] else None
            )
        rows_out.append(row_dict)

    pd.DataFrame(rows_out).to_csv(out_csv, index=False)
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    cm_json.write_text(json.dumps(confusion_dump, indent=2, ensure_ascii=False), encoding="utf-8")

    if not args.no_plots:
        generate_visual_results(plots_dir=plots_dir, summary=summary, group_eval_cache=group_eval_cache)

    print(
        f"\n[SAUVEGARDÉ] Prédictions -> {out_csv} | Résumé -> {out_json} | Matrices -> {cm_json}",
        flush=True,
    )


if __name__ == "__main__":
    main()