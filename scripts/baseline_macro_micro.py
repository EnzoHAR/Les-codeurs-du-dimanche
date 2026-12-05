import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
import timm
import torch

try:
    from codecarbon import EmissionsTracker, OfflineEmissionsTracker
except ImportError:
    EmissionsTracker = None
    OfflineEmissionsTracker = None


def create_tracker(reports_dir: Path):
    if OfflineEmissionsTracker is not None:
        return OfflineEmissionsTracker(
            project_name="iapau_nacre_macro_micro",
            output_dir=str(reports_dir),
            output_file="emissions.csv",
            country_iso_code="FRA",
            log_level="error",
        )
    if EmissionsTracker is not None:
        return EmissionsTracker(
            project_name="iapau_nacre_macro_micro",
            output_dir=str(reports_dir),
            output_file="emissions.csv",
            log_level="error",
        )
    return None


def detect_modality_series(df: pd.DataFrame) -> pd.Series:
    for col in df.columns:
        if "modalit" in col.lower() or "modality" in col.lower():
            return df[col].astype(str).str.strip().str.lower()

    for col in df.columns:
        vals = set(df[col].dropna().astype(str).str.strip().str.lower().unique())
        if vals & {"micro", "macro"}:
            return df[col].astype(str).str.strip().str.lower()

    if "rel_path" in df.columns:
        paths = df["rel_path"].astype(str).str.lower()
        mod = np.where(
            paths.str.contains("macro"),
            "macro",
            np.where(paths.str.contains("micro"), "micro", "autre"),
        )
        return pd.Series(mod, index=df.index)

    raise ValueError("Impossible de détecter la modalité (micro/macro) dans le DataFrame.")


def extract_embeddings(
    df: pd.DataFrame,
    images_root: Path,
    model_name: str = "resnet50d",
    batch_size: int = 16,
    log_every: int = 50,
) -> tuple[np.ndarray, pd.DataFrame]:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[INFO] Device : {device} | Modèle : {model_name} | Images : {len(df)}", flush=True)

    model = timm.create_model(model_name, pretrained=True, num_classes=0).to(device)
    model.eval()

    cfg = timm.data.resolve_model_data_config(model)
    transform = timm.data.create_transform(**cfg, is_training=False)

    feats: list[np.ndarray] = []
    batch_tensors: list[torch.Tensor] = []
    kept_indices: list[int] = []

    with torch.no_grad():
        for idx, rel in enumerate(df["rel_path"]):
            p = images_root / rel
            try:
                with Image.open(p) as im:
                    tensor = transform(im.convert("RGB"))
                batch_tensors.append(tensor)
                kept_indices.append(idx)
            except Exception as e:
                print(f"[SKIP] {rel} -> {type(e).__name__}: {e}", flush=True)

            if len(batch_tensors) == batch_size:
                x = torch.stack(batch_tensors).to(device)
                feats.append(model(x).cpu().numpy())
                batch_tensors = []

            if log_every > 0 and ((idx + 1) % log_every == 0 or (idx + 1) == len(df)):
                print(
                    f"[EMBED] {idx + 1}/{len(df)} images parcourues (gardées : {len(kept_indices)})",
                    flush=True,
                )

        if batch_tensors:
            x = torch.stack(batch_tensors).to(device)
            feats.append(model(x).cpu().numpy())

    X = np.vstack(feats) if feats else np.empty((0, 0), dtype=np.float32)
    df_kept = df.iloc[kept_indices].copy().reset_index(drop=True)
    return X, df_kept


def evaluate_subset(
    X: np.ndarray,
    df: pd.DataFrame,
    label_name: str,
    target_col: str = "classe",
    group_col: str = "group_id",
    n_splits: int = 5,
) -> dict | None:
    if len(X) == 0 or len(df) == 0:
        print(f"[{label_name}] Aucune donnée disponible.", flush=True)
        return None

    y = df[target_col].to_numpy()
    groups = df[group_col].to_numpy()
    unique_groups = np.unique(groups)
    unique_classes = np.unique(y)

    if len(unique_classes) < 2:
        print(f"[{label_name}] Moins de 2 classes ({unique_classes}) : évaluation impossible.", flush=True)
        return None

    splits = min(n_splits, len(unique_groups))
    if splits < 2:
        print(f"[{label_name}] Pas assez de groupes ({len(unique_groups)}) pour GroupKFold.", flush=True)
        return None

    gkf = GroupKFold(n_splits=splits)

    img_f1: list[float] = []
    img_bacc: list[float] = []
    oof_probs = np.zeros((len(df), len(unique_classes)), dtype=np.float64)
    oof_mask = np.zeros(len(df), dtype=bool)
    classes_sorted: np.ndarray | None = None

    for fold_idx, (tr_idx, va_idx) in enumerate(gkf.split(X, y, groups=groups)):
        if len(np.unique(y[tr_idx])) < 2:
            print(f"[{label_name} | SKIP FOLD {fold_idx}] Moins de 2 classes dans le train.", flush=True)
            continue

        scaler = StandardScaler()
        X_tr = scaler.fit_transform(X[tr_idx])
        X_va = scaler.transform(X[va_idx])

        clf = LogisticRegression(max_iter=1000, C=1.0)
        clf.fit(X_tr, y[tr_idx])

        if classes_sorted is None:
            classes_sorted = clf.classes_

        fold_probs = clf.predict_proba(X_va)
        aligned_probs = np.zeros((len(va_idx), len(classes_sorted)), dtype=np.float64)
        for col_i, cls_label in enumerate(clf.classes_):
            target_col_idx = int(np.where(classes_sorted == cls_label)[0][0])
            aligned_probs[:, target_col_idx] = fold_probs[:, col_i]

        oof_probs[va_idx] = aligned_probs
        oof_mask[va_idx] = True

        preds_va = classes_sorted[aligned_probs.argmax(axis=1)]
        img_f1.append(f1_score(y[va_idx], preds_va, average="macro", zero_division=0))
        img_bacc.append(balanced_accuracy_score(y[va_idx], preds_va))

    if not img_f1 or classes_sorted is None:
        print(f"[{label_name}] Aucun fold valide.", flush=True)
        return None

    mean_img_f1 = float(np.mean(img_f1))
    std_img_f1 = float(np.std(img_f1))
    mean_img_bacc = float(np.mean(img_bacc))

    valid_oof_df = pd.DataFrame(oof_probs[oof_mask], columns=list(classes_sorted))
    valid_oof_df[group_col] = groups[oof_mask]
    valid_oof_df["_y_true"] = y[oof_mask]

    grp_agg = valid_oof_df.groupby(group_col, as_index=False)[list(classes_sorted)].mean()
    grp_true = valid_oof_df.groupby(group_col, as_index=False)["_y_true"].first()
    grp_merged = grp_agg.merge(grp_true, on=group_col)

    grp_pred_idx = grp_merged[list(classes_sorted)].to_numpy().argmax(axis=1)
    grp_pred_labels = np.array([classes_sorted[i] for i in grp_pred_idx])
    grp_y_true = grp_merged["_y_true"].to_numpy()

    g_f1 = float(f1_score(grp_y_true, grp_pred_labels, average="macro", zero_division=0))
    g_bacc = float(balanced_accuracy_score(grp_y_true, grp_pred_labels))

    print(f"\n--- {label_name} ({len(df)} images, {len(grp_merged)} groupes, {len(img_f1)}/{splits} folds) ---", flush=True)
    print(f"  IMAGE  | Macro-F1 : {mean_img_f1:.4f} (+/- {std_img_f1:.4f}) | Balanced Acc : {mean_img_bacc:.4f}", flush=True)
    print(f"  GROUPE | Macro-F1 : {g_f1:.4f} | Balanced Acc : {g_bacc:.4f}", flush=True)

    return {
        "modalite": label_name,
        "n_images": len(df),
        "n_groupes": len(grp_merged),
        "img_f1": mean_img_f1,
        "img_bacc": mean_img_bacc,
        "grp_f1": g_f1,
        "grp_bacc": g_bacc,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Évaluation séparée MICRO vs MACRO sur embeddings timm")
    parser.add_argument("--csv", type=Path, default=Path("/workspace/data/processed/train_clean.csv"))
    parser.add_argument("--images-root", type=Path, default=Path("/workspace/data/raw"))
    parser.add_argument("--emb-dir", type=Path, default=Path("/workspace/data/processed"))
    parser.add_argument("--model", type=str, default="resnet50d")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--splits", type=int, default=5)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument(
        "--reuse-saved",
        action="store_true",
        help="Réutilise X_<model>.npy et df_kept_<model>.csv s'ils existent déjà",
    )
    args = parser.parse_args()

    reports_dir = Path("/workspace/reports")
    reports_dir.mkdir(parents=True, exist_ok=True)
    tracker = create_tracker(reports_dir)
    if tracker is not None:
        tracker.start()

    try:
        emb_path = args.emb_dir / f"X_{args.model}.npy"
        meta_path = args.emb_dir / f"df_kept_{args.model}.csv"

        if args.reuse_saved and args.limit == 0 and emb_path.exists() and meta_path.exists():
            print(f"[CACHE] Chargement des embeddings existants depuis {emb_path}", flush=True)
            X = np.load(emb_path)
            df_kept = pd.read_csv(meta_path, low_memory=False)
        else:
            df = pd.read_csv(args.csv, low_memory=False)
            if "file_exists" in df.columns and "file_readable" in df.columns:
                df = df[df["file_exists"] & df["file_readable"]].copy().reset_index(drop=True)
            if args.limit > 0:
                df = df.iloc[: args.limit].copy().reset_index(drop=True)

            X, df_kept = extract_embeddings(
                df=df,
                images_root=args.images_root,
                model_name=args.model,
                batch_size=args.batch_size,
                log_every=args.log_every,
            )

            if len(X) > 0 and args.limit == 0:
                args.emb_dir.mkdir(parents=True, exist_ok=True)
                np.save(emb_path, X)
                df_kept.to_csv(meta_path, index=False)
                print(f"[SAVE] Embeddings sauvegardés : {emb_path}", flush=True)

        mod_series = detect_modality_series(df_kept)
        summaries: list[dict] = []

        for mod in ["micro", "macro"]:
            mask = (mod_series == mod).to_numpy()
            res = evaluate_subset(
                X=X[mask],
                df=df_kept.loc[mask].reset_index(drop=True),
                label_name=mod.upper(),
                target_col="classe",
                group_col="group_id",
                n_splits=args.splits,
            )
            if res is not None:
                summaries.append(res)

        if len(summaries) == 2:
            m_micro, m_macro = summaries[0], summaries[1]
            print("\n=== COMPARATIF MICRO VS MACRO (CIBLE : classe) ===", flush=True)
            print(
                f"GROUPE Macro-F1 : MICRO = {m_micro['grp_f1']:.4f} | MACRO = {m_macro['grp_f1']:.4f}",
                flush=True,
            )
            print(
                f"IMAGE  Macro-F1 : MICRO = {m_micro['img_f1']:.4f} | MACRO = {m_macro['img_f1']:.4f}",
                flush=True,
            )
    finally:
        if tracker is not None:
            emissions = tracker.stop()
            print(f"[CODECARBON] Émissions estimées : {emissions} kg CO2eq", flush=True)


if __name__ == "__main__":
    main()