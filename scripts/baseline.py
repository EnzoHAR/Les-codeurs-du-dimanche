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
            project_name="iapau_nacre_baseline",
            output_dir=str(reports_dir),
            output_file="emissions.csv",
            country_iso_code="FRA",
            log_level="error",
        )
    if EmissionsTracker is not None:
        return EmissionsTracker(
            project_name="iapau_nacre_baseline",
            output_dir=str(reports_dir),
            output_file="emissions.csv",
            log_level="error",
        )
    return None


def extract_embeddings(
    df: pd.DataFrame,
    images_root: Path,
    model_name: str = "resnet50d",
    batch_size: int = 16,
    log_every: int = 50,
) -> tuple[np.ndarray, pd.DataFrame]:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[INFO] Device utilisé : {device} | Modèle : {model_name} | Images : {len(df)}", flush=True)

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
                    f"[EMBED] {idx + 1}/{len(df)} images parcourues (valides gardées : {len(kept_indices)})",
                    flush=True,
                )

        if batch_tensors:
            x = torch.stack(batch_tensors).to(device)
            feats.append(model(x).cpu().numpy())

    X = np.vstack(feats) if feats else np.empty((0, 0), dtype=np.float32)
    df_kept = df.iloc[kept_indices].copy().reset_index(drop=True)
    return X, df_kept


def evaluate_group_kfold(
    X: np.ndarray,
    df: pd.DataFrame,
    target_col: str = "classe",
    group_col: str = "group_id",
    n_splits: int = 5,
) -> None:
    if len(X) == 0 or len(df) == 0:
        print("[WARN] Aucun embedding disponible pour l'évaluation.", flush=True)
        return

    y = df[target_col].to_numpy()
    groups = df[group_col].to_numpy()
    unique_groups = np.unique(groups)
    unique_classes = np.unique(y)

    if len(unique_classes) < 2:
        print(
            f"[WARN] Moins de 2 classes présentes ({unique_classes}) : impossible d'entraîner le classifieur.",
            flush=True,
        )
        return

    splits = min(n_splits, len(unique_groups))
    if splits < 2:
        print("[WARN] Pas assez de groupes distincts pour faire un split GroupKFold.", flush=True)
        return

    gkf = GroupKFold(n_splits=splits)

    img_f1: list[float] = []
    img_bacc: list[float] = []
    oof_probs = np.zeros((len(df), len(unique_classes)), dtype=np.float64)
    oof_mask = np.zeros(len(df), dtype=bool)
    classes_sorted: np.ndarray | None = None

    for fold_idx, (tr_idx, va_idx) in enumerate(gkf.split(X, y, groups=groups)):
        if len(np.unique(y[tr_idx])) < 2:
            print(
                f"[SKIP FOLD {fold_idx}] Moins de 2 classes dans le train ({np.unique(y[tr_idx])}).",
                flush=True,
            )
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
        print("[WARN] Aucun fold valide évalué.", flush=True)
        return

    print(
        f"\n=== RÉSULTATS GROUPKFOLD ({len(img_f1)}/{splits} folds valides) — CIBLE : {target_col} ===",
        flush=True,
    )
    print(
        f"Niveau IMAGE  -> Macro-F1 : {np.mean(img_f1):.4f} (+/- {np.std(img_f1):.4f}) "
        f"| Balanced Acc : {np.mean(img_bacc):.4f}",
        flush=True,
    )

    valid_oof_df = pd.DataFrame(oof_probs[oof_mask], columns=list(classes_sorted))
    valid_oof_df[group_col] = groups[oof_mask]
    valid_oof_df["_y_true"] = y[oof_mask]

    grp_agg = valid_oof_df.groupby(group_col, as_index=False)[list(classes_sorted)].mean()
    grp_true = valid_oof_df.groupby(group_col, as_index=False)["_y_true"].first()
    grp_merged = grp_agg.merge(grp_true, on=group_col)

    grp_pred_idx = grp_merged[list(classes_sorted)].to_numpy().argmax(axis=1)
    grp_pred_labels = np.array([classes_sorted[i] for i in grp_pred_idx])
    grp_y_true = grp_merged["_y_true"].to_numpy()

    g_f1 = f1_score(grp_y_true, grp_pred_labels, average="macro", zero_division=0)
    g_bacc = balanced_accuracy_score(grp_y_true, grp_pred_labels)
    print(
        f"Niveau GROUPE -> Macro-F1 : {g_f1:.4f} | Balanced Acc : {g_bacc:.4f} "
        f"(sur {len(grp_merged)} groupes)",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Baseline vision timm + GroupKFold + CodeCarbon")
    parser.add_argument("--csv", type=Path, default=Path("/workspace/data/processed/train_clean.csv"))
    parser.add_argument("--images-root", type=Path, default=Path("/workspace/data/raw"))
    parser.add_argument("--out-dir", type=Path, default=Path("/workspace/data/processed"))
    parser.add_argument("--model", type=str, default="resnet50d")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--limit", type=int, default=0, help="Limiter à N lignes pour un test rapide (0 = tout)")
    parser.add_argument("--splits", type=int, default=5)
    parser.add_argument("--log-every", type=int, default=50)
    args = parser.parse_args()

    df = pd.read_csv(args.csv, low_memory=False)
    if "file_exists" in df.columns and "file_readable" in df.columns:
        df = df[df["file_exists"] & df["file_readable"]].copy().reset_index(drop=True)

    if args.limit > 0:
        df = df.iloc[: args.limit].copy().reset_index(drop=True)

    reports_dir = Path("/workspace/reports")
    reports_dir.mkdir(parents=True, exist_ok=True)

    tracker = create_tracker(reports_dir)
    if tracker is not None:
        tracker.start()

    try:
        X, df_kept = extract_embeddings(
            df=df,
            images_root=args.images_root,
            model_name=args.model,
            batch_size=args.batch_size,
            log_every=args.log_every,
        )
        print(f"[INFO] Embeddings extraits : {X.shape} sur {len(df_kept)} images", flush=True)

        if len(X) > 0 and args.limit == 0:
            args.out_dir.mkdir(parents=True, exist_ok=True)
            emb_path = args.out_dir / f"X_{args.model}.npy"
            meta_path = args.out_dir / f"df_kept_{args.model}.csv"
            np.save(emb_path, X)
            df_kept.to_csv(meta_path, index=False)
            print(f"[SAVE] Embeddings : {emb_path} | Métadonnées : {meta_path}", flush=True)

        evaluate_group_kfold(
            X=X,
            df=df_kept,
            target_col="classe",
            group_col="group_id",
            n_splits=args.splits,
        )
    finally:
        if tracker is not None:
            emissions = tracker.stop()
            print(f"[CODECARBON] Émissions estimées : {emissions} kg CO2eq", flush=True)


if __name__ == "__main__":
    main()