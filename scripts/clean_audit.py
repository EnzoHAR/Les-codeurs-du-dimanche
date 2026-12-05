from pathlib import Path
import pandas as pd
from PIL import Image


def parse_shutter_speed(val):
    if pd.isna(val):
        return float("nan")
    s = str(val).strip()
    if "/" in s:
        num, den = s.split("/", 1)
        return float(num) / float(den)
    try:
        return float(s)
    except ValueError:
        return float("nan")


def audit_and_clean(
    csv_path: Path,
    images_root: Path,
    out_csv: Path,
    check_open: bool = True,
) -> pd.DataFrame:
    df = pd.read_csv(csv_path, low_memory=False)

    str_cols = [
        "classe",
        "ordre",
        "famille",
        "genre",
        "espece",
        "piece",
        "dossier",
        "sous_dossier",
        "nom_image",
        "grossissement",
        "vitesse_obturation_(s)",
    ]
    for col in str_cols:
        if col in df.columns:
            df[col] = df[col].apply(lambda x: x.strip() if isinstance(x, str) else x)

    df["rel_path"] = (
        df["dossier"].astype(str)
        + "/"
        + df["sous_dossier"].astype(str)
        + "/"
        + df["nom_image"].astype(str)
    )
    df["group_id"] = (
        df["lot"].astype(str)
        + "_"
        + df["individu"].astype(str)
        + "_"
        + df["piece"].astype(str)
    )
    df["vitesse_obturation_s"] = df["vitesse_obturation_(s)"].apply(parse_shutter_speed)

    before_dedup = len(df)
    df = df.drop_duplicates(subset=["rel_path"]).reset_index(drop=True)
    if len(df) != before_dedup:
        print(f"Doublons rel_path supprimés : {before_dedup - len(df)}")

    exists_list = []
    size_list = []
    readable_list = []

    for rel in df["rel_path"]:
        p = images_root / rel
        exists = p.exists() and p.is_file()
        size = p.stat().st_size if exists else 0
        readable = False
        if exists and size > 0:
            if check_open:
                try:
                    with Image.open(p) as im:
                        im.verify()
                    readable = True
                except Exception:
                    readable = False
            else:
                readable = True

        exists_list.append(exists)
        size_list.append(size)
        readable_list.append(readable)

    df["file_exists"] = exists_list
    df["file_size_bytes"] = size_list
    df["file_readable"] = readable_list

    n_total = len(df)
    n_missing = int((~df["file_exists"]).sum())
    n_empty = int((df["file_exists"] & (df["file_size_bytes"] == 0)).sum())
    n_unreadable = int((df["file_exists"] & (df["file_size_bytes"] > 0) & (~df["file_readable"])).sum())

    print("=== RÉSUMÉ AUDIT DISQUE ↔ CSV ===")
    print(f"Lignes CSV       : {n_total}")
    print(f"Fichiers absents : {n_missing}")
    print(f"Fichiers vides   : {n_empty}")
    print(f"Fichiers illisibles/corrompus : {n_unreadable}")

    if n_missing > 0:
        print("\nExemples de chemins absents (max 15) :")
        for rel in df.loc[~df["file_exists"], "rel_path"].head(15):
            print(f"  - {rel}")

    if n_unreadable > 0:
        print("\nExemples de fichiers illisibles (max 15) :")
        bad = df[df["file_exists"] & (df["file_size_bytes"] > 0) & (~df["file_readable"])]
        for rel in bad["rel_path"].head(15):
            print(f"  - {rel}")

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    print(f"\nCSV nettoyé enregistré dans : {out_csv}")
    return df


if __name__ == "__main__":
    audit_and_clean(
        csv_path=Path("/workspace/data/raw/dataset_nacre_train.csv"),
        images_root=Path("/workspace/data/raw"),
        out_csv=Path("/workspace/data/processed/train_clean.csv"),
        check_open=True,
    )