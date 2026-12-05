"""Ajoute au CSV d'entraînement les dossiers micro reçus à part (ex. lot20_ind3).

Pour chaque dossier data/raw/micro/lotXX_indY qui n'a AUCUNE ligne micro dans le CSV, on crée une
ligne par image « ..._200xNNN.tif », avec les étiquettes du même individu lues dans ses lignes macro.
Le CSV d'origine n'est pas modifié : on écrit data/raw/dataset_nacre_train_complet.csv.

    python scripts/completer_csv_micro.py
puis utiliser --csv data/raw/dataset_nacre_train_complet.csv dans les autres scripts.
"""

import argparse
import re
from pathlib import Path

import pandas as pd

ETIQUETTES = ["classe", "ordre", "famille", "genre", "espece"]
MOTIF = re.compile(r"_(200x\d+)\.tiff?$", re.IGNORECASE)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--csv", default="data/raw/dataset_nacre_train.csv")
    p.add_argument("--racine", default="data/raw")
    p.add_argument("--sortie", default="data/raw/dataset_nacre_train_complet.csv")
    a = p.parse_args()

    df = pd.read_csv(a.csv, dtype=str)
    df["_id"] = "lot" + df.lot.str.zfill(2) + "_ind" + df.individu
    deja = set(df[df.dossier == "micro"]._id)
    ajouts = []
    for dossier in sorted((Path(a.racine) / "micro").iterdir()):
        if not dossier.is_dir() or dossier.name in deja:
            continue
        connu = df[df._id == dossier.name]
        if connu.empty:
            print(f"{dossier.name} : aucune étiquette connue dans le CSV, ignoré")
            continue
        ref = connu.iloc[0]
        images = sorted(f for f in dossier.iterdir() if MOTIF.search(f.name))
        for f in images:
            ajouts.append({**{c: ref[c] for c in ETIQUETTES}, "lot": ref.lot, "individu": ref.individu,
                           "piece": ref.piece, "dossier": "micro", "sous_dossier": dossier.name,
                           "nom_image": f.name, "grossissement": MOTIF.search(f.name).group(1)})
        print(f"{dossier.name} : {len(images)} images ajoutées, étiquettes "
              + " / ".join(str(ref[c]) for c in ETIQUETTES))
    sortie = pd.concat([df.drop(columns="_id"), pd.DataFrame(ajouts)], ignore_index=True)
    sortie.to_csv(a.sortie, index=False)
    print(f"{len(ajouts)} lignes ajoutées -> {a.sortie} ({len(sortie)} lignes)")


if __name__ == "__main__":
    main()
