"""Garde-fou « hors domaine » de l'interface Iris : référence des images d'entraînement.

Problème : une image qui n'est pas de la nacre (ex. une voiture), nommée « …_200x200.tif », reçoit
quand même une prédiction, parfois très sûre. Les classifieurs ne savent répondre qu'entre les
catégories connues.

Garde-fou (sans réentraîner les classifieurs) : on compare le vecteur DINOv2 de chaque image envoyée
aux vecteurs des images d'entraînement du même grossissement (similarité cosinus, après avoir retiré
la moyenne de l'entraînement). Si l'image la plus proche est trop loin, l'image est « hors domaine ».

Seuil, choisi sur l'entraînement seul : pour chaque image d'entraînement, on cherche sa plus proche
voisine chez un AUTRE coquillage (comme un coquillage jamais vu). Le seuil est 90 % de la plus petite
de ces similarités : aucune image de nacre de l'entraînement ne serait rejetée.

Lancement (racine du projet, dans le conteneur), quelques secondes :
    python scripts/reference_hors_domaine.py
Sortie : models/reference_hors_domaine.npz (≈ 1,5 Mo), lue par scripts/pont_interface.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

GROSSISSEMENTS = ["200x200", "200x500", "200x1500"]
MARGE = 0.9


def main() -> None:
    df = pd.read_csv("data/raw/dataset_nacre_train_complet.csv", dtype=str)
    individu = dict(zip(df.nom_image, df.lot + "_" + df.individu))
    sortie = {}
    for g in GROSSISSEMENTS:
        z = np.load(f"data/processed/dinov2_{g}_448.npz", allow_pickle=True)
        e = z["couleur"].astype(np.float32)
        ind = np.array([individu.get(n, n) for n in z["noms"]])
        moyenne = e.mean(axis=0)
        x = e - moyenne
        x /= np.linalg.norm(x, axis=1, keepdims=True)
        s = x @ x.T
        s[ind[:, None] == ind[None, :]] = -9  # voisine chez un autre coquillage
        proche = s.max(axis=1)
        seuil = float(MARGE * proche.min())
        sortie[f"moyenne_{g}"] = moyenne
        sortie[f"vecteurs_{g}"] = x.astype(np.float16)
        sortie[f"seuil_{g}"] = np.float32(seuil)
        print(f"{g} : {len(x)} images, similarité à la plus proche voisine (autre coquillage) "
              f"min {proche.min():.3f}, médiane {np.median(proche):.3f} -> seuil {seuil:.3f}")
    Path("models").mkdir(exist_ok=True)
    np.savez_compressed("models/reference_hors_domaine.npz", **sortie)
    print("Écrit : models/reference_hors_domaine.npz")


if __name__ == "__main__":
    main()
