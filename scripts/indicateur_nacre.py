"""Étape 2b : un indicateur simple et explicable de « nacre » au microscope (x1500).

Idée : vue de dessus, la nacre est un pavage de petites plaquettes d'aragonite
(quelques µm). Au x1500 cela donne une multitude de petites « taches » rondes
régulières. Les coquilles sans nacre (croisée-lamellaire, calcite foliée) montrent
plutôt des surfaces lisses, des rayures ou de grandes ondulations.

Indicateur = DENSITÉ DE PLAQUETTES : nombre de petites taches rondes détectées
pour 100 µm² de surface. Une seule variable, sans apprentissage.

Comment on la calcule (pour chaque image x1500) :
  1. on garde le centre de l'image (1024 x 1024 px, ≈ 98 µm de côté) : les coins
     contiennent la date et la barre d'échelle, qui trahiraient le lot ;
  2. on passe en niveaux de gris et on normalise le contraste (moyenne 0, écart-type 1)
     => la COULEUR et la luminosité ne jouent pas (elles trahissent l'individu) ;
  3. on réduit l'image de moitié (enlève le bruit du capteur) ;
  4. on cherche les « taches » de ≈ 3 µm de diamètre avec un filtre Laplacien de
     gaussienne (LoG), et on compte les maxima locaux assez marqués ;
  5. on divise par la surface en µm² (barre d'échelle x1500 : 20 µm = 208 px).

Validation : PAR INDIVIDU (médiane des zones), comparée à ce que prévoit la
littérature (nacre : Haliotidae, Trochida, Pteriidae, Margaritiferidae ; pas de nacre :
Veneridae, Ostreida, Anomiidae). Mesure : AUC (0.5 = hasard, 1 = séparation parfaite),
sans seuil ni entraînement.

Contrôle : on calcule aussi la netteté (variance du Laplacien) pour vérifier que
l'indicateur ne mesure pas simplement le flou.

Sorties :
  data/processed/indicateur_nacre.csv   (une ligne par image x1500, quelques Ko)
  figures/nacre/indicateur_nacre.png    (une figure pour la diapo)

Lancement (depuis la racine du projet, dans le conteneur) :
    python scripts/indicateur_nacre.py
"""

from __future__ import annotations

import argparse
import re
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage as ndi
from sklearn.metrics import roc_auc_score

PX_PAR_UM = 208 / 20  # barre d'échelle au x1500 : 20 µm = 208 px (mesurée sur l'image)
COTE = 1024  # côté du recadrage central, en pixels
SIGMA = 5  # échelle du filtre LoG, en pixels de l'image réduite de moitié (≈ 2,7 µm de diamètre)
SEUIL = 0.3  # intensité minimale d'une tache (image normalisée)

# Ce que prévoit la littérature (étape 1)
SANS_NACRE = {"Veneridae", "Anomiidae"}  # + l'ordre Ostreida (famille inconnue)
GROUPE_AFFICHE = [
    ("Haliotidae", lambda d: d.famille == "Haliotidae"),
    ("Trochida", lambda d: d.ordre == "Trochida"),
    ("Pteriidae", lambda d: d.famille == "Pteriidae"),
    ("Margaritiferidae", lambda d: d.famille == "Margaritiferidae"),
    ("Veneridae", lambda d: d.famille == "Veneridae"),
    ("Ostreida", lambda d: d.ordre == "Ostreida"),
    ("Anomiidae", lambda d: d.famille == "Anomiidae"),
]
VERT, ROUGE, TEXTE = "#2a9d5c", "#d1495b", "#2b2b2b"


def nacre_attendue(ligne: pd.Series) -> int:
    return int(not (ligne.famille in SANS_NACRE or ligne.ordre == "Ostreida"))


def mesurer(chemin: Path) -> dict:
    """Densité de plaquettes (pour 100 µm²) et netteté d'une image x1500."""
    with Image.open(chemin) as im:
        gris = np.asarray(im.convert("L"), dtype=float)
    h, w = gris.shape
    centre = gris[(h - COTE) // 2 : (h + COTE) // 2, (w - COTE) // 2 : (w + COTE) // 2]
    nettete = float(ndi.laplace(ndi.gaussian_filter(centre, 1)).var())

    a = ndi.zoom(centre, 0.5)
    a = (a - a.mean()) / (a.std() + 1e-9)
    reponse = -ndi.gaussian_laplace(a, SIGMA) * SIGMA**2  # forte sur une tache ronde de la bonne taille
    taches = (reponse == ndi.maximum_filter(reponse, size=3 * SIGMA)) & (reponse > SEUIL)
    surface_um2 = (COTE / PX_PAR_UM) ** 2
    return {"densite_plaquettes": taches.sum() / surface_um2 * 100, "nettete": nettete}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--csv", default="data/raw/dataset_nacre_train.csv")
    p.add_argument("--images", default="data/raw/micro")
    p.add_argument("--cache", default="data/processed/indicateur_nacre.csv")
    p.add_argument("--figure", default="figures/nacre/indicateur_nacre.png")
    p.add_argument("--recalculer", action="store_true", help="ignorer le cache")
    a = p.parse_args()

    cache = Path(a.cache)
    if cache.exists() and not a.recalculer:
        res = pd.read_csv(cache)
        print(f"Cache relu : {cache} ({len(res)} images)")
    else:
        df = pd.read_csv(a.csv)
        d = df[(df.dossier == "micro") & (df.grossissement == "200x1500")].copy()
        lignes, t0 = [], time.time()
        for i, (_, r) in enumerate(d.iterrows(), 1):
            chemin = Path(a.images) / r.sous_dossier / r.nom_image
            if not chemin.exists():
                continue
            m = mesurer(chemin)
            zone = re.search(r"_(\d+)_200x\d+\.tif$", r.nom_image)
            lignes.append(
                {
                    "individu": r.sous_dossier,
                    "piece": r.piece,
                    "zone": int(zone.group(1)) if zone else None,
                    "nom_image": r.nom_image,
                    "classe": r.classe,
                    "ordre": r.ordre,
                    "famille": r.famille,
                    "nacre_attendue": nacre_attendue(r),
                    **m,
                }
            )
            if i % 25 == 0:
                print(f"  {i}/{len(d)} images ({time.time() - t0:.0f} s)")
        res = pd.DataFrame(lignes)
        cache.parent.mkdir(parents=True, exist_ok=True)
        res.to_csv(cache, index=False)
        print(f"Cache écrit : {cache} ({len(res)} images)")

    # --- Validation par individu ---
    ind = (
        res.groupby("individu")
        .agg(
            ordre=("ordre", "first"),
            famille=("famille", "first"),
            nacre_attendue=("nacre_attendue", "first"),
            n_images=("nom_image", "size"),
            densite=("densite_plaquettes", "median"),
            nettete=("nettete", "median"),
        )
        .sort_values("densite")
    )
    pd.set_option("display.width", 200)
    print("\nDensité de plaquettes (médiane des zones, pour 100 µm²), du plus faible au plus fort :")
    print(ind.round(2).to_string())

    auc_ind = roc_auc_score(ind.nacre_attendue, ind.densite)
    auc_img = roc_auc_score(res.nacre_attendue, res.densite_plaquettes)
    auc_net = roc_auc_score(ind.nacre_attendue, ind.nettete)
    corr = res[["densite_plaquettes", "nettete"]].corr(method="spearman").iloc[0, 1]
    print(f"\nAUC par individu  : {auc_ind:.2f}   ({int(ind.nacre_attendue.sum())} nacrés / {int((1 - ind.nacre_attendue).sum())} non nacrés)")
    print(f"AUC par image     : {auc_img:.2f}")
    print(f"Contrôle netteté  : AUC {auc_net:.2f}, corrélation (Spearman) densité-netteté {corr:.2f}")

    # --- Figure pour la diapo : un point par individu, groupé par famille ---
    fig, ax = plt.subplots(figsize=(8, 4))
    for i, (nom, filtre) in enumerate(GROUPE_AFFICHE):
        sel = ind[filtre(ind)]
        if sel.empty:
            continue
        couleur = VERT if sel.nacre_attendue.iloc[0] else ROUGE
        x = i + np.linspace(-0.15, 0.15, len(sel)) if len(sel) > 1 else [i]
        ax.scatter(x, sel.densite, s=40, color=couleur, edgecolor="white", zorder=3)
    ax.set_xticks(range(len(GROUPE_AFFICHE)), [g for g, _ in GROUPE_AFFICHE], rotation=20)
    ax.set_ylabel("plaquettes détectées / 100 µm²")
    ax.set_title(
        f"Densité de plaquettes au x1500, un point par individu (AUC par individu = {auc_ind:.2f})",
        fontsize=10,
        fontweight="bold",
        color=TEXTE,
    )
    ax.scatter([], [], color=VERT, label="nacre attendue (littérature)")
    ax.scatter([], [], color=ROUGE, label="pas de nacre attendue")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(axis="y", color="#e7e7e7")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    Path(a.figure).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.figure, dpi=120)
    print(f"Figure écrite : {a.figure}")


if __name__ == "__main__":
    main()
