"""Étape 2a : regarder les images micro, famille par famille (planches de vignettes).

Question : « Les groupes qui, d'après la littérature, ne fabriquent PAS de nacre
(Veneridae, huîtres/Ostreida, Anomiidae) ont-ils un aspect différent au microscope
des groupes nacrés (Haliotidae, Trochida, Pteriidae, Margaritiferidae) ? »

Ce script ne copie aucune image : il lit chaque TIFF, découpe le CENTRE de l'image
(les coins contiennent la date, l'objectif et la barre d'échelle incrustés),
réduit ce morceau en petite vignette et assemble une planche JPEG légère
(≈ 1 Mo) par grossissement.

Une planche = un grossissement.
  - une LIGNE par groupe taxonomique (avec ce que la littérature prévoit),
  - une COLONNE par individu (au plus --max-individus),
  - une zone tirée au hasard par individu (graine fixe => planche reproductible).

Lancement (depuis la racine du projet, dans le conteneur) :
    python scripts/planches_nacre.py
Options :
    python scripts/planches_nacre.py --graine 2 --recadrage 0.5 --taille 240
    python scripts/planches_nacre.py --zone 1          # toujours la zone 1
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

GROSSISSEMENTS = ["200x200", "200x500", "200x1500"]

# Groupes dans l'ordre d'affichage : (nom affiché, filtre sur le CSV, prévision de la littérature, nacre attendue ?)
GROUPES = [
    ("Haliotidae", lambda d: d.famille == "Haliotidae", "nacre en colonnes", True),
    ("Trochida (Trochidae, Calliostoma, inconnus)", lambda d: d.ordre == "Trochida", "nacre en colonnes", True),
    ("Pteriidae (Pinctada)", lambda d: d.famille == "Pteriidae", "nacre en briques", True),
    ("Margaritiferidae", lambda d: d.famille == "Margaritiferidae", "nacre en briques", True),
    ("Veneridae", lambda d: d.famille == "Veneridae", "PAS de nacre (croisée-lamellaire)", False),
    ("Ostreida (famille inconnue)", lambda d: d.ordre == "Ostreida", "PAS de nacre si huître (calcite foliée)", False),
    ("Anomiidae (Anomia)", lambda d: d.famille == "Anomiidae", "PAS de nacre (calcite foliée)", False),
]

VERT = "#2a9d5c"
ROUGE = "#d1495b"
TEXTE = "#2b2b2b"


def numero_zone(nom_image: str) -> int | None:
    """Le numéro de zone est l'avant-dernier bloc du nom : ..._<zone>_200xNNN.tif"""
    m = re.search(r"_(\d+)_200x\d+\.tif$", str(nom_image))
    return int(m.group(1)) if m else None


def vignette(chemin: Path, recadrage: float, taille: int) -> np.ndarray | None:
    """Lit un TIFF, garde le centre (fraction `recadrage` de chaque côté), réduit à `taille` px."""
    if not chemin.exists():
        return None
    with Image.open(chemin) as im:
        im = im.convert("RGB")
        w, h = im.size
        c = int(min(w, h) * recadrage)
        x0, y0 = (w - c) // 2, (h - c) // 2
        im = im.crop((x0, y0, x0 + c, y0 + c)).resize((taille, taille), Image.LANCZOS)
        return np.asarray(im)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--csv", default="data/raw/dataset_nacre_train.csv")
    p.add_argument("--images", default="data/raw/micro", help="dossier contenant lotXX_indY/")
    p.add_argument("--sortie", default="figures/nacre")
    p.add_argument("--max-individus", type=int, default=7)
    p.add_argument("--recadrage", type=float, default=0.6, help="part centrale gardée (0-1)")
    p.add_argument("--taille", type=int, default=220, help="côté d'une vignette en pixels")
    p.add_argument("--graine", type=int, default=0)
    p.add_argument("--zone", type=int, default=None, help="forcer un numéro de zone (sinon tirage)")
    a = p.parse_args()

    df = pd.read_csv(a.csv)
    micro = df[df.dossier == "micro"].copy()
    micro["zone"] = micro.nom_image.map(numero_zone)
    micro["id_zone"] = micro.sous_dossier + "/" + micro.piece.astype(str) + "/z" + micro.zone.astype(str)
    sortie = Path(a.sortie)
    sortie.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.graine)

    # 1) Choisir UNE zone par individu (la même pour les 3 grossissements => on peut comparer les planches)
    choix: dict[str, str] = {}
    for ind, d in micro.groupby("sous_dossier"):
        zones = sorted(d.id_zone.unique())
        if a.zone is not None:
            zs = [z for z in zones if z.endswith(f"/z{a.zone}")]
            zones = zs or zones
        choix[ind] = zones[rng.integers(len(zones))] if a.zone is None else zones[0]

    print("Zones retenues (une par individu) :")
    for ind in sorted(choix):
        print(f"  {ind:12s} -> {choix[ind]}")

    # 2) Une planche par grossissement
    for g in GROSSISSEMENTS:
        nl, nc = len(GROUPES), a.max_individus
        fig, axes = plt.subplots(nl, nc, figsize=(nc * 1.9 + 2.2, nl * 2.05))
        for i, (nom, filtre, prevision, nacre) in enumerate(GROUPES):
            d = micro[filtre(micro) & (micro.grossissement == g)]
            individus = sorted(d.sous_dossier.unique())[:nc]
            for j in range(nc):
                ax = axes[i, j]
                ax.set_xticks([]), ax.set_yticks([])
                for s in ax.spines.values():
                    s.set_visible(False)
                if j >= len(individus):
                    continue
                ind = individus[j]
                ligne = d[(d.sous_dossier == ind) & (d.id_zone == choix[ind])]
                img = None
                if len(ligne):
                    img = vignette(Path(a.images) / ind / ligne.nom_image.iloc[0], a.recadrage, a.taille)
                if img is None:
                    ax.text(0.5, 0.5, "image\nabsente", ha="center", va="center", fontsize=7, color="grey")
                else:
                    ax.imshow(img)
                    for s in ax.spines.values():
                        s.set_visible(True)
                        s.set_edgecolor(VERT if nacre else ROUGE)
                        s.set_linewidth(2)
                ax.set_title(f"{ind} {choix[ind].split('/', 1)[1]}", fontsize=6.5, color=TEXTE, pad=2)
            axes[i, 0].set_ylabel(
                f"{nom}\n({prevision})",
                fontsize=7.5,
                rotation=0,
                ha="right",
                va="center",
                labelpad=8,
                color=VERT if nacre else ROUGE,
                fontweight="bold",
            )
        fig.suptitle(
            f"Micro x{g.split('x')[1]} — centre de l'image ({int(a.recadrage * 100)} % du côté), "
            f"une zone par individu. Vert = nacre attendue, rouge = pas de nacre attendue.",
            fontsize=10,
            fontweight="bold",
            color=TEXTE,
        )
        fig.tight_layout(rect=(0, 0, 1, 0.97))
        f = sortie / f"planche_micro_{g}.jpg"
        fig.savefig(f, dpi=110, pil_kwargs={"quality": 85})
        plt.close(fig)
        print(f"Planche écrite : {f}  ({f.stat().st_size / 1e6:.1f} Mo)")


if __name__ == "__main__":
    main()
