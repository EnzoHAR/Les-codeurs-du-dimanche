"""Fusion de deux modèles : notre DINOv2 et le ResNet50d du collègue (conditional_parent_descent.py).

Les deux modèles suivent la même idée : un réseau pré-entraîné gelé transforme chaque image en vecteur,
puis une régression logistique par niveau de taxonomie. Ils diffèrent par :
  - le réseau : DINOv2 ViT-S/14 (auto-supervisé, 768 nombres) vs ResNet50d (supervisé ImageNet, 2048 nombres) ;
  - l'image : centre 1024 px réduit à 448 vs image entière réduite à 256 puis recadrée à 224 ;
  - le classifieur : ACP 90 % + régression équilibrée C=0,1, un par grossissement
                     vs régression simple C=1 sur tous les grossissements ensemble.

La fusion la plus simple et la plus explicable : pour chaque coquillage et chaque niveau, on fait la
MOYENNE des probabilités des deux modèles, puis la même descente avec abstention que notre modèle.
Deux réseaux qui ne se trompent pas sur les mêmes images se corrigent l'un l'autre.

Validation identique pour les 3 modèles (DINOv2 seul, ResNet seul, fusion) : chaque individu mis de
côté à tour de rôle (27 fois). Les probabilités DINOv2 sont relues dans
data/processed/taxonomie_dinov2_individus.csv (sortie de modele_taxonomie_dinov2.py).

ATTENTION aux inscriptions dans les coins (date, objectif, barre d'échelle) : le recadrage du ResNet
garde une partie des bords de l'image. L'option --image compare :
  centre   : centre 1024 px, comme DINOv2 (par défaut, sans risque) ;
  entiere  : image entière, comme le collègue.
Si « entiere » est nettement meilleur que « centre », le modèle lit probablement les inscriptions.

Lancement (racine du projet, dans le conteneur) :
    python scripts/fusion_dinov2_resnet.py                  # ≈ 5 à 8 min la 1re fois (vecteurs ResNet)
    python scripts/fusion_dinov2_resnet.py --image entiere  # pour comparer
Sorties : data/processed/resnet50d_<image>.npz (cache), data/processed/fusion_individus_<image>.csv
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

from modele_taxonomie_dinov2 import GROSSISSEMENTS, INCONNU, NIVEAUX, bilan, charger_images, descendre, parents
from test_robustesse import charger_centre

NOM_RESNET = "resnet50d"
SEUILS = [0.4, 0.5, 0.6, 0.7]


# --------------------------------------------------------------------------
# 1. Vecteurs ResNet50d (comme le collègue : timm, transformation d'évaluation par défaut)
# --------------------------------------------------------------------------
def vecteurs_resnet(df: pd.DataFrame, racine: Path, image: str, cache: Path) -> np.ndarray:
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        position = {n: k for k, n in enumerate(z["noms"])}
        if all(n in position for n in df.nom_image):
            print(f"Cache relu : {cache}")
            return z["x"][[position[n] for n in df.nom_image]].astype(np.float32)
    import timm
    import torch

    print(f"Chargement de {NOM_RESNET}...")
    modele = timm.create_model(NOM_RESNET, pretrained=True, num_classes=0).eval()
    transfo = timm.data.create_transform(**timm.data.resolve_model_data_config(modele), is_training=False)
    sortie, lot, t0 = [], [], time.time()
    chemins = [racine / i / n for i, n in zip(df.id_individu, df.nom_image)]
    with torch.no_grad():
        for k, c in enumerate(chemins):
            if image == "centre":
                im = Image.fromarray(charger_centre(c).astype(np.uint8))
            else:
                with Image.open(c) as f:
                    im = f.convert("RGB")
            lot.append(transfo(im))
            if len(lot) == 16 or k == len(chemins) - 1:
                sortie.append(modele(torch.stack(lot)).numpy())
                lot = []
                print(f"  {k + 1}/{len(chemins)} images ({time.time() - t0:.0f} s)")
    x = np.concatenate(sortie)
    np.savez_compressed(cache, noms=np.array(df.nom_image), x=x.astype(np.float16))
    print(f"Cache écrit : {cache}")
    return x


def classifieur_collegue():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, C=1.0))


def valider_resnet(df: pd.DataFrame, x: np.ndarray) -> pd.DataFrame:
    """Même protocole que notre modèle : un individu mis de côté, vote = moyenne de ses images."""
    individus = df.groupby("id_individu")[NIVEAUX].first()
    lignes, t0 = [], time.time()
    for ind in individus.index:
        test = (df.id_individu == ind).to_numpy(dtype=bool)
        for niv in NIVEAUX:
            appr = ((df.id_individu != ind) & (df[niv] != INCONNU)).to_numpy(dtype=bool)
            y = df[niv].to_numpy(dtype=object)[appr]
            classes = sorted(set(y))
            if len(classes) == 1:
                p = np.ones(1)
            else:
                clf = classifieur_collegue().fit(x[appr], y)
                p = pd.DataFrame(clf.predict_proba(x[test]), columns=clf.classes_)[classes].to_numpy().mean(0)
            vrai = individus.loc[ind, niv]
            cas = "inconnu" if vrai == INCONNU else ("déjà vu" if vrai in classes else "jamais vu")
            lignes.append({"id_individu": ind, "niveau": niv, "vrai": vrai, "cas": cas,
                           **{f"p_{c}": v for c, v in zip(classes, p)}})
        print(f"  {ind} fait ({time.time() - t0:.0f} s)")
    return pd.DataFrame(lignes)


# --------------------------------------------------------------------------
# 2. Fusion et comparaison
# --------------------------------------------------------------------------
def fusionner(a: pd.DataFrame, b: pd.DataFrame, poids_a: float = 0.5) -> pd.DataFrame:
    cle = ["id_individu", "niveau"]
    a, b = a.set_index(cle).sort_index(), b.set_index(cle).sort_index()
    pa, pb = a.filter(like="p_"), b.filter(like="p_")
    cols = sorted(set(pa.columns) | set(pb.columns))
    connu = pa.reindex(columns=cols).notna() | pb.reindex(columns=cols).notna()
    p = poids_a * pa.reindex(columns=cols).fillna(0) + (1 - poids_a) * pb.reindex(columns=cols).fillna(0)
    out = a[["vrai", "cas"]].join(p.where(connu))
    return out.reset_index()


def top1(res: pd.DataFrame) -> dict[str, str]:
    out = {}
    for niv in NIVEAUX:
        r = res[(res.niveau == niv) & (res.cas == "déjà vu")]
        top = r.filter(like="p_").idxmax(axis=1).str[2:]
        out[niv] = f"{(top == r.vrai).sum()}/{len(r)}"
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--csv", default="data/raw/dataset_nacre_train.csv")
    p.add_argument("--racine", default="data/raw")
    p.add_argument("--dinov2", default="data/processed/taxonomie_dinov2_individus.csv")
    p.add_argument("--image", choices=["centre", "entiere"], default="centre")
    p.add_argument("--seuil", type=float, default=0.5)
    a = p.parse_args()

    df = charger_images(Path(a.csv))
    df = df[df.grossissement.isin(GROSSISSEMENTS)].reset_index(drop=True)
    x = vecteurs_resnet(df, Path(a.racine) / "micro", a.image, Path(f"data/processed/{NOM_RESNET}_{a.image}.npz"))

    print(f"\nValidation ResNet50d ({a.image}) : {df.id_individu.nunique()} individus mis de côté à tour de rôle")
    res_r = valider_resnet(df, x)
    res_d = pd.read_csv(a.dinov2)
    res_f = fusionner(res_d, res_r)
    res_f.to_csv(f"data/processed/fusion_individus_{a.image}.csv", index=False)
    par = parents(df)
    modeles = {"DINOv2": res_d, f"ResNet ({a.image})": res_r, "Fusion": res_f}

    pd.set_option("display.width", 220)
    print("\n=== Sans abstention : catégorie la plus probable juste ? (individus « déjà vus ») ===")
    print(pd.DataFrame({m: top1(r) for m, r in modeles.items()}).to_string())

    for s in SEUILS:
        print(f"\n=== Avec abstention, seuil {s} : répond / juste quand il répond / jamais vus : s'abstient ===")
        t = {}
        for m, r in modeles.items():
            b = bilan(descendre(r, par, s))
            t[m] = b["répond (couverture)"] + "  " + b["juste quand il répond"] + "  " + b["s'abstient (bien)"]
        print(pd.DataFrame(t).to_string())

    reps = {m: descendre(r, par, a.seuil) for m, r in modeles.items()}
    print(f"\n=== Où les deux modèles ne disent pas la même chose (seuil {a.seuil}) ===")
    d, rr, f = (reps[m].set_index(["id_individu", "niveau"]) for m in modeles)
    txt = lambda r: r.reponse + " (" + r.confiance.astype(str) + ")"
    diff = pd.DataFrame({"vrai": d.vrai, "DINOv2": txt(d), "ResNet": txt(rr), "Fusion": txt(f)})
    diff = diff[d.reponse != rr.reponse]
    print(diff.to_string() if len(diff) else "  aucun désaccord")
    print(f"\nProbabilités fusionnées : data/processed/fusion_individus_{a.image}.csv")


if __name__ == "__main__":
    main()
