"""Prédire la taxonomie d'un coquillage avec le modèle candidat (DINOv2 gelé + régression logistique).

Deux étapes :

  1. ENTRAÎNER le modèle final, une seule fois, sur TOUS les individus du jeu d'entraînement
     (5 niveaux x 3 grossissements = 15 petits classifieurs), puis l'enregistrer :
         python scripts/predire_taxonomie.py entrainer
     -> models/taxonomie_dinov2.joblib (quelques Mo). Réutilise les embeddings en cache
        (data/processed/dinov2_<grossissement>_448.npz) : quelques secondes.

  2. PRÉDIRE des coquillages jamais vus :
       a) un dossier d'images (un sous-dossier par coquillage, ou directement des .tif) :
         python scripts/predire_taxonomie.py predire --dossier chemin/vers/lotXX_indY
       b) un jeu décrit par un CSV au format du challenge (ex. le jeu du jury) :
         python scripts/predire_taxonomie.py predire --csv <dataset_nacre_test.csv> --racine <dossier contenant micro/>
     Pour chaque coquillage : moyenne des probabilités de toutes ses images (vote), puis descente
     classe -> ordre -> famille -> genre -> espèce, en suivant l'arbre strict du collègue
     (SCHEMA_CHILDREN de conditional_parent_descent.py), avec abstention sous le seuil (0,5, figé après validation).
     -> CSV de réponses (une ligne par coquillage).
     Avec --evaluer, et si le CSV contient les vraies étiquettes, affiche aussi le bilan
     (même tableau que la validation). À ne lancer qu'UNE fois sur le jeu du jury, avec le modèle figé.

Le grossissement de chaque image est lu dans son nom (« ..._200x1500.tif »).
Les embeddings des nouvelles images sont gardés dans un cache séparé (--cache-prediction),
jamais mélangés à ceux de l'entraînement.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import joblib

import modele_taxonomie_dinov2 as mt
import numpy as np
import pandas as pd

from modele_taxonomie_dinov2 import GROSSISSEMENTS, INCONNU, charger_images, classifieur, embeddings
from modele_taxonomie_schema import NIVEAUX, bilan, preparer, verifier_schema
from modele_taxonomie_schema import descendre as descendre_schema


def descendre(res, seuil):
    """Arbre strict du collègue (schéma officiel), confiance « actuelle » (probabilité parmi tout le niveau)."""
    return descendre_schema(res, "actuelle", seuil)

MODELE = Path("models/taxonomie_dinov2.joblib")
SEUIL = 0.5
MOTIF_GROSS = re.compile(r"_(200x\d+)\.tiff?$", re.IGNORECASE)


# --------------------------------------------------------------------------
# 1. Entraînement final
# --------------------------------------------------------------------------
def entrainer(a) -> None:
    mt.POIDS = a.poids
    print(f"Poids des catégories : {mt.POIDS}")
    df = preparer(charger_images(Path(a.csv)))
    df = df[df.grossissement.isin(GROSSISSEMENTS)].reset_index(drop=True)
    verifier_schema(df)
    modeles = {}
    for gross in GROSSISSEMENTS:
        e = embeddings(df, gross, Path(a.racine) / "micro", Path(a.cache), a.taille)
        d = df[df.grossissement == gross].reset_index(drop=True)
        for niv in NIVEAUX:
            connu = (d[niv] != INCONNU).to_numpy(dtype=bool)
            y = d[niv].to_numpy(dtype=object)[connu]
            classes = sorted(set(y))
            clf = classifieur().fit(e[connu], y) if len(classes) > 1 else None
            modeles[(niv, gross)] = {"clf": clf, "classes": classes}
            n_ind = d[connu].id_individu.nunique()
            print(f"  {gross:9s} {niv:8s} : {len(classes)} catégories, {n_ind} individus, {connu.sum()} images")
    MODELE.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"modeles": modeles, "poids": a.poids, "niveaux": NIVEAUX, "seuil": a.seuil, "taille": a.taille,
                 "individus_entrainement": sorted(df.id_individu.unique())}, MODELE, compress=3)
    print(f"\nModèle écrit : {MODELE} ({MODELE.stat().st_size / 1e6:.1f} Mo), seuil {a.seuil}")


# --------------------------------------------------------------------------
# 2. Prédiction
# --------------------------------------------------------------------------
def images_du_dossier(dossier: Path) -> pd.DataFrame:
    """Un coquillage par sous-dossier (ou le dossier lui-même s'il contient directement les images)."""
    chemins = sorted(p for p in dossier.rglob("*") if p.suffix.lower() in (".tif", ".tiff"))
    lignes = []
    for c in chemins:
        m = MOTIF_GROSS.search(c.name)
        if m:
            ind = c.parent.name if c.parent != dossier else dossier.name
            lignes.append({"id_individu": ind, "nom_image": c.name, "grossissement": m.group(1), "chemin": c})
    if not lignes:
        raise SystemExit(f"Aucune image micro « ..._200xNNN.tif » trouvée dans {dossier}")
    return pd.DataFrame(lignes)


def images_du_csv(csv: Path, racine: Path) -> pd.DataFrame:
    df = preparer(charger_images(csv))
    df["chemin"] = [racine / "micro" / i / n for i, n in zip(df.id_individu, df.nom_image)]
    return df


def embedder(df: pd.DataFrame, cache: Path, taille: int) -> np.ndarray:
    """Embeddings des nouvelles images, avec un cache propre au jeu prédit."""
    cles = np.array([str(c) for c in df.chemin])
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        position = {n: k for k, n in enumerate(z["chemins"])}
        if all(c in position for c in cles):
            print(f"Cache relu : {cache}")
            return z["couleur"][[position[c] for c in cles]].astype(np.float32)
    from dinov2_explorer import Dino, tout_embedder

    print(f"Calcul des embeddings DINOv2 pour {len(df)} images...")
    e = tout_embedder(Dino(taille), list(df.chemin), "couleur")
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, chemins=cles, couleur=e.astype(np.float16))
    print(f"Cache écrit : {cache}")
    return e.astype(np.float32)


def probabilites(df: pd.DataFrame, e: np.ndarray, modeles: dict) -> pd.DataFrame:
    """Vote : moyenne des probabilités de toutes les images du coquillage, pour chaque niveau."""
    lignes = []
    for ind, d in df.groupby("id_individu"):
        for niv in NIVEAUX:
            probas, classes = [], None
            for gross in GROSSISSEMENTS:
                k = d.index[d.grossissement == gross].to_numpy()
                if len(k) == 0:
                    continue
                m = modeles[(niv, gross)]
                classes = m["classes"]
                if m["clf"] is None:
                    probas.append(np.ones((len(k), 1)))
                    continue
                p = pd.DataFrame(m["clf"].predict_proba(e[k]), columns=m["clf"].classes_)[classes]
                probas.append(p.to_numpy())
            p = np.concatenate(probas).mean(axis=0)
            vrai = d[niv].iloc[0] if niv in d.columns else "?"
            if vrai == "?":
                cas = "à prédire"
            elif vrai == INCONNU:
                cas = "inconnu"
            else:
                cas = "déjà vu" if vrai in classes else "jamais vu"
            lignes.append({"id_individu": ind, "niveau": niv, "vrai": vrai, "cas": cas,
                           "n_images": len(d), **{f"p_{c}": v for c, v in zip(classes, p)}})
    return pd.DataFrame(lignes)


def predire(a) -> None:
    if not MODELE.exists():
        raise SystemExit(f"{MODELE} introuvable : lancez d'abord « python scripts/predire_taxonomie.py entrainer »")
    m = joblib.load(MODELE)
    seuil = a.seuil if a.seuil is not None else m["seuil"]

    if a.dossier:
        df = images_du_dossier(Path(a.dossier))
    elif a.csv:
        df = images_du_csv(Path(a.csv), Path(a.racine))
    else:
        raise SystemExit("Donnez --dossier ou --csv")
    df = df[df.grossissement.isin(GROSSISSEMENTS)].reset_index(drop=True)
    manquants = [c for c in df.chemin if not Path(c).exists()]
    if manquants:
        raise SystemExit(f"{len(manquants)} images introuvables, ex. {manquants[0]}")
    deja = sorted(set(df.id_individu) & set(m["individus_entrainement"]))
    if deja and not a.dossier:
        print(f"ATTENTION : {len(deja)} individus portent le même nom qu'à l'entraînement ({deja[:3]}...)."
              " Vérifiez que ce ne sont pas les mêmes coquillages.")
    print(f"{df.id_individu.nunique()} coquillages, {len(df)} images "
          f"({df.grossissement.value_counts().to_dict()})")

    e = embedder(df, Path(a.cache_prediction), m["taille"])
    res = probabilites(df, e, m["modeles"])
    rep = descendre(res, seuil)

    large = rep.pivot(index="id_individu", columns="niveau", values="reponse")[NIVEAUX]
    conf = rep.pivot(index="id_individu", columns="niveau", values="confiance")[NIVEAUX].add_prefix("confiance_")
    sortie = large.join(conf)
    sortie.insert(0, "n_images", res.groupby("id_individu").n_images.first())
    Path(a.sortie).parent.mkdir(parents=True, exist_ok=True)
    sortie.to_csv(a.sortie)

    pd.set_option("display.width", 220)
    print(f"\n=== Réponses (seuil {seuil}) : réponse (confiance) ===")
    t = rep.assign(txt=lambda r: r.reponse + " (" + r.confiance.astype(str) + ")")
    print(t.pivot(index="id_individu", columns="niveau", values="txt")[NIVEAUX].to_string())
    print(f"\nRéponses écrites : {a.sortie}")

    if a.evaluer:
        if (res.cas == "à prédire").all():
            print("\nPas d'étiquettes dans ce jeu : évaluation impossible.")
            return
        print("\n=== Évaluation (une seule fois, modèle figé) ===")
        print("répond / juste quand il répond / jamais vus : s'abstient")
        print(bilan(rep).to_string())
        faux = rep[rep.cas.isin(["déjà vu", "jamais vu"]) & (rep.reponse != "je ne sais pas") & (rep.reponse != rep.vrai)]
        if len(faux):
            print("\nErreurs (réponse donnée mais fausse) :")
            print(faux[["id_individu", "niveau", "reponse", "confiance", "vrai"]].to_string(index=False))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = p.add_subparsers(dest="etape", required=True)

    e = sp.add_parser("entrainer", help="entraîner et enregistrer le modèle final")
    e.add_argument("--csv", default="data/raw/dataset_nacre_train.csv")
    e.add_argument("--racine", default="data/raw")
    e.add_argument("--cache", default="data/processed")
    e.add_argument("--taille", type=int, default=448)
    e.add_argument("--seuil", type=float, default=SEUIL)
    e.add_argument("--poids", choices=["equilibre", "aucun"], default="equilibre")
    e.set_defaults(fonction=entrainer)

    q = sp.add_parser("predire", help="prédire des coquillages jamais vus")
    q.add_argument("--dossier", help="dossier d'images (un sous-dossier par coquillage)")
    q.add_argument("--csv", help="CSV au format du challenge")
    q.add_argument("--racine", default="data/raw", help="dossier qui contient micro/ (avec --csv)")
    q.add_argument("--seuil", type=float, default=None, help="par défaut : celui enregistré avec le modèle")
    q.add_argument("--sortie", default="data/processed/predictions_taxonomie.csv")
    q.add_argument("--cache-prediction", default="data/processed/dinov2_prediction_448.npz")
    q.add_argument("--evaluer", action="store_true", help="comparer aux vraies étiquettes si le CSV les contient")
    q.set_defaults(fonction=predire)

    a = p.parse_args()
    a.fonction(a)


if __name__ == "__main__":
    main()
