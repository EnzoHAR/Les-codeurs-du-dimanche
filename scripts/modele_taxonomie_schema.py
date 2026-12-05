"""Notre modèle DINOv2 + l'ARBRE TAXONOMIQUE STRICT du collègue (SCHEMA_CHILDREN de conditional_parent_descent.py).

Ce qu'on reprend de son modèle :
  - le schéma officiel parent -> enfants, écrit à la main d'après le diagramme du sujet. La descente ne
    peut proposer qu'un enfant prévu par le schéma ; quand le schéma n'a rien en dessous (Veneridae,
    Ostreida...), le modèle s'arrête ;
  - le niveau ESPÈCE : le schéma range les espèces sous leur genre, ce qui sépare enfin
    Pinctada margaritifera de Margaritifera margaritifera (même nom d'espèce, deux genres) ;
  - ses deux façons de calculer la confiance d'un enfant.

On compare trois façons de descendre, toutes avec abstention sous le seuil :
  actuelle : confiance = probabilité de la catégorie parmi TOUTES celles du niveau (notre modèle) ;
  stricte  : confiance = probabilité renormalisée parmi les seuls enfants du parent choisi
             (descente « dure » du collègue) ;
  douce    : confiance = probabilité du chemin entier, produit des probabilités conditionnelles
             (descente « douce » du collègue : masse du parent x probabilité de l'enfant).

Validation identique au modèle figé : chaque individu mis de côté à tour de rôle (27 fois),
vote = moyenne des probabilités de ses images, 3 grossissements. Embeddings relus dans le cache.

Lancement (racine du projet, dans le conteneur) :
    python scripts/modele_taxonomie_schema.py            # ≈ 1 à 2 minutes
Sortie : data/processed/taxonomie_schema_individus.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from modele_taxonomie_dinov2 import GROSSISSEMENTS, INCONNU, charger_images, classifieur, embeddings

try:
    from conditional_parent_descent import SCHEMA_CHILDREN
except ImportError as e:
    raise SystemExit(f"Impossible d'importer le schéma du collègue (scripts/conditional_parent_descent.py) : {e}")

NIVEAUX = ["classe", "ordre", "famille", "genre", "espece"]
MODES = ["actuelle", "stricte", "douce"]
SEUILS = [0.4, 0.5, 0.6, 0.7]
NSP = "je ne sais pas"


def preparer(df: pd.DataFrame) -> pd.DataFrame:
    """L'espèce n'a de sens qu'avec son genre : étiquette « Genre espece »."""
    df = df.copy()
    connue = (df.espece != INCONNU) & (df.genre != INCONNU)
    df["espece"] = np.where(connue, df.genre + " " + df.espece, INCONNU)
    return df


def enfants(parent_niv: str | None, parent: str | None, niv: str) -> list[str]:
    """Enfants prévus par le schéma du collègue sous le parent choisi (espèces : « Genre espece »)."""
    cle = "ROOT" if parent is None else f"{parent_niv}:{parent}"
    noms = SCHEMA_CHILDREN.get((cle, niv), [])
    return [f"{parent} {n}" for n in noms] if niv == "espece" else list(noms)


def verifier_schema(df: pd.DataFrame) -> None:
    """Chaque lien parent -> enfant des données doit exister dans le schéma."""
    absents = set()
    for haut, bas in zip(NIVEAUX[:-1], NIVEAUX[1:]):
        connu = df[(df[haut] != INCONNU) & (df[bas] != INCONNU)][[haut, bas]].drop_duplicates()
        for h, b in connu.itertuples(index=False):
            if b not in enfants(haut, h, bas):
                absents.add(f"{haut}:{h} -> {b}")
    print("Schéma du collègue : " + ("cohérent avec toutes les étiquettes du CSV" if not absents
                                     else f"liens absents du schéma : {sorted(absents)}"))


# --------------------------------------------------------------------------
# Validation : mêmes probabilités pour les 3 descentes
# --------------------------------------------------------------------------
def valider(df: pd.DataFrame, emb: dict[str, np.ndarray]) -> pd.DataFrame:
    individus = df.groupby("id_individu")[NIVEAUX].first()
    lignes = []
    for ind in individus.index:
        for niv in NIVEAUX:
            probas, classes = [], set()
            for gross, e in emb.items():
                d = df[df.grossissement == gross].reset_index(drop=True)
                appr = ((d.id_individu != ind) & (d[niv] != INCONNU)).to_numpy(dtype=bool)
                test = (d.id_individu == ind).to_numpy(dtype=bool)
                y = d[niv].to_numpy(dtype=object)[appr]
                classes |= set(y)
                if test.sum() == 0:
                    continue
                cl = sorted(set(y))
                if len(cl) == 1:
                    probas.append(pd.DataFrame(np.ones((test.sum(), 1)), columns=cl))
                    continue
                clf = classifieur().fit(e[appr], y)
                probas.append(pd.DataFrame(clf.predict_proba(e[test]), columns=clf.classes_))
            p = pd.concat(probas).fillna(0).mean()
            vrai = individus.loc[ind, niv]
            cas = "inconnu" if vrai == INCONNU else ("déjà vu" if vrai in classes else "jamais vu")
            lignes.append({"id_individu": ind, "niveau": niv, "vrai": vrai, "cas": cas,
                           **{f"p_{c}": v for c, v in p.items()}})
        print(f"  {ind} fait")
    return pd.DataFrame(lignes)


def descendre(res: pd.DataFrame, mode: str, seuil: float) -> pd.DataFrame:
    lignes = []
    for ind, d in res.groupby("id_individu"):
        d = d.set_index("niveau")
        parent, parent_niv, chemin, arret = None, None, 1.0, False
        for niv in NIVEAUX:
            p = d.loc[niv].filter(like="p_").dropna().astype(float)
            p.index = p.index.str[2:]
            cand = [c for c in enfants(parent_niv, parent, niv) if c in p.index]
            if arret or not cand:
                arret, reponse, conf = True, NSP, 0.0
            else:
                pc = p[cand]
                if mode == "actuelle":
                    conf_c = pc
                else:
                    cond = pc / pc.sum() if pc.sum() > 0 else pc
                    conf_c = cond if mode == "stricte" else cond * chemin
                meilleur = conf_c.idxmax()
                conf = float(conf_c.max())
                if conf < seuil:
                    arret, reponse = True, NSP
                else:
                    reponse = meilleur
                    if mode == "douce":
                        chemin = conf
                    parent, parent_niv = meilleur, niv
            lignes.append({"id_individu": ind, "niveau": niv, "vrai": d.loc[niv, "vrai"], "cas": d.loc[niv, "cas"],
                           "reponse": reponse, "confiance": round(conf, 2)})
    return pd.DataFrame(lignes)


def bilan(rep: pd.DataFrame) -> pd.Series:
    out = {}
    for niv in NIVEAUX:
        r = rep[rep.niveau == niv]
        vu, jamais = r[r.cas == "déjà vu"], r[r.cas == "jamais vu"]
        dit = vu[vu.reponse != NSP]
        out[niv] = (f"{len(dit)}/{len(vu)}  {(dit.reponse == dit.vrai).sum()}/{len(dit)}  "
                    f"{(jamais.reponse == NSP).sum()}/{len(jamais)}")
    return pd.Series(out)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--csv", default="data/raw/dataset_nacre_train.csv")
    p.add_argument("--racine", default="data/raw")
    p.add_argument("--cache", default="data/processed")
    p.add_argument("--seuil", type=float, default=0.5)
    a = p.parse_args()

    df = preparer(charger_images(Path(a.csv)))
    df = df[df.grossissement.isin(GROSSISSEMENTS)].reset_index(drop=True)
    verifier_schema(df)
    emb = {g: embeddings(df, g, Path(a.racine) / "micro", Path(a.cache), 448) for g in GROSSISSEMENTS}

    print(f"\nValidation : {df.id_individu.nunique()} individus mis de côté à tour de rôle, niveaux {NIVEAUX}")
    res = valider(df, emb)
    res.to_csv("data/processed/taxonomie_schema_individus.csv", index=False)

    pd.set_option("display.width", 220)
    for s in SEUILS:
        print(f"\n=== Seuil {s} : répond / juste quand il répond / jamais vus : s'abstient ===")
        print(pd.DataFrame({m: bilan(descendre(res, m, s)) for m in MODES}).to_string())

    print(f"\n=== Où les descentes diffèrent (seuil {a.seuil}) : réponse (confiance) ===")
    reps = {m: descendre(res, m, a.seuil).set_index(["id_individu", "niveau"]) for m in MODES}
    t = pd.DataFrame({"vrai": reps["actuelle"].vrai,
                      **{m: r.reponse + " (" + r.confiance.astype(str) + ")" for m, r in reps.items()}})
    diff = (reps["actuelle"].reponse != reps["stricte"].reponse) | (reps["actuelle"].reponse != reps["douce"].reponse)
    print(t[diff].to_string() if diff.any() else "  aucune différence")

    print(f"\n=== Espèce, descente actuelle (seuil {a.seuil}) ===")
    e = reps["actuelle"].xs("espece", level="niveau")
    print(pd.DataFrame({"réponse": e.reponse + " (" + e.confiance.astype(str) + ")", "vrai": e.vrai}).to_string())


if __name__ == "__main__":
    main()
