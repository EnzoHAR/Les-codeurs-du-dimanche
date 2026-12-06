"""Seuil appliqué à la certitude DU RANG ou à la certitude CUMULÉE : combien de réponses perd-on ?

L'interface Iris affiche, à chaque rang, la certitude du rang (probabilité de la catégorie parmi toutes
celles du rang, descente « actuelle » du modèle figé). On envisage d'afficher plutôt la certitude
cumulée : le produit des certitudes des rangs déjà franchis (classe x ordre x famille ...).

Deux règles d'arrêt, même chemin dans l'arbre (à chaque rang, l'enfant le plus probable) :
  rang   : on s'arrête au premier rang dont la certitude est sous le seuil (modèle figé) ;
  cumul  : on s'arrête au premier rang dont la certitude cumulée est sous le seuil.

Même validation que le modèle figé : 28 individus, chacun mis de côté à tour de rôle, vote = moyenne
des probabilités des images, pour les deux modèles (x200 seul, 3 grossissements). Réutilise les
probabilités de q2_grossissements.py (data/processed/q2_probas_images.csv.gz) si elles existent.
Analyse seulement : les modèles figés et l'interface ne changent pas.

Lancement (racine du projet, dans le conteneur) :
    python scripts/seuil_cumule.py          # ≈ 1 à 2 minutes la première fois
Sorties : data/processed/seuil_cumule_bilan.csv, data/processed/seuil_cumule_balayage.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from modele_taxonomie_dinov2 import GROSSISSEMENTS, charger_images, embeddings
from modele_taxonomie_schema import NIVEAUX, NSP, enfants, preparer
from q2_grossissements import cas_par_individu, probas_images, vote

MODELES = {"x200 seul": lambda d: d.grossissement == "x200",
           "3 grossissements": lambda d: d.grossissement.notna()}


def chemin(res: pd.DataFrame) -> pd.DataFrame:
    """Chemin de la descente sans seuil : à chaque rang, l'enfant le plus probable (certitude du rang)."""
    lignes = []
    for ind, d in res.groupby("id_individu"):
        d = d.set_index("niveau")
        parent, parent_niv, cumul, fin = None, None, 1.0, False
        for niv in NIVEAUX:
            p = d.loc[niv].filter(like="p_").dropna().astype(float)
            p.index = p.index.str[2:]
            cand = [c for c in enfants(parent_niv, parent, niv) if c in p.index]
            if fin or not cand:
                fin, label, conf = True, None, np.nan
            else:
                label, conf = p[cand].idxmax(), float(p[cand].max())
                cumul *= conf
                parent, parent_niv = label, niv
            lignes.append({"id_individu": ind, "niveau": niv, "vrai": d.loc[niv, "vrai"], "cas": d.loc[niv, "cas"],
                           "label": label, "rang": conf, "cumul": cumul if label is not None else np.nan})
    return pd.DataFrame(lignes)


def appliquer(ch: pd.DataFrame, regle: str, seuil: float) -> pd.DataFrame:
    """Réponse à chaque rang : dès qu'un rang est sous le seuil, lui et ceux du dessous -> je ne sais pas."""
    out = ch.copy()
    rep = []
    for _, d in out.groupby("id_individu", sort=False):
        arret = False
        for _, r in d.iterrows():
            arret = arret or r.label is None or not (r[regle] >= seuil)
            rep.append(NSP if arret else r.label)
    out["reponse"] = rep
    return out


def bilan(rep: pd.DataFrame) -> dict:
    out = {}
    for niv in NIVEAUX:
        r = rep[rep.niveau == niv]
        vu, jamais, inc = r[r.cas == "déjà vu"], r[r.cas == "jamais vu"], r[r.cas == "inconnu"]
        dit = vu[vu.reponse != NSP]
        out[niv] = {"vus": len(vu), "repond": len(dit), "juste": int((dit.reponse == dit.vrai).sum()),
                    "jamais_vus": len(jamais), "jamais_vus_abstient": int((jamais.reponse == NSP).sum()),
                    "inconnus_propose": int((inc.reponse != NSP).sum())}
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--csv", default="data/raw/dataset_nacre_train_complet.csv")
    p.add_argument("--racine", default="data/raw")
    p.add_argument("--cache", default="data/processed")
    p.add_argument("--seuil", type=float, default=0.5)
    a = p.parse_args()

    df = preparer(charger_images(Path(a.csv)))
    df = df[df.grossissement.isin(GROSSISSEMENTS)].reset_index(drop=True)
    df["zone"] = df.nom_image.str.extract(r"_(\d+)_200x\d+\.tif$", expand=False)
    cas = cas_par_individu(df)
    fichier = Path(a.cache) / "q2_probas_images.csv.gz"
    if fichier.exists():
        pi = pd.read_csv(fichier)
        print(f"Probabilités relues : {fichier}")
    else:
        emb = {g: embeddings(df, g, Path(a.racine) / "micro", Path(a.cache), 448) for g in GROSSISSEMENTS}
        pi = probas_images(df, emb)
        pi.to_csv(fichier, index=False)

    pd.set_option("display.width", 220)
    lignes, balayage, chemins = [], [], {}
    for nom, garder in MODELES.items():
        ch = chemin(vote(pi, cas, garder))
        chemins[nom] = ch
        for regle in ("rang", "cumul"):
            for niv, v in bilan(appliquer(ch, regle, a.seuil)).items():
                lignes.append({"modele": nom, "regle": regle, "niveau": niv, **v})
        for s in np.round(np.arange(0.05, 0.96, 0.05), 2):
            for regle in ("rang", "cumul"):
                b = bilan(appliquer(ch, regle, s))
                balayage.append({"modele": nom, "regle": regle, "seuil": s,
                                 "repond": sum(v["repond"] for v in b.values()),
                                 "faux": sum(v["repond"] - v["juste"] for v in b.values()),
                                 "jamais_vus_abstient": sum(v["jamais_vus_abstient"] for v in b.values()),
                                 "jamais_vus": sum(v["jamais_vus"] for v in b.values()),
                                 **{f"repond_{n}": b[n]["repond"] for n in NIVEAUX}})
    t = pd.DataFrame(lignes)
    t.to_csv(Path(a.cache) / "seuil_cumule_bilan.csv", index=False)
    bal = pd.DataFrame(balayage)
    bal.to_csv(Path(a.cache) / "seuil_cumule_balayage.csv", index=False)

    print(f"\n=== Seuil {a.seuil} : répond / juste (individus « déjà vus ») ; jamais vus : s'abstient ===")
    t["txt"] = (t.repond.astype(str) + "/" + t.vus.astype(str) + " rep, " + t.juste.astype(str) + " justes ; "
                + t.jamais_vus_abstient.astype(str) + "/" + t.jamais_vus.astype(str))
    print(t.pivot_table(index=["modele", "niveau"], columns="regle", values="txt", aggfunc="first", sort=False).to_string())

    print("\n=== Balayage du seuil (toutes réponses, tous rangs, individus « déjà vus ») ===")
    print(bal.to_string(index=False))

    print(f"\n=== Réponses perdues avec le cumul au seuil {a.seuil} (données par « rang », retirées par « cumul ») ===")
    for nom, ch in chemins.items():
        r1 = appliquer(ch, "rang", a.seuil).set_index(["id_individu", "niveau"])
        r2 = appliquer(ch, "cumul", a.seuil).set_index(["id_individu", "niveau"])
        perdu = (r1.reponse != NSP) & (r2.reponse == NSP)
        x = r1[perdu].assign(juste=lambda d: d.reponse == d.vrai, rang=lambda d: d.rang.round(2), cumul=lambda d: d.cumul.round(2))
        print(f"-- {nom} : {perdu.sum()} réponses perdues --")
        print(x[["vrai", "cas", "reponse", "juste", "rang", "cumul"]].to_string() if len(x) else "  aucune")


if __name__ == "__main__":
    main()
