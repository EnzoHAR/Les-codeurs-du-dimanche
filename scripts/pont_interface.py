# scripts/pont_interface.py : à placer à côté des scripts du modèle
# Repris tel quel du document « Brancher le modèle sur l'interface » (5 décembre 2026).
import time
from pathlib import Path

import joblib
import pandas as pd

from dinov2_explorer import Dino, tout_embedder
from modele_taxonomie_dinov2 import GROSSISSEMENTS
from modele_taxonomie_schema import NIVEAUX, descendre, enfants
from predire_taxonomie import MODELE, MOTIF_GROSS, probabilites

PAQUET = joblib.load(MODELE)        # une seule fois, au démarrage du serveur
DINO = Dino(PAQUET["taille"])       # une seule fois (environ 5 s)


def identifier(chemins: list[str], topk: int = 3) -> dict:
    """Images micro d'UN coquillage -> chemin complet dans l'arbre, sans seuil."""
    t0 = time.time()
    lignes, ignorees = [], []
    for c in map(Path, chemins):
        m = MOTIF_GROSS.search(c.name)
        if m and m.group(1) in GROSSISSEMENTS:
            lignes.append({"id_individu": "coquillage", "nom_image": c.name,
                           "grossissement": m.group(1), "chemin": c})
        else:
            ignorees.append(c.name)
    if not lignes:
        raise ValueError("Aucune image micro nommée « …_200x200.tif », « …_200x500.tif » ou « …_200x1500.tif ».")
    df = pd.DataFrame(lignes)
    vecteurs = tout_embedder(DINO, list(df.chemin), "couleur")
    res = probabilites(df, vecteurs, PAQUET["modeles"]).set_index("niveau")
    chemin = descendre(res.reset_index(), "actuelle", 0.0).set_index("niveau")

    sortie, parent, parent_niv = {}, None, None
    for niv in NIVEAUX:
        p = res.loc[niv].filter(like="p_").dropna().astype(float)
        p.index = p.index.str[2:]
        possibles = p[[c for c in enfants(parent_niv, parent, niv) if c in p.index]].sort_values(ascending=False)
        label = chemin.loc[niv, "reponse"]
        if label == "je ne sais pas":      # l'arbre s'arrête ici (ex. genre des Veneridae)
            sortie[niv] = None
            continue
        sortie[niv] = {"label": label, "p": round(float(possibles.iloc[0]), 4),
                       "alternatives": [{"label": k, "p": round(float(v), 4)}
                                        for k, v in possibles.iloc[1:topk].items()]}
        parent, parent_niv = label, niv
    return {**sortie, "nb_images": len(df),
            "grossissements": df.grossissement.value_counts().to_dict(),
            "images_ignorees": ignorees, "temps_s": round(time.time() - t0, 1)}
