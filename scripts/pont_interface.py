# scripts/pont_interface.py : à placer à côté des scripts du modèle
# Repris tel quel du document « Brancher le modèle sur l'interface » (5 décembre 2026).
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from dinov2_explorer import Dino, tout_embedder
from modele_taxonomie_dinov2 import GROSSISSEMENTS as TOUS_GROSSISSEMENTS
from modele_taxonomie_schema import NIVEAUX, descendre, enfants
from predire_taxonomie import MOTIF_GROSS, probabilites

# Deux modèles au choix (réglage « Modèle » de la page Paramètres) :
#   x200   : x200 seul, recommandé (validation : au moins aussi bon que les 3 grossissements)
#   3gross : x200 + x500 + x1500, le premier modèle
FICHIERS = {"x200": Path("models/taxonomie_dinov2.joblib"),
            "3gross": Path("models/taxonomie_dinov2_3grossissements.joblib")}
DEFAUT = "x200"
# chargés une seule fois, au démarrage du serveur (un fichier absent = modèle non proposé)
PAQUETS = {nom: joblib.load(f) for nom, f in FICHIERS.items() if f.exists()}
DINO = Dino(PAQUETS[DEFAUT]["taille"])   # une seule fois (environ 5 s), commun aux deux modèles

# Garde-fou « hors domaine » (scripts/reference_hors_domaine.py) : une image dont la plus proche image
# d'entraînement (même grossissement) est trop peu semblable n'est pas de la nacre -> ignorée.
REFERENCE = Path("models/reference_hors_domaine.npz")
REF = dict(np.load(REFERENCE)) if REFERENCE.exists() else None
if REF is None:
    print(f"ATTENTION : {REFERENCE} absent, pas de garde-fou hors domaine "
          "(lancer python scripts/reference_hors_domaine.py)", flush=True)
HORS_DOMAINE = "Image hors domaine : ce n'est probablement pas une observation de nacre"


def hors_domaine(vecteurs, grossissements_images) -> np.ndarray:
    """True pour chaque image trop éloignée de toutes les images d'entraînement de son grossissement."""
    sortie = np.zeros(len(vecteurs), dtype=bool)
    if REF is None:
        return sortie
    for k, (v, g) in enumerate(zip(vecteurs, grossissements_images)):
        if f"vecteurs_{g}" not in REF:
            continue
        x = np.asarray(v, dtype=np.float32) - REF[f"moyenne_{g}"]
        x /= np.linalg.norm(x) + 1e-12
        sim = float((REF[f"vecteurs_{g}"].astype(np.float32) @ x).max())
        sortie[k] = sim < float(REF[f"seuil_{g}"])
        print(f"  hors domaine ? {g} similarité max {sim:.3f} (seuil {float(REF[f'seuil_{g}']):.3f})"
              + (" -> HORS DOMAINE" if sortie[k] else ""), flush=True)
    return sortie


def grossissements(modele: str) -> list[str]:
    """Grossissements lus par un modèle (les anciens fichiers n'ont pas la clé : 3 grossissements)."""
    return PAQUETS[modele].get("grossissements", TOUS_GROSSISSEMENTS)


def identifier(chemins: list[str], topk: int = 3, modele: str = DEFAUT) -> dict:
    """Images micro d'UN coquillage -> chemin complet dans l'arbre, sans seuil."""
    t0 = time.time()
    if modele not in PAQUETS:
        raise ValueError(f"Modèle inconnu ou absent : {modele} (disponibles : {', '.join(PAQUETS)}).")
    paquet, gross = PAQUETS[modele], grossissements(modele)
    lignes, ignorees = [], []
    for c in map(Path, chemins):
        m = MOTIF_GROSS.search(c.name)
        if m and m.group(1) in gross:
            lignes.append({"id_individu": "coquillage", "nom_image": c.name,
                           "grossissement": m.group(1), "chemin": c})
        else:
            ignorees.append(c.name)
    if not lignes:
        attendus = ", ".join(f"« …_{g}.tif »" for g in gross)
        raise ValueError(f"Aucune image utilisable par le modèle {modele} : il faut des TIFF micro nommés {attendus}.")
    df = pd.DataFrame(lignes)
    vecteurs = tout_embedder(DINO, list(df.chemin), "couleur")
    hors = hors_domaine(vecteurs, list(df.grossissement))
    if hors.any():
        ignorees += [f"{n} (hors domaine)" for n in df.nom_image[hors]]
        if hors.all():
            raise ValueError(HORS_DOMAINE + " : aucune réponse donnée.")
        df, vecteurs = df[~hors].reset_index(drop=True), vecteurs[~hors]
    res = probabilites(df, vecteurs, paquet["modeles"], gross).set_index("niveau")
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
    return {**sortie, "modele": modele, "nb_images": len(df),
            "grossissements": df.grossissement.value_counts().to_dict(),
            "images_ignorees": ignorees, "temps_s": round(time.time() - t0, 1)}
