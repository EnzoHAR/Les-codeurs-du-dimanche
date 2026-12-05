"""Étape 5 : rendre les petits modèles robustes à la séance de prise de vue.

Constat de l'étape 3 (test_robustesse.py) : les trois petits modèles retrouvent la famille
de 15 à 16 individus sur 18 sur les images originales, mais seulement 9 à 11 sur 18 quand on
simule « un autre jour ». La couleur suit la lumière du jour, la texture suit la netteté
(le flou pousse tout vers Haliotidae).

Nous essayons deux corrections, dans cet ordre, et nous les mesurons avec EXACTEMENT le même
banc d'essai (mêmes 18 individus, même validation en laissant un individu de côté, mêmes
modifications calibrées sur les vrais écarts entre deux jours) :

  1. Netteté harmonisée : avant de calculer les descripteurs, chaque image est floutée juste
     assez pour descendre à une netteté cible commune (un bas quantile de la netteté des
     images d'entraînement). Une image déjà plus floue que la cible n'est pas touchée (on ne
     sait pas rendre une image plus nette). Option --ecarter : on retire de l'entraînement les
     images nettement plus floues que la cible.
     Toute image qui entre dans le modèle passe par là, y compris les images de test modifiées.

  2. Copies modifiées : à l'entraînement, on ajoute K copies de chaque image, modifiées au
     hasard DANS LES LIMITES des vrais écarts entre deux jours (échelle 1) : luminosité,
     teinte, flou, bruit. Le test, lui, va jusqu'à l'échelle 2 : on vérifie aussi que le
     modèle tient au-delà de ce qu'il a vu.

Quatre configurations comparées, pour chacun des trois modèles (couleur, texture (4a),
texture grossière) :
  A « référence »         comme l'étape 3
  B « netteté harmonisée »  correction 1
  C « copies modifiées »    correction 2
  D « les deux »            1 puis 2

Différence avec test_robustesse.py : ici TOUTES les mesures (entraînement et test) sont
calculées avec les mêmes fonctions, en mémoire, au lieu de lire les caches des étapes 3b/4a
pour l'entraînement. Les chiffres de la configuration A peuvent donc bouger un peu par rapport
à l'étape 3 : c'est la référence à utiliser pour comparer.

Sorties (petites, aucune image copiée) :
  data/processed/robustesse_v2_q<quantile>_k<K>_mesures.csv.gz  (cache des mesures, quelques Mo)
  data/processed/robustesse_v2.csv                               (prédictions)
  figures/images/robustesse_v2.png

Prérequis : decouverte_images_pixels.py (cache mesures_pixels_micro.csv). Les fonctions de
mesure sont importées de test_robustesse.py et decouverte_images_filtres.py, sans les modifier.

Lancement (depuis la racine du projet, dans le conteneur) :
    python scripts/ameliorer_robustesse.py                       (≈ 30 à 60 min la 1re fois)
    python scripts/ameliorer_robustesse.py --jobs 2              (moins de processeurs / mémoire)
    python scripts/ameliorer_robustesse.py --quantile 0.25       (cible de netteté moins basse)
    python scripts/ameliorer_robustesse.py --ecarter             (retirer les zones trop floues)
Une 2e exécution avec les mêmes --quantile et --copies relit le cache et prend 1 à 2 minutes.
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import ndimage as ndi

from test_robustesse import (COTE, COULEUR, GROSS, MARGE, calibrer_flou, centre, charger_centre, ecarts_entre_jours,
                             entrainer, mesures_couleur, mesures_grossieres, mesures_texture, versions)

TEXTE, BLEU, ORANGE, VERT, GRIS = "#2b2b2b", "#257de0", "#f47230", "#2a9d5c", "#9a9a9a"
CONFIGS = ["A référence", "B netteté harmonisée", "C copies modifiées", "D les deux"]
GRIS_POIDS = np.array([0.299, 0.587, 0.114], dtype=np.float32)


# --------------------------------------------------------------------------
# 1. Netteté harmonisée
# --------------------------------------------------------------------------
def nettete_gris(g: np.ndarray) -> float:
    """Même mesure que l'étape 3b (variance du Laplacien), calculée sur une image en gris."""
    c = centre(g).reshape(COTE // 2, 2, COTE // 2, 2).mean(axis=(1, 3))
    return float(ndi.laplace(ndi.gaussian_filter(c, 1)).var())


def harmoniser(rgb: np.ndarray, cible: float) -> tuple[np.ndarray, float, float]:
    """Floute l'image juste assez pour que sa netteté descende à `cible`.

    Renvoie (image, netteté avant, sigma utilisé). Le flou est linéaire : on cherche le bon
    sigma sur l'image en gris (rapide), puis on l'applique aux 3 couleurs.
    """
    g = rgb @ GRIS_POIDS
    avant = nettete_gris(g)
    if avant <= cible:
        return rgb, avant, 0.0
    bas, haut = 0.0, 1.0
    while nettete_gris(ndi.gaussian_filter(g, haut)) > cible and haut < 16:
        bas, haut = haut, haut * 2
    for _ in range(12):  # dichotomie : la netteté baisse quand sigma augmente
        mil = (bas + haut) / 2
        bas, haut = (mil, haut) if nettete_gris(ndi.gaussian_filter(g, mil)) > cible else (bas, mil)
    sigma = (bas + haut) / 2
    return np.clip(ndi.gaussian_filter(rgb, (sigma, sigma, 0)), 0, 255), avant, sigma


# --------------------------------------------------------------------------
# 2. Copies modifiées pour l'entraînement (mêmes formules que versions() de l'étape 3)
# --------------------------------------------------------------------------
def copie_modifiee(rgb: np.ndarray, e: dict, flou_max: float, rng: np.random.Generator) -> np.ndarray:
    """Une copie « autre jour » tirée au hasard, chaque écart dans les limites de l'échelle 1."""
    k_lum, k_teinte = rng.uniform(-1, 1, 2)
    b = rgb * (1 + k_lum * e["gain_lum"])
    t = b.copy()
    t[..., 0] *= 1 + k_teinte * e["gain_rouge"]
    t[..., 2] *= 1 - k_teinte * e["gain_bleu"]
    b = t * (b.mean() / t.mean())
    s = rng.uniform(0, flou_max)
    if s > 0.05:
        b = ndi.gaussian_filter(b, (s, s, 0))
    b = b + rng.normal(0, rng.uniform(0, 3), b.shape)
    return np.clip(b, 0, 255).round()


# --------------------------------------------------------------------------
# 3. Calcul de toutes les mesures d'une image (lancé en parallèle)
# --------------------------------------------------------------------------
def mesures(rgb: np.ndarray) -> dict:
    return {**mesures_couleur(rgb), **mesures_texture(rgb), **mesures_grossieres(rgb)}


def nettete_originale(chemin: str) -> float:
    return nettete_gris(charger_centre(Path(chemin)) @ GRIS_POIDS)


def traiter_image(tache: dict) -> list[dict]:
    rng = np.random.default_rng(tache["graine"])
    rgb = charger_centre(Path(tache["chemin"]))
    base = {"nom_image": tache["nom_image"]}
    lignes = []
    # banc d'essai : 15 versions (originale + modifiées), brutes puis harmonisées
    for nom, v in versions(rgb, tache["e"], tache["flou_px"], rng).items():
        lignes.append({**base, "role": "test", "version": nom, "harmonise": False, "sigma": 0.0, **mesures(v)})
        h, _, s = harmoniser(v, tache["cible"])
        lignes.append({**base, "role": "test", "version": nom, "harmonise": True, "sigma": s, **mesures(h)})
    # copies modifiées pour l'entraînement
    for k in range(tache["copies"]):
        c = copie_modifiee(rgb, tache["e"], tache["flou_px"][1], rng)
        lignes.append({**base, "role": f"copie_{k}", "version": "copie", "harmonise": False, "sigma": 0.0, **mesures(c)})
        h, _, s = harmoniser(c, tache["cible"])
        lignes.append({**base, "role": f"copie_{k}", "version": "copie", "harmonise": True, "sigma": s, **mesures(h)})
    return lignes


def executer(fonction, taches: list, jobs: int, quoi: str) -> list:
    t0, res = time.time(), []
    with ProcessPoolExecutor(max_workers=jobs, mp_context=mp.get_context("fork")) as ex:
        for i, r in enumerate(ex.map(fonction, taches), 1):
            res.append(r)
            if i % 20 == 0 or i == len(taches):
                print(f"  {quoi} : {i}/{len(taches)} images ({time.time() - t0:.0f} s)")
    return res


# --------------------------------------------------------------------------
# 4. Analyse
# --------------------------------------------------------------------------
def donnees_config(mes: pd.DataFrame, config: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Renvoie (entraînement, test) pour une configuration."""
    harm = config[0] in "BD"
    copies = config[0] in "CD"
    d = mes[mes.harmonise == harm]
    test = d[d.role == "test"]
    appr = d[(d.role == "test") & (d.version == "original")]
    if copies:
        appr = pd.concat([appr, d[d.role.str.startswith("copie")]])
    return appr, test


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--racine", default="data/raw")
    p.add_argument("--pixels", default="data/processed/mesures_pixels_micro.csv")
    p.add_argument("--quantile", type=float, default=0.10, help="netteté cible = ce quantile des images originales")
    p.add_argument("--copies", type=int, default=4, help="nombre de copies modifiées par image d'entraînement")
    p.add_argument("--ecarter", action="store_true", help="retirer de l'entraînement les images trop floues")
    p.add_argument("--jobs", type=int, default=min(4, mp.cpu_count()))
    p.add_argument("--sortie", default="data/processed/robustesse_v2.csv")
    p.add_argument("--figure", default="figures/images/robustesse_v2.png")
    a = p.parse_args()
    racine = Path(a.racine) / "micro"

    # --- mêmes images que l'étape 3 : x1500, familles connues avec au moins 2 individus
    pix_tout = pd.read_csv(a.pixels, dtype={"lot": str, "zone": str})
    m = pix_tout[pix_tout.grossissement == GROSS]
    m = m[m.famille != "Inconnu"]
    n_ind = m.groupby("famille").id_individu.nunique()
    m = m[m.famille.isin(n_ind[n_ind >= 2].index)].reset_index(drop=True)
    m = m[[(racine / r.id_individu / r.nom_image).exists() for r in m.itertuples()]].reset_index(drop=True)
    print(f"{len(m)} images x1500, {m.id_individu.nunique()} individus, familles : "
          + ", ".join(f"{f} {n}" for f, n in m.groupby('famille').id_individu.nunique().items()))

    e = ecarts_entre_jours(pix_tout)
    exemples = [charger_centre(racine / r.id_individu / r.nom_image) for r in m.groupby("id_individu").head(1).head(8).itertuples()]
    flou_px = calibrer_flou(exemples, e["rapport_nettete"])
    del exemples

    nom = f"data/processed/robustesse_v2_q{a.quantile:g}_k{a.copies}"
    cache, cache_net = Path(nom + "_mesures.csv.gz"), Path(nom + "_nettete.csv")
    if cache.exists() and cache_net.exists():
        print(f"\nLecture du cache {cache}")
        mes, net = pd.read_csv(cache), pd.read_csv(cache_net)
        cible = float(net.cible.iloc[0])
    else:
        # --- étape 1 : netteté des originales, puis cible commune
        print("\nNetteté des images originales...")
        chemins = [str(racine / r.id_individu / r.nom_image) for r in m.itertuples()]
        net = pd.DataFrame({"nom_image": m.nom_image, "nettete_avant": executer(nettete_originale, chemins, a.jobs, "netteté")})
        cible = float(net.nettete_avant.quantile(a.quantile))
        net["cible"] = cible
        cache.parent.mkdir(parents=True, exist_ok=True)
        net.to_csv(cache_net, index=False)

        # --- étape 2 : toutes les mesures (banc d'essai + copies), brutes et harmonisées
        print(f"\nMesures : 15 versions de test + {a.copies} copies, brutes et harmonisées ({2 * (15 + a.copies)} par image)...")
        taches = [{"chemin": c, "nom_image": n, "graine": i, "e": e, "flou_px": flou_px, "cible": cible, "copies": a.copies}
                  for i, (c, n) in enumerate(zip(chemins, m.nom_image))]
        mes = pd.DataFrame([l for lignes in executer(traiter_image, taches, a.jobs, "mesures") for l in lignes])
        cache.parent.mkdir(parents=True, exist_ok=True)
        mes.to_csv(cache, index=False)
        print(f"Cache écrit : {cache} ({cache.stat().st_size / 1e6:.1f} Mo)")

    mes = mes.merge(m[["nom_image", "id_individu", "famille"]], on="nom_image")
    net = net.merge(m[["nom_image", "id_individu", "famille"]], on="nom_image")

    # --- ce que fait l'harmonisation
    print(f"\n=== 1. Netteté harmonisée : cible = quantile {a.quantile:g} = {cible:.1f} ===")
    net["rapport"] = net.nettete_avant / cible
    print("Netteté des originales divisée par la cible (1 = déjà à la cible, < 1 = plus floue que la cible) :")
    print(net.groupby("famille").rapport.describe(percentiles=[0.1, 0.5, 0.9])[["count", "10%", "50%", "90%"]].round(2).to_string())
    sig = mes[(mes.role == "test") & (mes.version == "original") & mes.harmonise]
    print(f"Flou ajouté aux originales (écart-type en px) : médiane {sig.sigma.median():.2f}, "
          f"90 % des images en dessous de {sig.sigma.quantile(0.9):.2f}")
    seuil_flou = cible / e["rapport_nettete"]
    trop_floues = net[net.nettete_avant < seuil_flou]
    print(f"Images « trop floues » (netteté < cible / {e['rapport_nettete']:.2f}, soit plus d'un « jour » sous la cible) : "
          f"{len(trop_floues)} / {len(net)}")
    if len(trop_floues):
        print("  par individu : " + ", ".join(f"{i} {n}" for i, n in trop_floues.id_individu.value_counts().items()))
    sous_cible = mes[(mes.role == "test") & mes.harmonise & (mes.sigma == 0)].groupby("version").size() / net.shape[0]
    print("Part des images de test restées SOUS la cible après modification (non corrigeables, trop floues) :")
    print("  " + ", ".join(f"{v} {sous_cible.get(v, 0):.0%}" for v in ["original", "flou_x1", "flou_x2", "autre_jour_x1", "autre_jour_x2"]))
    ecart = (mes[mes.harmonise].groupby(["nom_image"]).nettete.agg(lambda v: v.max() / max(v.min(), 1e-9)))
    print(f"Après harmonisation, la mesure « nettete » d'une image varie d'un facteur médian {ecart.median():.2f} "
          f"entre ses versions (avant : {mes[~mes.harmonise].groupby('nom_image').nettete.agg(lambda v: v.max() / max(v.min(), 1e-9)).median():.2f})")

    # --- modèles
    spectre = [c for c in mes.columns if c.startswith("spectre_")]
    modeles = {
        "couleur": COULEUR,
        "texture (4a)": spectre[2:] + [c for c in mes.columns if c.startswith("lbpgros_")]
                        + ["periode_dominante_um", "force_gradient", "coherence"],
        "texture grossière": [c for c in mes.columns if c.startswith("gros_")],
    }
    exclus = set(trop_floues.nom_image) if a.ecarter else set()
    if exclus:
        print(f"\n--ecarter : {len(exclus)} images retirées de l'entraînement (elles restent dans le test)")

    individus = sorted(mes.id_individu.unique())
    lignes = []
    print(f"\nValidation en laissant un individu de côté ({len(individus)} individus, 4 configurations)...")
    for config in CONFIGS:
        appr_tout, test_tout = donnees_config(mes, config)
        for ind in individus:
            appr = appr_tout[(appr_tout.id_individu != ind) & ~appr_tout.nom_image.isin(exclus)]
            test = test_tout[test_tout.id_individu == ind]
            res = test[["id_individu", "famille", "nom_image", "version"]].assign(config=config)
            for mod, cols in modeles.items():
                res[mod] = entrainer(appr, cols).predict(test[cols])
            lignes.append(res)
    res = pd.concat(lignes, ignore_index=True)
    Path(a.sortie).parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(a.sortie, index=False)

    ordre = list(dict.fromkeys(mes[mes.role == "test"].version))
    pd.set_option("display.width", 220)
    n = len(individus)
    vote = (res.groupby(["config", "version", "id_individu"])
            .apply(lambda d: pd.Series({mod: d[mod].value_counts().index[0] == d.famille.iloc[0] for mod in modeles}))
            .groupby(level=[0, 1]).sum())
    for mod in modeles:
        print(f"\n=== Modèle {mod} : individus bien classés (vote des images) sur {n} ===")
        t = vote[mod].unstack("config").loc[ordre, CONFIGS].astype(int)
        print(t.to_string())

    print(f"\n=== Résumé : individus bien classés sur {n} ===")
    resume = vote.loc[(slice(None), ["original", "autre_jour_x1", "autre_jour_x2"]), :].astype(int)
    print(resume.unstack("version").loc[CONFIGS].to_string())

    print("\n=== Vers quelle famille partent les prédictions ? (part des images, modèle texture (4a)) ===")
    for v in ["original", "flou_x1", "autre_jour_x1"]:
        d = res[res.version == v]
        print(f"-- version {v} (familles réelles : "
              + ", ".join(f"{f} {x:.0%}" for f, x in d.famille.value_counts(normalize=True).sort_index().items()) + ")")
        print(pd.crosstab(d.config, d["texture (4a)"], normalize="index").loc[CONFIGS].round(2).to_string())

    # --- figure : une case par modèle, une grappe de barres par configuration
    acc = res.assign(**{mod: res[mod] == res.famille for mod in modeles}) \
             .groupby(["config", "version", "id_individu"])[list(modeles)].mean().groupby(level=[0, 1]).mean()
    montrees = [("original", GRIS, "originales"), ("autre_jour_x1", ORANGE, "« autre jour » x1"),
                ("autre_jour_x2", BLEU, "« autre jour » x2")]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), sharey=True)
    x = np.arange(len(CONFIGS))
    for ax, mod in zip(axes, modeles):
        for k, (v, coul, lab) in enumerate(montrees):
            ax.bar(x + (k - 1) * 0.27, [acc.loc[(c, v), mod] for c in CONFIGS], 0.27, color=coul, label=lab)
        ax.set_xticks(x, [c.split(" ", 1)[1] for c in CONFIGS], rotation=20, ha="right", fontsize=8)
        ax.set_title(f"modèle {mod}", fontsize=10, color=TEXTE)
        ax.set_ylim(0, 1)
        ax.grid(axis="y", color="#e7e7e7")
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].set_ylabel("part des images bien classées")
    axes[0].legend(frameon=False, fontsize=8, loc="lower left")
    fig.suptitle(f"Netteté harmonisée et copies modifiées : même banc d'essai ({n} individus jamais vus)",
                 fontsize=11, fontweight="bold", color=TEXTE)
    fig.tight_layout()
    Path(a.figure).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.figure, dpi=100)
    print(f"\nFigure écrite : {a.figure}\nPrédictions : {a.sortie}")


if __name__ == "__main__":
    main()
