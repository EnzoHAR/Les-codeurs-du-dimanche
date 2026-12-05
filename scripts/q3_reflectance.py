"""Question 3 du sujet : quelles images de réflectance (macro) faut-il garder ?

Deux questions, mesurées sur les 5 individus macro (lot 20) :

A. QUELS ANGLES ? (relu dans le cache HDR de decouverte_macro.py, quelques secondes)
   - Pour chaque angle : à quel point les 5 coquillages se distinguent (écart de couleur moyen
     ΔE entre deux individus, sur le coquillage seulement) et quelle part de la variation
     d'irisation cet angle porte.
   - Avec un sous-ensemble d'angles (tous / 20-60° / 0-30-60-90° / 40-50° / ...), l'indice
     d'irisation retrouve-t-il celui calculé avec les 10 angles ?

B. COMBIEN D'EXPOSITIONS PAR ANGLE ? (relit les TIFF une fois, ~5 min, option --expositions)
   Chaque angle a été photographié 5 à 13 fois avec des vitesses différentes. Référence =
   fusion HDR de toutes les photos. On compare à une fusion avec seulement k photos
   (k = 1, 2, 3, 5), choisies de façon simple et reproductible : la mieux exposée pour k = 1,
   puis des vitesses régulièrement espacées dans la série. Mesures sur le coquillage :
   - part des pixels encore utilisables (ni brûlés ni noirs dans toutes les photos gardées) ;
   - écart de luminance (%) et de couleur (ΔE) avec la référence ;
   - indice d'irisation recalculé avec ces k photos.

Lancement (depuis la racine du projet, dans le conteneur, après decouverte_macro.py) :
    python scripts/q3_reflectance.py                 # partie A seulement
    python scripts/q3_reflectance.py --expositions   # parties A et B
Sorties : data/processed/q3_angles.csv, q3_sous_ensembles.csv, q3_expositions.csv,
          figures/questions/q3_reflectance.png
"""

from __future__ import annotations

import argparse
import itertools
import time
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from decouverte_macro import (M_XYZ, NACRE_ATTENDUE, charger_macro, fusionner, images_par_individu,
                              lab, lire_reduite, masque_coquillage, mesurer)

SOUS_ENSEMBLES = {
    "10 angles (0-90°)": list(range(0, 100, 10)),
    "20-60° (5 angles)": [20, 30, 40, 50, 60],
    "0-30-60-90° (4)": [0, 30, 60, 90],
    "0-20-40-60-80° (5)": [0, 20, 40, 60, 80],
    "30-40-50° (3)": [30, 40, 50],
    "0-50-90° (3)": [0, 50, 90],
    "0-10-90° (3)": [0, 10, 90],
}
K_EXPOSITIONS = [1, 2, 3, 5]
warnings.filterwarnings("ignore", category=RuntimeWarning)  # pixels hors coquillage = NaN, attendu
COULEURS = {"lot20_ind1": "#f47230", "lot20_ind2": "#e8a33d", "lot20_ind3": "#2a9d5c",
            "lot20_ind4": "#257de0", "lot20_ind5": "#8a5cf5"}


# --------------------------------------------------------------------------
# A. Les angles
# --------------------------------------------------------------------------
def analyse_angles(imgs: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    print("\n=== A1. Que montre chaque angle ? ===")
    mes, res, cartes = mesurer(imgs)
    lignes = []
    for angle, g in mes.groupby("angle"):
        g = g.set_index("id_individu")
        paires = [float(np.linalg.norm(g.loc[i, ["L", "a", "b"]].to_numpy(float) - g.loc[j, ["L", "a", "b"]].to_numpy(float)))
                  for i, j in itertools.combinations(g.index, 2)]
        lignes.append({"angle": angle, "ecart_entre_individus_dE": np.mean(paires),
                       "luminance_ormeau": g.loc["lot20_ind5", "luminance"] if "lot20_ind5" in g.index else np.nan,
                       "variete_couleur_ormeau": g.loc["lot20_ind5", "variete_couleur"] if "lot20_ind5" in g.index else np.nan,
                       "variete_couleur_autres": g.drop(index="lot20_ind5", errors="ignore").variete_couleur.mean()})
    ang = pd.DataFrame(lignes).set_index("angle")
    # part de l'irisation portée par chaque angle : écart de couleur de chaque pixel à sa
    # couleur moyenne sur les 10 angles, au carré, moyenné sur les pixels de l'ormeau
    d = imgs["lot20_ind5"] if "lot20_ind5" in imgs else None
    if d is not None:
        m = masque_coquillage(d)
        h, w = m.shape
        angles = sorted(d)
        pile = np.stack([d[a][:h, :w] for a in angles])
        pile[:, ~m] = np.nan
        y_blanc = float(np.nanpercentile(pile @ M_XYZ[1], 99))
        ab = lab(pile, y_blanc)[..., 1:]
        ecart = ab - np.nanmean(ab, axis=(1, 2), keepdims=True)
        ecart = ecart - np.nanmean(ecart, axis=0, keepdims=True)
        part = np.nanmean((ecart ** 2).sum(-1), axis=(1, 2))
        ang["part_irisation_ormeau_%"] = pd.Series(100 * part / part.sum(), index=angles)
    print(ang.round(3).to_string())
    return ang, mes


def analyse_sous_ensembles(imgs: dict) -> pd.DataFrame:
    print("\n=== A2. Avec moins d'angles, retrouve-t-on l'irisation ? ===")
    lignes = []
    for nom, angles in SOUS_ENSEMBLES.items():
        sous = {ind: {a: v for a, v in d.items() if a in angles} for ind, d in imgs.items()}
        _, res, _ = mesurer(sous)
        for ind, r in res.iterrows():
            lignes.append({"angles": nom, "n_angles": len(angles), "id_individu": ind,
                           "irisation": r.irisation, "irisation_p90": r.irisation_p90, "part_irisee": r.part_irisee})
    t = pd.DataFrame(lignes)
    large = t.pivot(index="angles", columns="id_individu", values="irisation_p90").loc[list(SOUS_ENSEMBLES)]
    print("Irisation (90e centile) par individu :")
    print(large.round(2).to_string())
    ref = large.iloc[0]
    print("\nRapport ormeau / plus irisé des 4 autres (plus grand = l'ormeau ressort mieux) :")
    for nom, r in large.iterrows():
        autres = r.drop("lot20_ind5").max()
        print(f"  {nom:22s} {r['lot20_ind5'] / autres:5.1f}   (ordre des individus identique à 10 angles : "
              f"{'oui' if list(r.rank()) == list(ref.rank()) else 'non'})")
    return t


# --------------------------------------------------------------------------
# B. Les expositions
# --------------------------------------------------------------------------
def choisir(serie: list[tuple[np.ndarray, float]], k: int) -> list[tuple[np.ndarray, float]]:
    """k photos : la mieux exposée (k=1), sinon des vitesses régulièrement espacées."""
    serie = sorted(serie, key=lambda s: s[1])
    if k >= len(serie):
        return serie
    if k == 1:
        notes = []
        for x, _ in serie:
            v = x.max(axis=2)
            notes.append(abs(np.median(v[v > 0.05]) - 0.45) + 3 * (v > 0.97).mean() if (v > 0.05).any() else 9)
        return [serie[int(np.argmin(notes))]]
    idx = np.unique(np.round(np.linspace(0, len(serie) - 1, k)).astype(int))
    return [serie[i] for i in idx]


def analyse_expositions(df: pd.DataFrame, racine: Path, sortie_csv: Path) -> pd.DataFrame:
    print(f"\n=== B. Combien d'expositions par angle ? (lecture de {len(df)} TIFF) ===")
    hdr_k = {k: {} for k in ["toutes", *K_EXPOSITIONS]}
    debut = time.time()
    for (ind, angle), g in df.groupby(["id_individu", "angle"]):
        serie = []
        for r in g.itertuples():
            try:
                serie.append((lire_reduite(racine / r.dossier / r.sous_dossier / r.nom_image), r.expo))
            except Exception as e:  # noqa: BLE001
                print(f"    illisible : {r.nom_image} ({type(e).__name__})")
        if not serie:
            continue
        hdr_k["toutes"].setdefault(ind, {})[angle] = fusionner(serie)[0]
        for k in K_EXPOSITIONS:
            hdr_k[k].setdefault(ind, {})[angle] = fusionner(choisir(serie, k))[0]
        print(f"  {ind} {angle:2d}° : {len(serie)} photos ({time.time() - debut:.0f} s)")

    ref = hdr_k["toutes"]
    masques = {ind: masque_coquillage(d) for ind, d in ref.items()}
    y_blanc = float(np.nanpercentile(np.concatenate(
        [(v[:masques[i].shape[0], :masques[i].shape[1]] @ M_XYZ[1])[masques[i]] for i, d in ref.items() for v in d.values()]), 99))
    _, res_ref, _ = mesurer(ref)
    lignes = []
    for k in K_EXPOSITIONS:
        _, res_k, _ = mesurer(hdr_k[k])
        for ind, d in hdr_k[k].items():
            m = masques[ind]
            h, w = m.shape
            couv, err_l, err_c = [], [], []
            for angle, v in d.items():
                r0, r1 = ref[ind][angle][:h, :w][m], v[:h, :w][m]
                ok = ~np.isnan(r1).any(axis=1) & ~np.isnan(r0).any(axis=1)
                couv.append(ok.mean())
                if ok.any():
                    y0, y1 = r0[ok] @ M_XYZ[1], r1[ok] @ M_XYZ[1]
                    err_l.append(np.median(np.abs(y1 - y0) / np.maximum(y0, 1e-6)))
                    err_c.append(np.median(np.linalg.norm(lab(r1[ok], y_blanc) - lab(r0[ok], y_blanc), axis=1)))
            lignes.append({"k_photos": k, "id_individu": ind, "pixels_utilisables": np.mean(couv),
                           "ecart_luminance_%": 100 * np.mean(err_l), "ecart_couleur_dE": np.mean(err_c),
                           "irisation_p90": res_k.loc[ind, "irisation_p90"],
                           "irisation_p90_reference": res_ref.loc[ind, "irisation_p90"]})
    t = pd.DataFrame(lignes)
    t.to_csv(sortie_csv, index=False)
    n_photos = df.groupby(["id_individu", "angle"]).size()
    print(f"\nPhotos par angle dans les données : {n_photos.min()} à {n_photos.max()} "
          f"(médiane {n_photos.median():.0f}), {len(df)} en tout")
    print("\nMoyenne sur les 5 individus :")
    print(t.groupby("k_photos")[["pixels_utilisables", "ecart_luminance_%", "ecart_couleur_dE"]].mean().round(3).to_string())
    print("\nIrisation (90e centile) selon le nombre de photos gardées par angle :")
    large = t.pivot(index="k_photos", columns="id_individu", values="irisation_p90")
    large.loc["toutes"] = t.groupby("id_individu").irisation_p90_reference.first()
    print(large.round(2).to_string())
    return t


# --------------------------------------------------------------------------
def figure(ang: pd.DataFrame, sous: pd.DataFrame, expo: pd.DataFrame | None, sortie: Path) -> None:
    n = 3 if expo is not None else 2
    fig, axes = plt.subplots(1, n, figsize=(5.4 * n, 4.4))
    ax = axes[0]
    ax.bar(ang.index, ang["part_irisation_ormeau_%"], width=7, color="#8a5cf5", alpha=0.8, label="part de l'irisation de l'ormeau (%)")
    ax2 = ax.twinx()
    ax2.plot(ang.index, ang["ecart_entre_individus_dE"], "-o", color="#2b2b2b", label="écart entre individus (ΔE)")
    ax.set(xlabel="angle d'éclairage (°)", ylabel="part de l'irisation (%)", title="Ce que porte chaque angle")
    ax2.set_ylabel("écart de couleur moyen entre individus (ΔE)")
    ax.legend(loc="upper left", fontsize=8)
    ax2.legend(loc="upper right", fontsize=8)

    ax = axes[1]
    large = sous.pivot(index="angles", columns="id_individu", values="irisation_p90").loc[list(SOUS_ENSEMBLES)]
    for ind in large.columns:
        ax.plot(range(len(large)), large[ind], "-o", color=COULEURS.get(ind, "#777"),
                label=f"{ind} (nacre : {NACRE_ATTENDUE.get(ind, '?')})")
    ax.set_xticks(range(len(large)), large.index, rotation=35, ha="right", fontsize=8)
    ax.set(ylabel="irisation (90e centile)", title="Irisation avec moins d'angles")
    ax.legend(fontsize=7)

    if expo is not None:
        ax = axes[2]
        m = expo.groupby("k_photos")[["pixels_utilisables", "ecart_couleur_dE"]].mean()
        ax.plot(m.index, 100 * m.pixels_utilisables, "-o", color="#2a9d5c", label="pixels utilisables (%)")
        ax.set(xlabel="photos gardées par angle", ylabel="pixels du coquillage utilisables (%)",
               title="Combien d'expositions par angle ?", xticks=K_EXPOSITIONS)
        ax2 = ax.twinx()
        ax2.plot(m.index, m.ecart_couleur_dE, "-s", color="#f47230", label="écart de couleur à la référence (ΔE)")
        ax2.set_ylabel("écart de couleur à la fusion complète (ΔE)")
        ax.legend(loc="center right", fontsize=8)
        ax2.legend(loc="upper right", fontsize=8)
    for a in axes:
        a.spines[["top"]].set_visible(False)
    fig.tight_layout()
    sortie.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(sortie, dpi=100)
    plt.close(fig)
    print(f"\nFigure : {sortie}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--csv", default="data/raw/dataset_nacre_train.csv")
    p.add_argument("--racine", default="data/raw")
    p.add_argument("--cache", default="data/processed/macro_hdr_32.npz")
    p.add_argument("--expositions", action="store_true", help="partie B : relit les TIFF (~5 min)")
    a = p.parse_args()
    pd.set_option("display.width", 200)

    if not Path(a.cache).exists():
        raise SystemExit(f"{a.cache} introuvable : lancez d'abord python scripts/decouverte_macro.py")
    z = np.load(a.cache, allow_pickle=False)
    imgs = images_par_individu({k: z[k] for k in z.files})

    ang, _ = analyse_angles(imgs)
    ang.round(4).to_csv("data/processed/q3_angles.csv")
    sous = analyse_sous_ensembles(imgs)
    sous.round(4).to_csv("data/processed/q3_sous_ensembles.csv", index=False)

    expo = None
    if a.expositions:
        expo = analyse_expositions(charger_macro(Path(a.csv)), Path(a.racine), Path("data/processed/q3_expositions.csv"))
    elif Path("data/processed/q3_expositions.csv").exists():
        expo = pd.read_csv("data/processed/q3_expositions.csv")
        print("\n(partie B relue depuis data/processed/q3_expositions.csv)")
    figure(ang, sous, expo, Path("figures/questions/q3_reflectance.png"))


if __name__ == "__main__":
    main()
