"""Étape 4a : ce que « voient » les filtres classiques sur les images micro (FFT, LBP, gradients).

Question : un modèle ne regarde pas l'image comme nous ; il la transforme d'abord. Avant de
passer aux réseaux de neurones, nous regardons trois transformations simples et explicables,
toutes calculées en NIVEAUX DE GRIS NORMALISÉS (moyenne 0, écart-type 1) : la couleur et la
luminosité, qui dépendent en partie du jour de prise de vue (étape 3b), ne jouent donc plus.

  FFT (transformée de Fourier) : décompose l'image en motifs répétés de différentes tailles.
      => « spectre radial » : quelle part de l'image est faite de motifs de 1, 2, 5, 10, 30 µm ?
      => « période dominante » en µm (taille typique des plaquettes / stries).
  LBP (Local Binary Pattern) : pour chaque pixel, compare ses 8 voisins à lui-même
      => code de micro-texture (plat, bord, coin, ligne...) ; on garde l'histogramme des codes.
      Calculé à deux échelles : fine (0,19 µm/pixel : surtout le BRUIT du capteur, qui change
      avec le jour) et grossière (image réduite 4 fois, 0,8 µm/pixel : la vraie texture).
  Gradients : direction et force des variations de gris
      => « cohérence » : 0 = pas de direction privilégiée (pavage de plaquettes),
         1 = tout va dans la même direction (stries, lamelles).

Images : x1500 par défaut (≈ 0,19 µm par pixel après réduction de moitié), centre 1024 x 1024.

Analyses :
  A. Part de la variation expliquée (η²) par l'individu, la famille et, À L'INTÉRIEUR d'un
     individu, par le jour (comparé à des jours tirés au hasard), comme à l'étape 3b.
  B. Deviner la famille avec la TEXTURE SEULE (spectre + LBP + gradients), puis avec la couleur
     seule (mesures de l'étape 3b), puis les deux. Validation en laissant un individu de côté.

Sorties :
  data/processed/filtres_micro.csv            une ligne par image (≈ 327 lignes au x1500)
  figures/images/filtres_par_famille.jpg      pour chaque famille : image, FFT, LBP, gradients
  figures/images/spectre_par_famille.png      spectre radial moyen par famille

Prérequis : avoir lancé scripts/decouverte_images_pixels.py (pour la date et la couleur).
Lancement (depuis la racine du projet, dans le conteneur) :
    python scripts/decouverte_images_filtres.py
Options : --grossissement 200x500, --recalculer
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage as ndi

COTE = 1024
UM_PAR_PX = {"200x1500": 20 / 208, "200x500": 20 / 208 * 3, "200x200": 20 / 208 * 7.5}  # avant réduction
# x500 et x200 : échelle déduite du rapport des grossissements (à vérifier sur la barre d'échelle)
BORNES_UM = np.geomspace(0.5, 60, 13)  # 12 classes de taille de motif, de 0,5 à 60 µm
COULEUR = ["luminosite", "contraste", "part_rouge", "part_bleu", "saturation", "nettete"]
TEXTE = "#2b2b2b"


# --------------------------------------------------------------------------
# 1. Les trois filtres
# --------------------------------------------------------------------------
def charger_gris(chemin: Path) -> np.ndarray:
    with Image.open(chemin) as im:
        g = np.asarray(im.convert("L"), dtype=np.float32)
    h, w = g.shape
    g = g[(h - COTE) // 2 : (h + COTE) // 2, (w - COTE) // 2 : (w + COTE) // 2]
    g = g.reshape(COTE // 2, 2, COTE // 2, 2).mean(axis=(1, 3))  # réduction de moitié
    return (g - g.mean()) / (g.std() + 1e-6)  # niveaux de gris normalisés


def fft(g: np.ndarray) -> np.ndarray:
    fen = np.outer(np.hanning(g.shape[0]), np.hanning(g.shape[1]))  # évite les effets de bord
    return np.abs(np.fft.fftshift(np.fft.fft2(g * fen))) ** 2


def spectre_radial(puissance: np.ndarray, um_par_px: float) -> tuple[np.ndarray, float]:
    n = puissance.shape[0]
    y, x = np.indices(puissance.shape) - n // 2
    f = np.hypot(x, y) / n  # fréquence en cycles par pixel
    with np.errstate(divide="ignore"):
        periode = um_par_px / f  # taille du motif en µm
    classes = np.digitize(periode, BORNES_UM) - 1
    ok = (classes >= 0) & (classes < len(BORNES_UM) - 1)
    hist = np.bincount(classes[ok], weights=puissance[ok], minlength=len(BORNES_UM) - 1)
    hist = hist / hist.sum()
    # période dominante : pic du spectre « blanchi » (multiplié par f², sinon les grands motifs gagnent toujours)
    blanchi = puissance * f**2
    blanchi[(periode < 1) | (periode > 40) | ~np.isfinite(periode)] = 0
    return hist, float(periode.flat[np.argmax(blanchi)])


def reduire(g: np.ndarray, k: int) -> np.ndarray:
    n = g.shape[0] // k * k
    return g[:n, :n].reshape(n // k, k, n // k, k).mean(axis=(1, 3))


def lbp(g: np.ndarray) -> np.ndarray:
    """LBP « uniforme » à 8 voisins, rayon 1 : code 0..8 = nombre de voisins plus clairs
    (motifs réguliers), 9 = motif irrégulier (bruit)."""
    c = g[1:-1, 1:-1]
    voisins = [g[0:-2, 0:-2], g[0:-2, 1:-1], g[0:-2, 2:], g[1:-1, 2:],
               g[2:, 2:], g[2:, 1:-1], g[2:, 0:-2], g[1:-1, 0:-2]]
    bits = np.stack([v >= c for v in voisins]).astype(np.int8)
    transitions = np.abs(np.diff(np.concatenate([bits, bits[:1]]), axis=0)).sum(axis=0)
    return np.where(transitions <= 2, bits.sum(axis=0), 9)


def gradients(g: np.ndarray) -> tuple[np.ndarray, float, float]:
    lisse = ndi.gaussian_filter(g, 1)
    gx, gy = ndi.sobel(lisse, axis=1), ndi.sobel(lisse, axis=0)
    jxx, jyy, jxy = (ndi.gaussian_filter(a, 8) for a in (gx * gx, gy * gy, gx * gy))  # tenseur de structure
    coherence = np.sqrt((jxx - jyy) ** 2 + 4 * jxy**2) / (jxx + jyy + 1e-6)
    return np.hypot(gx, gy), float(np.hypot(gx, gy).mean()), float(coherence.mean())


def mesurer(chemin: Path, grossissement: str) -> dict:
    g = charger_gris(chemin)
    hist, periode = spectre_radial(fft(g), UM_PAR_PX[grossissement] * 2)
    codes = lbp(g)
    h_lbp = np.bincount(codes.ravel(), minlength=10) / codes.size
    codes_g = lbp(reduire(g, 4))  # même LBP sur l'image réduite 4 fois (≈ 0,8 µm par pixel)
    h_lbp_g = np.bincount(codes_g.ravel(), minlength=10) / codes_g.size
    _, force, coherence = gradients(g)
    m = {f"spectre_{BORNES_UM[k]:.1f}-{BORNES_UM[k + 1]:.1f}um": v for k, v in enumerate(hist)}
    m.update({f"lbp_{k}": v for k, v in enumerate(h_lbp)})
    m.update({f"lbpgros_{k}": v for k, v in enumerate(h_lbp_g)})
    m.update({"periode_dominante_um": periode, "force_gradient": force, "coherence": coherence})
    return m


# --------------------------------------------------------------------------
# 2. Analyses
# --------------------------------------------------------------------------
def eta2(valeurs: pd.Series, groupes: pd.Series) -> float:
    moy = valeurs.mean()
    totale = ((valeurs - moy) ** 2).sum()
    entre = valeurs.groupby(groupes).agg(lambda s: len(s) * (s.mean() - moy) ** 2).sum()
    return float(entre / totale) if totale > 0 else np.nan


def analyse_variance(m: pd.DataFrame, cols: list[str]) -> None:
    print("\n=== A. Part de la variation expliquée (η²) ===")
    plusieurs = m.groupby("id_individu").date_prise.nunique()
    s = m[m.id_individu.isin(plusieurs[plusieurs > 1].index) & (m.date_prise != "illisible")].copy()
    rng = np.random.default_rng(0)
    melange = s.groupby("id_individu").date_prise.transform(lambda d: rng.permutation(d.values))
    lignes = {}
    for x in cols:
        r = s[x] - s.groupby("id_individu")[x].transform("mean")
        lignes[x] = {"individu": eta2(m[x], m.id_individu), "famille": eta2(m[x], m.famille),
                     "jour (dans l'individu)": eta2(r, s.id_individu + s.date_prise),
                     "jour au hasard": eta2(r, s.id_individu + melange)}
    print(pd.DataFrame(lignes).T.round(2).to_string())
    print("Lecture : on veut une texture qui varie avec la FAMILLE et pas avec le JOUR"
          " (colonne « jour » proche de « jour au hasard »).")


def predire(m: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    res = []
    for ind in m.id_individu.unique():
        test = m.id_individu == ind
        modele = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=0.5, class_weight="balanced"))
        modele.fit(m.loc[~test, cols], m.loc[~test, "famille"])
        res.append(pd.DataFrame({"id_individu": ind, "famille": m.loc[test, "famille"].values,
                                 "prediction": modele.predict(m.loc[test, cols])}))
    p = pd.concat(res)
    p["ok"] = p.famille == p.prediction
    return p.groupby("id_individu").agg(famille=("famille", "first"),
                                        prediction=("prediction", lambda x: x.value_counts().index[0]),
                                        bonnes_images=("ok", "mean"))


def analyse_prediction(m: pd.DataFrame, texture: list[str], seulement_texture: bool = False) -> None:
    s = m[m.famille != "Inconnu"].dropna(subset=COULEUR)
    n_ind = s.groupby("famille").id_individu.nunique()
    s = s[s.famille.isin(n_ind[n_ind >= 2].index)]
    print(f"\n=== B. Deviner la famille (individu laissé de côté) : {s.id_individu.nunique()} individus,"
          f" familles { {k: int(v) for k, v in n_ind[n_ind >= 2].items()} } ===")
    tableau = {}
    essais = [("texture seule", texture)]
    if not seulement_texture:
        essais += [("couleur seule", COULEUR), ("texture + couleur", texture + COULEUR)]
    for nom, cols in essais:
        v = predire(s, cols)
        tableau[nom] = v.prediction
        print(f"{nom:18s} : bonne famille pour {(v.famille == v.prediction).sum()} individus sur {len(v)}"
              f" ({v.bonnes_images.mean():.2f} des images en moyenne)")
    t = pd.DataFrame(tableau)
    t.insert(0, "famille", s.groupby("id_individu").famille.first())
    print(t.to_string())


# --------------------------------------------------------------------------
# 3. Figures
# --------------------------------------------------------------------------
def planche(m: pd.DataFrame, racine: Path, sortie: Path) -> None:
    choix = m.sort_values("nom_image").groupby("famille_affichee").head(1).sort_values("famille_affichee")
    fig, axes = plt.subplots(len(choix), 4, figsize=(9, 2.3 * len(choix)))
    for ligne, r in zip(np.atleast_2d(axes), choix.itertuples(index=False)):
        g = charger_gris(racine / "micro" / r.id_individu / r.nom_image)
        p = np.log(fft(g) + 1e-3)
        c = p.shape[0] // 2
        k = p.shape[0] // 6  # on zoome sur les basses fréquences (motifs > ~1 µm)
        mag, _, _ = gradients(g)
        for ax, img, titre, cmap in [
            (ligne[0], g, f"{r.famille_affichee}\n{r.id_individu}", "gray"),
            (ligne[1], p[c - k : c + k, c - k : c + k], f"FFT (période {r.periode_dominante_um:.1f} µm)", "magma"),
            (ligne[2], lbp(reduire(g, 4)), "LBP grossier (0,8 µm/px)", "tab10"),
            (ligne[3], mag, f"gradients (cohérence {r.coherence:.2f})", "viridis"),
        ]:
            if cmap == "tab10":  # codes LBP : couleurs franches, sans lissage
                ax.imshow(img, cmap=cmap, vmin=0, vmax=9, interpolation="nearest")
            else:
                ax.imshow(img, cmap=cmap, vmin=np.percentile(img, 1), vmax=np.percentile(img, 99))
            ax.set_title(titre, fontsize=7, color=TEXTE)
            ax.axis("off")
    fig.tight_layout()
    sortie.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(sortie, dpi=80, pil_kwargs={"quality": 80})
    plt.close(fig)
    print(f"\nPlanche écrite : {sortie}")


def figure_spectre(m: pd.DataFrame, cols: list[str], sortie: Path) -> None:
    centres = np.sqrt(BORNES_UM[:-1] * BORNES_UM[1:])
    fig, ax = plt.subplots(figsize=(8, 4))
    for fam, s in m.groupby("famille_affichee"):
        ind = s.groupby("id_individu")[cols].median()
        ax.plot(centres, ind.median().values, marker="o", ms=3, label=f"{fam} ({len(ind)} ind.)")
    ax.set_xscale("log")
    ax.set_xlabel("taille du motif (µm)")
    ax.set_ylabel("part de l'énergie de l'image")
    ax.set_title("Spectre radial (FFT) par famille, niveaux de gris normalisés", fontsize=10,
                 fontweight="bold", color=TEXTE)
    ax.legend(fontsize=7, frameon=False)
    ax.grid(color="#e7e7e7")
    for s_ in ("top", "right"):
        ax.spines[s_].set_visible(False)
    fig.tight_layout()
    fig.savefig(sortie, dpi=100)
    plt.close(fig)
    print(f"Figure écrite : {sortie}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--csv", default="data/raw/dataset_nacre_train.csv")
    p.add_argument("--racine", default="data/raw")
    p.add_argument("--pixels", default="data/processed/mesures_pixels_micro.csv", help="cache de l'étape 3b")
    p.add_argument("--cache", default="data/processed/filtres_micro.csv")
    p.add_argument("--planche", default="figures/images/filtres_par_famille.jpg")
    p.add_argument("--figure", default="figures/images/spectre_par_famille.png")
    p.add_argument("--grossissement", default="200x1500")
    p.add_argument("--recalculer", action="store_true")
    a = p.parse_args()

    pix = pd.read_csv(a.pixels, dtype={"lot": str, "zone": str})
    pix = pix[pix.grossissement == a.grossissement]
    cache = Path(a.cache.replace(".csv", f"_{a.grossissement}.csv"))
    f = pd.read_csv(cache) if cache.exists() and not a.recalculer else None
    if f is not None and "lbpgros_9" in f.columns:
        print(f"Cache relu : {cache} ({len(f)} images)")
    else:
        print(f"Calcul des filtres sur {len(pix)} images {a.grossissement}...")
        lignes, t0 = [], time.time()
        for i, r in enumerate(pix.itertuples(index=False), 1):
            lignes.append({"nom_image": r.nom_image, **mesurer(Path(a.racine) / "micro" / r.id_individu / r.nom_image,
                                                                a.grossissement)})
            if i % 50 == 0:
                print(f"  {i}/{len(pix)} images ({time.time() - t0:.0f} s)")
        f = pd.DataFrame(lignes)
        cache.parent.mkdir(parents=True, exist_ok=True)
        f.to_csv(cache, index=False)
        print(f"Cache écrit : {cache}")

    m = pix.merge(f, on="nom_image")
    m["famille_affichee"] = np.where(m.famille == "Inconnu", m.ordre + " (famille inconnue)", m.famille)
    spectre = [c for c in f.columns if c.startswith("spectre_")]
    lbp_fin = [c for c in f.columns if c.startswith("lbp_")]
    lbp_gros = [c for c in f.columns if c.startswith("lbpgros_")]
    texture = spectre + lbp_fin + lbp_gros + ["periode_dominante_um", "force_gradient", "coherence"]

    pd.set_option("display.width", 200)
    print("\nMédiane par famille (un individu = une médiane, puis médiane des individus) :")
    resume = m.groupby(["famille_affichee", "id_individu"])[["periode_dominante_um", "coherence", "force_gradient", "lbp_9"]].median()
    print(resume.groupby(level=0).median().round(3).to_string())
    analyse_variance(m, ["periode_dominante_um", "coherence", "force_gradient", "lbp_9", "lbp_4",
                         "lbpgros_9", "lbpgros_4", "lbpgros_8"] + spectre[:9])
    analyse_prediction(m, texture)
    print("\nSans les descripteurs les plus sensibles au jour (LBP fin, motifs < 1 µm) :")
    robuste = [c for c in texture if c not in lbp_fin and c not in spectre[:2]]
    analyse_prediction(m, robuste, seulement_texture=True)
    figure_spectre(m, spectre, Path(a.figure))
    planche(m, Path(a.racine), Path(a.planche))


if __name__ == "__main__":
    main()
