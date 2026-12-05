"""Étape 3 : test de robustesse. Si on photographie la même coquille « un autre jour »,
le modèle donne-t-il toujours la même famille ?

Idée de départ (Mariam) : modifier légèrement des images et regarder si le modèle les
reconnaît encore. Si un modèle s'appuie sur les conditions de prise de vue (lumière, teinte,
netteté) plutôt que sur la coquille, ses réponses vont changer.

Version 2 (après le premier essai sur le lot 11 seul) :
  - on teste TOUTES les familles (--tous par défaut) : sur une seule famille, une modification
    qui « rapproche » les images de cette famille fait croire à de la robustesse (le flou et
    le bleu rapprochaient tout des Veneridae) ;
  - le flou est maintenant CALIBRÉ comme le reste : sa force est choisie pour faire baisser la
    netteté autant qu'elle varie réellement entre deux jours d'un même individu ;
  - un 3e modèle, « texture grossière », calculé uniquement sur l'image réduite 4 fois
    (≈ 0,8 µm par pixel) : il ignore les détails fins, qui dépendent de la mise au point.

Trois petits modèles (régression logistique), comparés :
  « couleur »            les 6 mesures de l'étape 3b
  « texture (4a) »       les descripteurs de l'étape 4a sans LBP fin ni motifs < 1 µm
  « texture grossière »  spectre des motifs de 2 à 60 µm, LBP et cohérence sur l'image réduite 4 fois

Pour chaque individu testé : on entraîne SANS lui, puis on lui présente ses images x1500
originales et modifiées (échelle 1 = écart réel entre deux jours, échelle 2 = double).

Sorties :
  data/processed/robustesse.csv, data/processed/texture_grossiere_200x1500.csv (cache)
  figures/images/robustesse.png

Prérequis : avoir lancé decouverte_images_pixels.py et decouverte_images_filtres.py.
Lancement (depuis la racine du projet, dans le conteneur), 10 à 20 minutes :
    python scripts/test_robustesse.py                 (les 18 individus des 3 familles)
    python scripts/test_robustesse.py --lot11         (seulement les 5 Veneridae, plus rapide)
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
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from decouverte_images_filtres import BORNES_UM, COTE, UM_PAR_PX, fft, gradients, lbp, reduire, spectre_radial

GROSS = "200x1500"
COULEUR = ["luminosite", "contraste", "part_rouge", "part_bleu", "saturation", "nettete"]
BORNES_GROS = np.geomspace(2, 60, 9)  # 8 classes de taille de motif, de 2 à 60 µm
TEXTE, BLEU, ORANGE, VERT = "#2b2b2b", "#257de0", "#f47230", "#2a9d5c"
MARGE = 32  # pixels gardés autour du centre pour que le flou n'ait pas d'effet de bord


# --------------------------------------------------------------------------
# 1. Mesures sur une image en mémoire (mêmes calculs que les étapes 3b et 4a)
# --------------------------------------------------------------------------
def centre(a: np.ndarray) -> np.ndarray:
    h, w = a.shape[:2]
    return a[(h - COTE) // 2 : (h + COTE) // 2, (w - COTE) // 2 : (w + COTE) // 2]


def mesures_couleur(rgb: np.ndarray) -> dict:
    c = centre(rgb).reshape(COTE // 2, 2, COTE // 2, 2, 3).mean(axis=(1, 3))
    gris = c @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    somme = c.sum(axis=2) + 1e-6
    mx, mn = c.max(axis=2), c.min(axis=2)
    return {"luminosite": float(gris.mean()), "contraste": float(gris.std()),
            "part_rouge": float((c[..., 0] / somme).mean()), "part_bleu": float((c[..., 2] / somme).mean()),
            "saturation": float(((mx - mn) / (mx + 1e-6)).mean()),
            "nettete": float(ndi.laplace(ndi.gaussian_filter(gris, 1)).var())}


def gris_norm(rgb: np.ndarray) -> np.ndarray:
    g = np.asarray(Image.fromarray(rgb.astype(np.uint8)).convert("L"), dtype=np.float32)  # même gris que PIL
    g = centre(g).reshape(COTE // 2, 2, COTE // 2, 2).mean(axis=(1, 3))
    return (g - g.mean()) / (g.std() + 1e-6)


def mesures_texture(rgb: np.ndarray) -> dict:
    g = gris_norm(rgb)
    hist, periode = spectre_radial(fft(g), UM_PAR_PX[GROSS] * 2)
    codes_g = lbp(reduire(g, 4))
    _, force, coherence = gradients(g)
    m = {f"spectre_{BORNES_UM[k]:.1f}-{BORNES_UM[k + 1]:.1f}um": v for k, v in enumerate(hist)}
    m.update({f"lbpgros_{k}": v for k, v in enumerate(np.bincount(codes_g.ravel(), minlength=10) / codes_g.size)})
    m.update({"periode_dominante_um": periode, "force_gradient": force, "coherence": coherence})
    return m


def mesures_grossieres(rgb: np.ndarray) -> dict:
    """Texture calculée seulement sur l'image réduite 4 fois (≈ 0,77 µm par pixel)."""
    g = reduire(gris_norm(rgb), 2)  # 1024 -> 512 (déjà fait) -> 256 px
    g = (g - g.mean()) / (g.std() + 1e-6)
    um_px = UM_PAR_PX[GROSS] * 4
    p = fft(g)
    n = p.shape[0]
    y, x = np.indices(p.shape) - n // 2
    with np.errstate(divide="ignore"):
        periode = um_px / (np.hypot(x, y) / n)
    classes = np.digitize(periode, BORNES_GROS) - 1
    ok = (classes >= 0) & (classes < len(BORNES_GROS) - 1)
    hist = np.bincount(classes[ok], weights=p[ok], minlength=len(BORNES_GROS) - 1)
    hist = hist / hist.sum()  # normalisé sur les motifs de 2 à 60 µm seulement
    codes = lbp(g)
    lisse = ndi.gaussian_filter(g, 1)
    gx, gy = ndi.sobel(lisse, axis=1), ndi.sobel(lisse, axis=0)
    jxx, jyy, jxy = (ndi.gaussian_filter(a, 3) for a in (gx * gx, gy * gy, gx * gy))
    coherence = np.sqrt((jxx - jyy) ** 2 + 4 * jxy**2) / (jxx + jyy + 1e-6)
    m = {f"gros_spectre_{BORNES_GROS[k]:.0f}-{BORNES_GROS[k + 1]:.0f}um": v for k, v in enumerate(hist)}
    m.update({f"gros_lbp_{k}": v for k, v in enumerate(np.bincount(codes.ravel(), minlength=10) / codes.size)})
    m["gros_coherence"] = float(coherence.mean())
    return m


def charger_centre(chemin: Path) -> np.ndarray:
    with Image.open(chemin) as im:
        rgb = np.asarray(im.convert("RGB"), dtype=np.float32)
    h, w = rgb.shape[:2]
    c = COTE + 2 * MARGE
    return rgb[(h - c) // 2 : (h + c) // 2, (w - c) // 2 : (w + c) // 2]


# --------------------------------------------------------------------------
# 2. Taille réaliste des modifications (écarts entre deux jours d'un même individu)
# --------------------------------------------------------------------------
def ecarts_entre_jours(pix: pd.DataFrame) -> dict:
    s = pix[pix.date_prise != "illisible"]
    cols = ["luminosite", "part_rouge", "part_bleu", "nettete"]
    med = s.groupby(["id_individu", "grossissement", "date_prise"])[cols].median()
    n_jours = med.groupby(level=[0, 1]).size()
    ecart = med.groupby(level=[0, 1]).agg(lambda v: v.max() - v.min())[n_jours > 1]
    rapport_net = (med.nettete.groupby(level=[0, 1]).max() / med.nettete.groupby(level=[0, 1]).min())[n_jours > 1]
    if ecart.empty:
        raise SystemExit("Aucun individu photographié sur plusieurs jours : impossible de mesurer l'écart.")
    typ, ref = ecart.median(), s[cols].median()
    out = {"gain_lum": float(typ.luminosite / ref.luminosite), "gain_rouge": float(typ.part_rouge / ref.part_rouge),
           "gain_bleu": float(typ.part_bleu / ref.part_bleu), "rapport_nettete": float(rapport_net.median())}
    print(f"Écart typique entre deux jours d'un même individu ({len(ecart)} couples individu-grossissement) :"
          f"\n  luminosité {typ.luminosite:.1f} niveaux (×{1 + out['gain_lum']:.3f}), part de rouge {typ.part_rouge:.4f},"
          f" part de bleu {typ.part_bleu:.4f}, netteté divisée par {out['rapport_nettete']:.2f}")
    return out


def calibrer_flou(images: list[np.ndarray], rapport: float) -> dict[int, float]:
    """Choisit la force du flou qui divise la netteté par `rapport` (échelle 1) et `rapport`² (échelle 2)."""
    sigmas = np.linspace(0.2, 4, 39)
    effet = np.array([np.median([mesures_couleur(np.clip(ndi.gaussian_filter(a, (s, s, 0)), 0, 255))["nettete"]
                                 / mesures_couleur(a)["nettete"] for a in images]) for s in sigmas])
    choix = {k: float(sigmas[np.argmin(np.abs(effet - 1 / rapport**k))]) for k in (1, 2)}
    print(f"  flou calibré : écart-type {choix[1]:.1f} px (échelle 1), {choix[2]:.1f} px (échelle 2)")
    return choix


def versions(rgb: np.ndarray, e: dict, flou_px: dict, rng: np.random.Generator) -> dict[str, np.ndarray]:
    def lum(a, k):
        return a * (1 + k * e["gain_lum"])

    def teinte(a, k):  # k > 0 : plus chaud (plus de rouge, moins de bleu)
        b = a.copy()
        b[..., 0] *= 1 + k * e["gain_rouge"]
        b[..., 2] *= 1 - k * e["gain_bleu"]
        return b * (a.mean() / b.mean())

    def flou(a, k):
        return ndi.gaussian_filter(a, sigma=(flou_px[k], flou_px[k], 0))

    def bruit(a, k):
        return a + rng.normal(0, 3 * k, a.shape)

    v = {"original": rgb}
    for k in (1, 2):
        v[f"plus_clair_x{k}"] = lum(rgb, k)
        v[f"plus_sombre_x{k}"] = lum(rgb, -k)
        v[f"plus_chaud_x{k}"] = teinte(rgb, k)
        v[f"plus_froid_x{k}"] = teinte(rgb, -k)
        v[f"flou_x{k}"] = flou(rgb, k)
        v[f"bruit_x{k}"] = bruit(rgb, k)
        v[f"autre_jour_x{k}"] = bruit(flou(teinte(lum(rgb, k), -k), k), k)
    return {n: np.clip(a, 0, 255).round() for n, a in v.items()}


# --------------------------------------------------------------------------
# 3. Le test
# --------------------------------------------------------------------------
def entrainer(donnees: pd.DataFrame, cols: list[str]):
    modele = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=0.5, class_weight="balanced"))
    return modele.fit(donnees[cols], donnees.famille)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--racine", default="data/raw")
    p.add_argument("--pixels", default="data/processed/mesures_pixels_micro.csv")
    p.add_argument("--filtres", default="data/processed/filtres_micro_200x1500.csv")
    p.add_argument("--cache_gros", default="data/processed/texture_grossiere_200x1500.csv")
    p.add_argument("--sortie", default="data/processed/robustesse.csv")
    p.add_argument("--figure", default="figures/images/robustesse.png")
    p.add_argument("--lot11", action="store_true", help="tester seulement les 5 Veneridae du lot 11")
    a = p.parse_args()
    racine = Path(a.racine) / "micro"

    pix_tout = pd.read_csv(a.pixels, dtype={"lot": str, "zone": str})
    m = pix_tout[pix_tout.grossissement == GROSS].merge(pd.read_csv(a.filtres), on="nom_image")
    m = m[m.famille != "Inconnu"]
    n_ind = m.groupby("famille").id_individu.nunique()
    m = m[m.famille.isin(n_ind[n_ind >= 2].index)].reset_index(drop=True)

    cache = Path(a.cache_gros)
    if cache.exists():
        gros = pd.read_csv(cache)
    else:
        print(f"Calcul de la texture grossière sur {len(m)} images (une seule fois)...")
        gros = pd.DataFrame([{"nom_image": r.nom_image, **mesures_grossieres(charger_centre(racine / r.id_individu / r.nom_image))}
                             for r in m.itertuples(index=False)])
        cache.parent.mkdir(parents=True, exist_ok=True)
        gros.to_csv(cache, index=False)
    m = m.merge(gros, on="nom_image")

    spectre = [c for c in m.columns if c.startswith("spectre_")]
    modeles = {
        "couleur": COULEUR,
        "texture (4a)": spectre[2:] + [c for c in m.columns if c.startswith("lbpgros_")]
                        + ["periode_dominante_um", "force_gradient", "coherence"],
        "texture grossière": [c for c in m.columns if c.startswith("gros_")],
    }

    e = ecarts_entre_jours(pix_tout)
    exemples = [charger_centre(racine / r.id_individu / r.nom_image) for r in m.groupby("id_individu").head(1).head(8).itertuples()]
    flou_px = calibrer_flou(exemples, e["rapport_nettete"])

    testes = sorted(i for i in m.id_individu.unique() if i.startswith("lot11")) if a.lot11 else sorted(m.id_individu.unique())
    print(f"\nIndividus testés : {len(testes)}")
    rng = np.random.default_rng(0)
    lignes, t0 = [], time.time()
    for ind in testes:
        appr = m[m.id_individu != ind]
        entraines = {nom: entrainer(appr, cols) for nom, cols in modeles.items()}
        famille = m[m.id_individu == ind].famille.iloc[0]
        for r in m[m.id_individu == ind].itertuples(index=False):
            for nom, rgb in versions(charger_centre(racine / ind / r.nom_image), e, flou_px, rng).items():
                x = {**mesures_couleur(rgb), **mesures_texture(rgb), **mesures_grossieres(rgb)}
                x = pd.DataFrame([x])
                ligne = {"id_individu": ind, "famille": famille, "nom_image": r.nom_image, "version": nom}
                for mod, cols in modeles.items():
                    ligne[mod] = entraines[mod].predict(x[cols])[0]
                lignes.append(ligne)
        print(f"  {ind} ({famille}) fait ({time.time() - t0:.0f} s)")
    res = pd.DataFrame(lignes)
    Path(a.sortie).parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(a.sortie, index=False)

    ordre = list(dict.fromkeys(res.version))
    pd.set_option("display.width", 220)
    for mod in modeles:
        res[f"ok_{mod}"] = res[mod] == res.famille
    ok_cols = [f"ok_{mod}" for mod in modeles]
    print("\n=== Part des images bien classées (moyenne sur les individus testés) ===")
    t = res.groupby(["version", "id_individu"])[ok_cols].mean().groupby(level=0).mean().loc[ordre]
    t.columns = list(modeles)
    print(t.round(2).to_string())

    print("\n=== Même chose, par famille réelle (le piège : une modification peut « pousser » vers une famille) ===")
    tf = res.groupby(["version", "famille", "id_individu"])[ok_cols].mean().groupby(level=[0, 1]).mean()
    tf.columns = list(modeles)
    print(tf.unstack("famille").loc[ordre].round(2).to_string())

    print("\n=== Individus bien classés (vote majoritaire des images) ===")
    vote = res.groupby(["version", "id_individu"]).apply(
        lambda d: pd.Series({mod: d[mod].value_counts().index[0] == d.famille.iloc[0] for mod in modeles}))
    print(vote.groupby(level=0).sum().loc[ordre].astype(int).astype(str).add(f" / {len(testes)}").to_string())

    fig, ax = plt.subplots(figsize=(11, 3.8))
    x = np.arange(len(ordre))
    for k, (mod, coul) in enumerate(zip(modeles, [ORANGE, BLEU, VERT])):
        ax.bar(x + (k - 1) * 0.27, t[mod], 0.27, color=coul, label=f"modèle {mod}")
    ax.set_xticks(x, ordre, rotation=45, ha="right", fontsize=8)
    ax.set_ylim(0, 1)
    ax.set_ylabel("part des images bien classées")
    ax.set_title(f"Test de robustesse : images modifiées ({len(testes)} individus jamais vus à l'entraînement)",
                 fontsize=10, fontweight="bold", color=TEXTE)
    ax.legend(frameon=False, fontsize=8)
    ax.grid(axis="y", color="#e7e7e7")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    Path(a.figure).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.figure, dpi=100)
    print(f"\nFigure écrite : {a.figure}")


if __name__ == "__main__":
    main()
