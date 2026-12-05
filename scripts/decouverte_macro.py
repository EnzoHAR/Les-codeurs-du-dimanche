"""Découverte des images MACRO : que voit-on quand l'angle d'éclairage change ?

Question : les images macro (lot 20 seulement, 5 individus à l'entraînement) apportent-elles
une information physique utile, en particulier l'IRISATION de la nacre (la couleur change
avec l'angle de la lumière) ?

Ce que fait le script, étape par étape :
1. Bilan du CSV : pour chaque individu, nombre de photos par angle, ouvertures, vitesses.
2. Pour chaque individu et chaque angle, les photos forment une série d'expositions
   (même cadrage, vitesses différentes). On les fusionne en une seule image « HDR » :
   - on réduit chaque photo 32 fois (8288x5520 -> 259x173) à la lecture, sans rien copier ;
   - on repasse en lumière linéaire (on retire la courbe sRGB) ;
   - on divise par l'exposition relative t / N² (vitesse / ouverture²) ;
   - on moyenne les photos pixel par pixel, en ignorant les pixels brûlés ou trop sombres.
   Résultat : une image par (individu, angle), dont les valeurs sont comparables d'un angle
   à l'autre. Cache : data/processed/macro_hdr_32.npz (environ 10 Mo).
3. Mesures sur le COQUILLAGE seulement, pour chaque angle. Le masque garde les pixels au
   moins 10 fois plus lumineux que le fond noir (à l'angle le plus favorable). v1 mesurait le
   centre de l'image, qui contenait surtout du fond noir pour les petits morceaux.
   luminance, couleur moyenne L*a*b*, variété des couleurs dans l'image.
4. Par individu, à travers les 10 angles :
   - contraste de brillance (luminance max / min selon l'angle) ;
   - longueur de la trajectoire de la couleur moyenne (sensible à la balance des blancs) ;
   - INDICE D'IRISATION : pour chaque pixel, on retire la couleur moyenne de l'image
     (ce qui annule un éventuel changement global de balance des blancs), puis on mesure
     combien sa couleur bouge d'un angle à l'autre. Médiane, 90e centile et part des pixels
   du coquillage qui bougent de plus de 5 (ΔE a*b*).
5. Figures dans figures/macro/ :
   - planche_angles.jpg : l'image fusionnée de chaque individu à chaque angle ;
   - courbes_angle.png : luminance, saturation et trajectoire a*b* selon l'angle ;
   - carte_irisation.png : où la couleur change avec l'angle, pour chaque individu.

Attendu d'après la littérature : nacre pour Haliotis (ind5), Monodonta (ind3) et
Calliostoma (ind4) ; pas de nacre pour Anomiidae (ind2) et l'Ostreida (ind1, probablement
une huître, calcite feuilletée qui peut paraître nacrée à l'oeil).

ATTENTION : 5 individus seulement, un par famille. C'est une description, pas une preuve.

Lancement (depuis la racine du projet, dans le conteneur) :
    python scripts/decouverte_macro.py
    python scripts/decouverte_macro.py --refaire     # relit les TIFF même si le cache existe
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
from PIL import Image, ImageDraw

Image.MAX_IMAGE_PIXELS = None  # images macro de 46 Mpx (Nikon D850), ce n'est pas une attaque

REDUCTION = 32
NACRE_ATTENDUE = {"lot20_ind1": "non", "lot20_ind2": "non", "lot20_ind3": "oui",
                  "lot20_ind4": "oui", "lot20_ind5": "oui"}
COULEUR_NACRE = {"oui": "#2a9d5c", "non": "#f47230", "?": "#7a7a7a"}
TEXTE = "#2b2b2b"
REF_T, REF_N = 0.25, 5.6  # exposition de référence : 1/4 s à f/5.6 (valeur arbitraire)


# --------------------------------------------------------------------------
# 1. Le CSV
# --------------------------------------------------------------------------
def en_secondes(v: str) -> float:
    """'1/4' -> 0.25 ; '2' -> 2.0"""
    v = str(v).strip()
    if "/" in v:
        a, b = v.split("/")
        return float(a) / float(b)
    return float(v)


def charger_macro(csv: Path) -> pd.DataFrame:
    df = pd.read_csv(csv, dtype=str)
    df = df[df.dossier == "macro"].copy()
    df["id_individu"] = "lot" + df["lot"].str.zfill(2) + "_ind" + df["individu"]
    df["angle"] = df["angle_illumination"].astype(float).astype(int)
    df["t"] = df["vitesse_obturation_(s)"].map(en_secondes)
    df["N"] = df["ouverture"].astype(float)
    # exposition relative : combien de lumière le capteur reçoit, comparé à la référence
    df["expo"] = (df["t"] / df["N"] ** 2) / (REF_T / REF_N**2)
    df["EV"] = np.log2(df["N"] ** 2 / df["t"])
    return df.sort_values(["id_individu", "angle", "nom_image"]).reset_index(drop=True)


def bilan_csv(df: pd.DataFrame) -> None:
    print("=== 1. Les images macro dans le CSV ===")
    print(f"{len(df)} photos, {df.id_individu.nunique()} individus, "
          f"angles : {sorted(df.angle.unique())}")
    print("\nPhotos par individu et par angle (une série d'expositions par case) :")
    print(pd.crosstab(df.id_individu, df.angle).to_string())
    r = df.groupby("id_individu").agg(famille=("famille", "first"), genre=("genre", "first"),
                                      ouverture=("N", lambda s: "/".join(f"{x:g}" for x in sorted(s.unique()))),
                                      vitesse_min=("t", "min"), vitesse_max=("t", "max"),
                                      EV_min=("EV", "min"), EV_max=("EV", "max"))
    r["nacre_attendue"] = r.index.map(lambda i: NACRE_ATTENDUE.get(i, "?"))
    print("\nRéglages par individu (EV = log2(N²/t), plus grand = moins de lumière captée) :")
    print(r.round(3).to_string())


# --------------------------------------------------------------------------
# 2. Fusion des séries d'expositions
# --------------------------------------------------------------------------
def srgb_vers_lineaire(v: np.ndarray) -> np.ndarray:
    return np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)


def lire_reduite(chemin: Path) -> np.ndarray:
    """Lit une photo, la réduit REDUCTION fois (moyenne de blocs), la met en paysage."""
    with Image.open(chemin) as im:
        im = im.convert("RGB")
        petite = im.reduce(REDUCTION)
    x = np.asarray(petite, dtype=np.float32) / 255.0
    if x.shape[0] > x.shape[1]:  # 3 photos sont en portrait
        x = np.rot90(x)
    return x


def fusionner(serie: list[tuple[np.ndarray, float]]) -> tuple[np.ndarray, np.ndarray]:
    """Fusion HDR : moyenne pondérée de (lumière linéaire / exposition).
    Poids en chapeau : maximal pour les pixels moyens, nul pour les brûlés ou noirs."""
    h = min(x.shape[0] for x, _ in serie)
    w = min(x.shape[1] for x, _ in serie)
    somme = np.zeros((h, w, 3), np.float64)
    poids = np.zeros((h, w), np.float64)
    for x, expo in serie:
        x = x[:h, :w]
        vmax, vmin = x.max(axis=2), x.min(axis=2)
        p = 1.0 - np.abs(2.0 * vmax - 1.0) ** 4
        p[(vmax > 0.97) | (vmin < 0.01)] = 0.0
        somme += p[..., None] * srgb_vers_lineaire(x) / expo
        poids += p
    rad = np.where(poids[..., None] > 0, somme / np.maximum(poids, 1e-9)[..., None], np.nan)
    return rad.astype(np.float32), poids.astype(np.float32)


def construire_hdr(df: pd.DataFrame, racine: Path, cache: Path, refaire: bool) -> dict:
    if cache.exists() and not refaire:
        z = np.load(cache, allow_pickle=False)
        print(f"\n=== 2. Fusion HDR : relue depuis {cache} ===")
        return {k: z[k] for k in z.files}
    print(f"\n=== 2. Fusion HDR (lecture de {len(df)} TIFF, réduction x{REDUCTION}) ===")
    sortie, debut, lues, erreurs = {}, time.time(), 0, []
    for (ind, angle), g in df.groupby(["id_individu", "angle"]):
        serie = []
        for r in g.itertuples():
            chemin = racine / r.dossier / r.sous_dossier / r.nom_image
            try:
                serie.append((lire_reduite(chemin), r.expo))
            except Exception as e:  # noqa: BLE001 - fichier manquant ou illisible : on le signale
                erreurs.append(f"{chemin} : {type(e).__name__}")
            lues += 1
        if not serie:
            continue
        rad, poids = fusionner(serie)
        sortie[f"{ind}__{angle:02d}"] = rad.astype(np.float16)
        sortie[f"{ind}__{angle:02d}__poids"] = poids.astype(np.float16)
        print(f"  {ind} angle {angle:2d}° : {len(serie)} photos fusionnées "
              f"({lues}/{len(df)}, {time.time() - debut:.0f} s)")
    if erreurs:
        print(f"\n{len(erreurs)} fichiers non lus :")
        print("\n".join("  " + e for e in erreurs))
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, **sortie)
    print(f"Cache écrit : {cache} ({cache.stat().st_size / 1e6:.1f} Mo)")
    return sortie


def images_par_individu(hdr: dict) -> dict[str, dict[int, np.ndarray]]:
    out: dict[str, dict[int, np.ndarray]] = {}
    for k, v in hdr.items():
        if k.endswith("__poids"):
            continue
        ind, angle = k.split("__")
        out.setdefault(ind, {})[int(angle)] = v.astype(np.float32)
    return out


# --------------------------------------------------------------------------
# 3. Couleur : linéaire sRGB -> XYZ -> L*a*b*
# --------------------------------------------------------------------------
M_XYZ = np.array([[0.4124, 0.3576, 0.1805],
                  [0.2126, 0.7152, 0.0722],
                  [0.0193, 0.1192, 0.9505]])
BLANC_D65 = np.array([0.95047, 1.0, 1.08883])


def lab(rgb_lin: np.ndarray, y_blanc: float) -> np.ndarray:
    """rgb linéaire (..., 3) -> L*a*b* ; y_blanc = luminance qui vaut L* = 100."""
    xyz = rgb_lin @ M_XYZ.T / y_blanc / BLANC_D65
    f = np.where(xyz > 0.008856, np.cbrt(np.maximum(xyz, 0)), 7.787 * xyz + 16 / 116)
    L = 116 * f[..., 1] - 16
    a = 500 * (f[..., 0] - f[..., 1])
    b = 200 * (f[..., 1] - f[..., 2])
    return np.stack([L, a, b], axis=-1)


def masque_coquillage(d: dict[int, np.ndarray]) -> np.ndarray:
    """Pixels du coquillage : au moins 10 fois plus lumineux que le fond (2e centile),
    à l'angle où ils sont le plus lumineux. Le fond est un tissu noir (le carton clair de
    lot20_ind4 reste dans le masque : il est mat, il ne s'irise pas)."""
    h = min(v.shape[0] for v in d.values())
    w = min(v.shape[1] for v in d.values())
    with np.errstate(all="ignore"):
        ymax = np.nanmax(np.stack([v[:h, :w] @ M_XYZ[1] for v in d.values()]), axis=0)
    ymax = np.nan_to_num(ymax, nan=0.0)
    fond = np.percentile(ymax[ymax > 0], 2) if (ymax > 0).any() else 0.0
    return ymax > 10 * fond


def centre(x: np.ndarray) -> np.ndarray:
    h, w = x.shape[:2]
    return x[h // 4: h - h // 4, w // 4: w - w // 4]


# --------------------------------------------------------------------------
# 4. Mesures
# --------------------------------------------------------------------------
def mesurer(imgs: dict[str, dict[int, np.ndarray]]) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    masques = {ind: masque_coquillage(d) for ind, d in imgs.items()}
    # blanc de référence commun : luminance au percentile 99 sur tous les pixels de coquillage
    tous_y = np.concatenate([(im[:m.shape[0], :m.shape[1]] @ M_XYZ[1])[m] for ind, d in imgs.items()
                             for im in d.values() for m in [masques[ind]]])
    y_blanc = float(np.nanpercentile(tous_y, 99))

    lignes, par_ind, cartes = [], [], {}
    for ind, d in sorted(imgs.items()):
        angles = sorted(d)
        h = min(d[a].shape[0] for a in angles)
        w = min(d[a].shape[1] for a in angles)
        pile = np.stack([d[a][:h, :w] for a in angles])                 # (angles, h, w, 3)
        pile[:, ~masques[ind][:h, :w]] = np.nan                         # on ne garde que le coquillage
        labs = lab(pile, y_blanc)                                       # (angles, h, w, 3)
        for i, a in enumerate(angles):
            px = labs[i].reshape(-1, 3)
            px = px[~np.isnan(px).any(axis=1)]
            moy = lab(np.nanmean(pile[i].reshape(-1, 3), axis=0), y_blanc)
            lignes.append({"id_individu": ind, "angle": a,
                           "luminance": float(np.nanmean(pile[i] @ M_XYZ[1]) / y_blanc),
                           "L": moy[0], "a": moy[1], "b": moy[2],
                           "chroma": float(np.hypot(moy[1], moy[2])),
                           "variete_couleur": float(np.sqrt(px[:, 1].var() + px[:, 2].var())) if len(px) else np.nan,
                           "part_pixels_valides": len(px) / max(1, int(masques[ind].sum()))})
        # indice d'irisation : écart de chaque pixel à la couleur moyenne de son image,
        # puis dispersion de cet écart d'un angle à l'autre
        ab = labs[..., 1:]                                              # (angles, h, w, 2)
        ecart = ab - np.nanmean(ab, axis=(1, 2), keepdims=True)
        valide = (~np.isnan(ecart).any(axis=-1)).sum(axis=0) >= max(3, int(0.7 * len(angles)))
        with np.errstate(all="ignore"), __import__("warnings").catch_warnings():
            __import__("warnings").simplefilter("ignore", RuntimeWarning)
            disp = np.sqrt(np.nanvar(ecart[..., 0], axis=0) + np.nanvar(ecart[..., 1], axis=0))
        disp[~valide] = np.nan
        cartes[ind] = disp
        par_ind.append({"id_individu": ind, "irisation": float(np.nanmedian(disp)),
                        "irisation_p90": float(np.nanpercentile(disp, 90)),
                        "part_irisee": float(np.nanmean(disp[valide] > 5)) if valide.any() else np.nan,
                        "part_coquillage": float(masques[ind].mean()),
                        "pixels_utilises": float(valide.sum() / max(1, masques[ind].sum()))})
    mes = pd.DataFrame(lignes)
    res = pd.DataFrame(par_ind).set_index("id_individu")
    for ind, g in mes.groupby("id_individu"):
        g = g.sort_values("angle")
        res.loc[ind, "brillance_max_sur_min"] = g.luminance.max() / g.luminance.min()
        res.loc[ind, "angle_plus_brillant"] = int(g.angle[g.luminance.idxmax()])
        res.loc[ind, "trajectoire_ab"] = float(np.hypot(np.diff(g.a), np.diff(g.b)).sum())
        res.loc[ind, "chroma_moyenne"] = g.chroma.mean()
        res.loc[ind, "variete_couleur"] = g.variete_couleur.mean()
    res["nacre_attendue"] = res.index.map(lambda i: NACRE_ATTENDUE.get(i, "?"))
    return mes, res, cartes


# --------------------------------------------------------------------------
# 5. Figures
# --------------------------------------------------------------------------
def tonemap(x: np.ndarray, ref: float) -> np.ndarray:
    v = np.clip(np.nan_to_num(x / ref), 0, 1)
    v = np.where(v <= 0.0031308, 12.92 * v, 1.055 * v ** (1 / 2.4) - 0.055)
    return (v * 255).astype(np.uint8)


def planche(imgs: dict, sortie: Path, familles: dict) -> None:
    inds = sorted(imgs)
    angles = sorted({a for d in imgs.values() for a in d})
    cw, ch, marge, gauche = 200, 134, 22, 150
    toile = Image.new("RGB", (gauche + cw * len(angles), marge + ch * len(inds)), "white")
    dessin = ImageDraw.Draw(toile)
    for j, a in enumerate(angles):
        dessin.text((gauche + j * cw + 4, 4), f"{a}°", fill=TEXTE)
    for i, ind in enumerate(inds):
        d = imgs[ind]
        ref = np.nanpercentile(np.concatenate([(v @ M_XYZ[1]).ravel() for v in d.values()]), 99.5)
        dessin.text((4, marge + i * ch + 4), f"{ind}\n{familles.get(ind, '')}\nnacre ? "
                    f"{NACRE_ATTENDUE.get(ind, '?')}", fill=TEXTE)
        for j, a in enumerate(angles):
            if a not in d:
                continue
            vignette = Image.fromarray(tonemap(d[a], ref / 0.95)).resize((cw - 4, ch - 4))
            x0, y0 = gauche + j * cw, marge + i * ch
            toile.paste(vignette, (x0, y0))

    sortie.parent.mkdir(parents=True, exist_ok=True)
    toile.save(sortie, quality=88)
    print(f"Figure : {sortie}")


def courbes(mes: pd.DataFrame, sortie: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    for ind, g in mes.groupby("id_individu"):
        g = g.sort_values("angle")
        c = COULEUR_NACRE[NACRE_ATTENDUE.get(ind, "?")]
        lab_ = f"{ind} (nacre : {NACRE_ATTENDUE.get(ind, '?')})"
        axes[0].plot(g.angle, g.luminance, "-o", color=c, label=lab_, alpha=0.85)
        axes[1].plot(g.angle, g.chroma, "-o", color=c, alpha=0.85)
        axes[2].plot(g.a, g.b, "-", color=c, alpha=0.85)
        axes[2].scatter(g.a, g.b, c=g.angle, cmap="viridis", s=28, zorder=3)
        axes[2].annotate(ind[-4:], (g.a.iloc[-1], g.b.iloc[-1]), fontsize=8, color=c)
    axes[0].set_yscale("log")
    axes[0].set(xlabel="angle d'éclairage (°)", ylabel="luminance relative (échelle log)",
                title="Brillance selon l'angle")
    axes[1].set(xlabel="angle d'éclairage (°)", ylabel="saturation C*", title="Saturation de la couleur moyenne")
    axes[2].set(xlabel="a* (vert -> rouge)", ylabel="b* (bleu -> jaune)",
                title="Trajectoire de la couleur moyenne\n(points colorés par angle, sensible à la balance des blancs)")
    axes[2].axhline(0, color="#cccccc", lw=0.8)
    axes[2].axvline(0, color="#cccccc", lw=0.8)
    axes[0].legend(fontsize=8)
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(sortie, dpi=100)
    plt.close(fig)
    print(f"Figure : {sortie}")


def figure_cartes(cartes: dict, res: pd.DataFrame, sortie: Path) -> None:
    inds = sorted(cartes)
    vmax = np.nanpercentile(np.concatenate([c.ravel() for c in cartes.values()]), 98)
    fig, axes = plt.subplots(1, len(inds), figsize=(3.6 * len(inds), 3.2))
    axes = np.atleast_1d(axes)
    for ax, ind in zip(axes, inds):
        im = ax.imshow(cartes[ind], cmap="magma", vmin=0, vmax=vmax)
        ax.set_title(f"{ind} (nacre : {NACRE_ATTENDUE.get(ind, '?')})\n"
                     f"médiane {res.loc[ind, 'irisation']:.1f}, p90 {res.loc[ind, 'irisation_p90']:.1f}, "
                     f"irisé {100 * res.loc[ind, 'part_irisee']:.0f} %", fontsize=9)
        ax.axis("off")
    fig.colorbar(im, ax=axes.tolist(), shrink=0.8, label="variation de couleur avec l'angle (ΔE a*b*)")
    fig.savefig(sortie, dpi=100, bbox_inches="tight")
    plt.close(fig)
    print(f"Figure : {sortie} (clair = la couleur du pixel change avec l'angle ; blanc = hors coquillage)")


# --------------------------------------------------------------------------
def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--csv", default="data/raw/dataset_nacre_train.csv")
    p.add_argument("--racine", default="data/raw", help="dossier qui contient micro/ et macro/")
    p.add_argument("--cache", default=f"data/processed/macro_hdr_{REDUCTION}.npz")
    p.add_argument("--figures", default="figures/macro")
    p.add_argument("--refaire", action="store_true", help="relire les TIFF même si le cache existe")
    a = p.parse_args()

    df = charger_macro(Path(a.csv))
    bilan_csv(df)
    hdr = construire_hdr(df, Path(a.racine), Path(a.cache), a.refaire)
    imgs = images_par_individu(hdr)

    print("\n=== 3. Mesures par angle (centre de l'image) ===")
    mes, res, cartes = mesurer(imgs)
    pd.set_option("display.width", 200)
    print(mes.round(3).to_string(index=False))
    mes.round(4).to_csv("data/processed/mesures_macro_angles.csv", index=False)

    print("\n=== 4. Par individu, à travers les angles ===")
    print("irisation = combien la couleur de chaque pixel bouge avec l'angle (indépendant de la "
          "balance des blancs globale)")
    cols = ["nacre_attendue", "irisation", "irisation_p90", "part_irisee", "brillance_max_sur_min", "angle_plus_brillant",
            "trajectoire_ab", "chroma_moyenne", "variete_couleur", "part_coquillage", "pixels_utilises"]
    print(res[cols].round(2).sort_values("irisation", ascending=False).to_string())
    o = res.groupby("nacre_attendue")[["irisation", "irisation_p90", "part_irisee", "brillance_max_sur_min"]].mean()
    print(f"\nMoyennes nacre oui / non :\n{o.round(2).to_string()}")
    for col in ("irisation", "irisation_p90", "part_irisee"):
        oui = res.loc[res.nacre_attendue == "oui", col]
        non = res.loc[res.nacre_attendue == "non", col]
        if len(oui) and len(non):
            print(f"{col} : séparation parfaite ? {'OUI' if oui.min() > non.max() else 'non'} "
                  f"(min nacre {oui.min():.2f}, max non-nacre {non.max():.2f})")
    print("5 individus seulement : une séparation parfaite peut être due au hasard.")

    figs = Path(a.figures)
    premiers = df.groupby("id_individu")[["famille", "genre"]].first()
    familles = {i: f"{r.famille} / {r.genre}" for i, r in premiers.iterrows()}
    planche(imgs, figs / "planche_angles.jpg", familles)
    courbes(mes, figs / "courbes_angle.png")
    figure_cartes(cartes, res, figs / "carte_irisation.png")


if __name__ == "__main__":
    main()
