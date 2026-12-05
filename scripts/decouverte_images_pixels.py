"""Étape 3b : mesures simples des PIXELS des images micro (luminosité, contraste, couleur, netteté).

Question : à l'étape 3a, nous avons vu que chaque lot correspond à une séance de prise de vue
(un jour). Est-ce que cela se voit dans les pixels ? Autrement dit, est-ce que des mesures
« techniques », qui ne décrivent pas la structure de la coquille, suffisent à reconnaître
le lot, l'individu ou la famille ? Si oui, un modèle risque d'apprendre la séance au lieu
de la coquille.

Pour chaque image micro (les 3 grossissements) :
  1. on garde le CENTRE (1024 x 1024 px) : la date, l'objectif et la barre d'échelle sont
     dans les coins et ne sont donc pas mesurés ;
  2. on réduit de moitié et on mesure :
       luminosite  moyenne des niveaux de gris (0 à 255)
       contraste   écart-type des niveaux de gris
       part_rouge, part_bleu   R/(R+V+B) et B/(R+V+B) : la teinte, sans la luminosité
       saturation  intensité de la couleur (0 = gris)
       nettete     variance du Laplacien (grand = net, petit = flou)
  3. on lit aussi la DATE INCRUSTÉE en haut à gauche (petite lecture de caractères par
     comparaison à des modèles de chiffres, pas besoin d'OCR). Version 1 du script : une
     « signature » des pixels, trop sensible au fond ; remplacée par une vraie lecture.

Analyses :
  A. Part de la variation expliquée (η², de 0 à 1) par le grossissement, le lot, l'individu et
     la famille. Si l'individu explique presque tout alors que la famille explique peu,
     les mesures décrivent surtout « la séance / le coquillage » et pas « l'espèce ».
  B. Peut-on deviner la FAMILLE avec ces 6 mesures seulement ? Régression logistique,
     validation en laissant de côté UN INDIVIDU à la fois (il n'est jamais vu à l'entraînement).
  C. Effet du JOUR de prise de vue (un lot n'est pas une seule séance, un individu non plus) :
       C1. à l'intérieur d'un même individu, les images de jours différents se ressemblent-elles
           moins que celles d'un même jour ?
       C2. deux individus de LOTS DIFFÉRENTS photographiés le même jour se ressemblent-ils
           plus que deux individus photographiés des jours différents ?

Sorties (petites) :
  data/processed/mesures_pixels_micro.csv     une ligne par image (≈ 981 lignes)
  figures/images/mesures_par_individu.png     les 6 mesures, un point par image
  figures/images/dates_incrustees.jpg         un exemple de chaque date lue, par individu (pour vérifier)

Lancement (depuis la racine du projet, dans le conteneur) — compter quelques minutes :
    python scripts/decouverte_images_pixels.py
Options : --recalculer (ignorer le cache), --grossissement 200x1500 (grossissement de l'analyse B)
"""

from __future__ import annotations

import argparse
import hashlib
import re
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage as ndi

COTE = 1024  # côté du recadrage central (px)
DATE_BOITE = (0, 0, 320, 140)  # zone (x0, y0, x1, y1) où se trouve la date incrustée, en haut à gauche
MESURES = ["luminosite", "contraste", "part_rouge", "part_bleu", "saturation", "nettete"]
TEXTE = "#2b2b2b"

# Modèles des caractères de la date (16 x 10 px, appris sur la planche des dates incrustées)
CARACTERES = "/012345689"  # le 7 n'apparaît dans aucune date vue : il serait lu « illisible »
_MODELES_B64 = (
    "5+fo6Ojo6Q1bSufo5+jo6PI4YRTo6Ojo6OkOXzv16Ojo6OjvPVsR6ejo6OjpEV817+jo6Ojo80FYCOjo5+jo6RheMezo6Ojo6PdI"
    "V//o6Ojo6OoaYizt6Ojo6Oj6SlH+6Ojn5+jtIWAh6+fn5+jpAExN++jn5+fn8CtcH+no5+fn5wZQSfno6Ofn5+czWxvr6Ojn5+fn"
    "PDP36Ojo5+fn59fZAC87PDYP39fZ+TApCwgkNQfd6CUq7NnY6Ccv8QA5BtfX1tcCOw0cOfHW1tfW7DYmLS/m1tbW1uQrMDMo4tbW"
    "1tbhJTY5I+DW1tbW3yA5OiLf1tbW1t8gODYm4dbW1tbhJTQxLeTW1tbW5CwtJTbt1tbW1u02IAs7AdfW1tcAOwfuLSbq2NjoJSnr"
    "2wM1JwoKJjD52dfdCjQ8PC//2tbd3d3e4Oj1DCMv3eLq9QQXKTU6O/wRISswKyo0PToNJCkcBvIEJT078PPt5eDd+yM9O93d3d3d"
    "3fsjPjzd3d3d3d37Iz483dzc3dzc+yM+PNzc3Nzc3PsjPjzc3Nzc3Nz6Iz483Nzc3Nzc+iM+PNzc3Nzc3PsjPjzc3Nzc3Nz7Iz48"
    "3Nzc3Nzc+iM9PNzc3Nzc3fsjPTzc3Nzc3N35IT065AM0RUNHOQfh3f89LA4JFjk+Ad4AEure3OD/PSjq4uHd3Nzc3y049d3c3Nzc"
    "3N0pO/jc3Nzc3NzkMjHv3Nzc3NzeBT8Z4tzc3Nze+TQz8d3c3N3hADQ3/t3c3NzjDjot+d7c3N3nHTsc7d3c3NznGzsM493c3Nzc"
    "BkAW4Nzc3Nzc3Co/9uLh4uLh4uA7QSMcHBwdHBwLQ0hISEhISEhILPEiPkJCRToT69oIMRQHBhExQR/m5unc2dnc9S88ANnY2NjY"
    "2N0aQRHY2NjY2NjeG0EL2NjY2Nnb9jAy8Nnj9PX7Dy8t/tza/TAzOT4j+eDZ2ewJDhghMjAN5djY2NnY3fgpPRbY2NjY2Nja+zY2"
    "2NjY2NnY2OwvPNnY2NjY2Nn2NTf86N7b2t7wIz4XPikYDg0YMTwd6Bw1PDw7OyoE5trb29rb298jRvvb29rb29zyPkf629vb29zh"
    "FkRI+9zb29zc+TcmRfza29vb4SMsCET829zb3f84AQFE+9vb3OsxHuEAQ/zb3OEXN/Lc/0T829z+PA/d2wBE+9vsMSnm29v/RPzb"
    "HkYnERAQI0ghDylAPz8/P0JLQjz0/Pz7/PwVRxP73Nvb29zbAEX729vb29vb2/5E/Nzb29rb29wARPzc7C5DQ0JCREIl6vA4NRoY"
    "GBkZCOLzPSDl3t7e3t3Z9kEY3tnZ2NnZ2fpDD97Z2dnZ2dkBQQzm3tzZ2dnaCUMtIRcQ/OPa2Qs0Ki04Ozke8tve4eHh5PcjQCXq"
    "2NjY2Nja5ypCA9jY2djY2N0JRBXY2NnZ2dnbCEQX2dnY2NnZ4RhDBOvk29na4QI8L+8sJQ8LDR4+NPvdHT1DQkRAH/Ld2dXV4Qgw"
    "Pjw+H+LV2hI6Jw0CCQrh1wI1FefY1dfb1ugoJ97V1dXV1NX/OwbV1dXV1dXVGzrs2eDk39jV1Skw8g0iLCEG3dU0LyMsFxctOBLg"
    "PD4h59va6CQ4/jw89NXV1dX3Pho1MeXV1dTV5jkoKzTm1dTV1eY4JhM89tXV1NTzPRfwMSDi1tXeGzb52wc2IwcFHjcN3NXcCzY+"
    "PjgJ39XP0/gpOjg5FOLPz/IvKgf+FTUZ39wbLu7Sz9cOOfrmKiLRz9DQ6DwS5ikj0dDPz+o8D9cOLu/T0NcSMfLP3RcsCAEWLfrU"
    "z9QEODYyOCfn0dUGLxX17wMnJu7zMhvXz87R8TUjEzvz0c/Pz9obOSM658/Qz8/UET0UO/fRz8/O2hw8+TUi39DP1vk3KdoNNiQH"
    "ABEzLfHP2wUzOzs7I/DV1dr9LkFCOhbj1tgBNCwIBB06F+LvMCnn19feEj8DDEMA19bV1eg3KRpC7tXV1dXfJkAZQ/XW1dbW3iND"
    "B0EV2NfV1fA4Q+kqOQjs5PMkOkLX8yw9MSk0GyJC1dfpCBoT++ojPNbU1tbV1NbkMSzV1dTV1NXWAD0G1dbV1tXU5Skq59z16+Tn"
    "+iUz+9jiHjszNzws99bY2uwHFxIC6tbV1Q=="
)
GH, GW = 16, 10
MODELES = np.frombuffer(__import__("base64").b64decode("".join(_MODELES_B64)), dtype=np.int8)
MODELES = MODELES.reshape(len(CARACTERES), GH, GW).astype(np.float32) / 40


# --------------------------------------------------------------------------
# 1. Mesurer une image
# --------------------------------------------------------------------------
def lire_date(gris_coin: np.ndarray) -> str:
    """Lit la date incrustée (ex. « 2026/03/06 ») dans le cadre blanc du coin haut-gauche.

    1. le cadre blanc = la plus grande zone très claire (trous du texte bouchés) ;
    2. le texte = les pixels sombres dans ce cadre, découpés en caractères par colonnes ;
    3. chaque caractère est comparé aux 10 modèles ; on garde le plus ressemblant.
    Renvoie « illisible » si le résultat n'a pas la forme AAAA/MM/JJ ou si un caractère
    ressemble mal à tous les modèles.
    """
    blanc = ndi.binary_closing(gris_coin > 235, structure=np.ones((3, 3)))
    blanc = ndi.binary_opening(ndi.binary_fill_holes(blanc), structure=np.ones((9, 9)))
    etiq, n = ndi.label(blanc)
    if n == 0:
        return "illisible"
    k = np.argmax(ndi.sum(blanc, etiq, range(1, n + 1))) + 1
    ys, xs = np.where(etiq == k)
    boite = gris_coin[ys.min() + 2 : ys.max() - 1, xs.min() + 2 : xs.max() - 1]
    colonnes = (boite < 140).any(axis=0)
    texte, x = "", 0
    while x < len(colonnes):
        if not colonnes[x]:
            x += 1
            continue
        x0 = x
        while x < len(colonnes) and colonnes[x]:
            x += 1
        lignes = np.where((boite[:, x0:x] < 140).any(axis=1))[0]
        g = boite[lignes.min() : lignes.max() + 1, x0:x].astype(np.uint8)
        g = 255 - np.asarray(Image.fromarray(g).resize((GW, GH), Image.BILINEAR), dtype=np.float32)
        g = (g - g.mean()) / (g.std() + 1e-6)
        scores = (MODELES * g).mean(axis=(1, 2))
        if scores.max() < 0.5:
            return "illisible"
        texte += CARACTERES[int(scores.argmax())]
    return texte if re.fullmatch(r"\d{4}/\d{2}/\d{2}", texte) else "illisible"


def date_image(chemin: Path) -> str:
    with Image.open(chemin) as im:
        coin = np.asarray(im.convert("L").crop(DATE_BOITE), dtype=np.uint8)
    return lire_date(coin)


def mesurer(chemin: Path) -> dict:
    with Image.open(chemin) as im:
        rgb = np.asarray(im.convert("RGB"), dtype=np.float32)
    h, w, _ = rgb.shape
    coin = Image.fromarray(rgb.astype(np.uint8)).convert("L").crop(DATE_BOITE)
    date = lire_date(np.asarray(coin, dtype=np.uint8))

    c = rgb[(h - COTE) // 2 : (h + COTE) // 2, (w - COTE) // 2 : (w + COTE) // 2]
    c = c.reshape(COTE // 2, 2, COTE // 2, 2, 3).mean(axis=(1, 3))  # réduction de moitié
    gris = c @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    somme = c.sum(axis=2) + 1e-6
    mx, mn = c.max(axis=2), c.min(axis=2)
    return {
        "luminosite": float(gris.mean()),
        "contraste": float(gris.std()),
        "part_rouge": float((c[..., 0] / somme).mean()),
        "part_bleu": float((c[..., 2] / somme).mean()),
        "saturation": float(((mx - mn) / (mx + 1e-6)).mean()),
        "nettete": float(ndi.laplace(ndi.gaussian_filter(gris, 1)).var()),
        "date_prise": date,
    }


def construire(csv: Path, racine: Path) -> pd.DataFrame:
    df = pd.read_csv(csv, dtype=str)
    df = df[df.dossier == "micro"].copy()
    df["id_individu"] = "lot" + df["lot"].str.zfill(2) + "_ind" + df["individu"]
    lignes, t0 = [], time.time()
    for i, r in enumerate(df.itertuples(index=False), 1):
        chemin = racine / "micro" / r.sous_dossier / r.nom_image
        if not chemin.exists():
            continue
        zone = re.search(r"_(\d+)_200x\d+\.tif$", r.nom_image)
        lignes.append({"lot": r.lot.zfill(2), "id_individu": r.id_individu, "piece": r.piece,
                       "zone": zone.group(1) if zone else "", "grossissement": r.grossissement,
                       "ordre": r.ordre, "famille": r.famille, "nom_image": r.nom_image,
                       **mesurer(chemin)})
        if i % 50 == 0:
            print(f"  {i}/{len(df)} images ({time.time() - t0:.0f} s)")
    return pd.DataFrame(lignes)


# --------------------------------------------------------------------------
# 2. Analyses
# --------------------------------------------------------------------------
def eta2(valeurs: pd.Series, groupes: pd.Series) -> float:
    """Part de la variance expliquée par les groupes (0 = rien, 1 = tout)."""
    moy = valeurs.mean()
    totale = ((valeurs - moy) ** 2).sum()
    entre = valeurs.groupby(groupes).agg(lambda s: len(s) * (s.mean() - moy) ** 2).sum()
    return float(entre / totale) if totale > 0 else np.nan


def analyse_dates(m: pd.DataFrame) -> None:
    print("\n=== Date incrustée lue sur chaque image ===")
    n_ill = (m.date_prise == "illisible").sum()
    print(f"Images illisibles : {n_ill} sur {len(m)} (regarder figures/images/dates_incrustees.jpg)")
    lisibles = m[m.date_prise != "illisible"]
    g = lisibles.groupby("id_individu").date_prise.agg(
        n_jours="nunique", dates=lambda s: ", ".join(f"{d[5:]} ({k})" for d, k in s.value_counts().sort_index().items()))
    print(g.to_string())
    print("\nLots photographiés chaque jour :")
    j = lisibles.groupby("date_prise").agg(lots=("lot", lambda s: " ".join(sorted(s.unique()))),
                                           n_individus=("id_individu", "nunique"), n_images=("nom_image", "size"))
    print(j.to_string())
    print(f"\nRésumé : {g.n_jours.gt(1).sum()} individus sur {len(g)} ont été photographiés sur plusieurs jours ;"
          f" {j.lots.str.contains(' ').sum()} jours sur {len(j)} mélangent plusieurs lots.")
    pz = lisibles.groupby(["id_individu", "piece", "zone"]).date_prise.nunique()
    print(f"Zones dont les 3 grossissements ont des dates différentes : {(pz > 1).sum()} sur {len(pz)}")


def analyse_variance(m: pd.DataFrame) -> None:
    print("\n=== A. Part de la variation expliquée (η²) ===")
    t = pd.DataFrame({x: {"grossissement": eta2(m[x], m.grossissement), "lot": eta2(m[x], m.lot),
                          "individu": eta2(m[x], m.id_individu), "famille": eta2(m[x], m.famille)}
                      for x in MESURES}).T
    print("Toutes les images :")
    print(t.round(2).to_string())
    for gr, s in m.groupby("grossissement"):
        t = pd.DataFrame({x: {"lot": eta2(s[x], s.lot), "individu": eta2(s[x], s.id_individu),
                              "famille": eta2(s[x], s.famille)} for x in MESURES}).T
        print(f"\nGrossissement {gr} seulement :")
        print(t.round(2).to_string())
    print("\nLecture : l'individu explique toujours au moins autant que le lot (un lot = des individus)."
          "\nCe qui compte : la FAMILLE explique-t-elle presque autant que l'individu ? Si non, la mesure"
          "\nvarie surtout d'un coquillage (ou d'une séance) à l'autre, pas d'une famille à l'autre.")


def analyse_prediction(m: pd.DataFrame, grossissement: str) -> None:
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    s = m[(m.grossissement == grossissement) & (m.famille != "Inconnu")].copy()
    n_ind = s.groupby("famille").id_individu.nunique()
    gardees = n_ind[n_ind >= 2].index
    s = s[s.famille.isin(gardees)]
    print(f"\n=== B. Deviner la famille avec les 6 mesures seulement ({grossissement}) ===")
    print(f"Familles gardées (au moins 2 individus) : { {k: int(v) for k, v in n_ind[gardees].items()} }")
    preds = []
    for ind in s.id_individu.unique():
        test = s.id_individu == ind
        modele = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced"))
        modele.fit(s.loc[~test, MESURES], s.loc[~test, "famille"])
        p = modele.predict(s.loc[test, MESURES])
        preds.append(pd.DataFrame({"id_individu": ind, "famille": s.loc[test, "famille"].values, "prediction": p}))
    p = pd.concat(preds)
    vote = p.groupby("id_individu").agg(famille=("famille", "first"),
                                        prediction=("prediction", lambda x: x.value_counts().index[0]),
                                        part_vote=("prediction", lambda x: x.value_counts(normalize=True).iloc[0]))
    base = s.groupby("id_individu").famille.first().value_counts(normalize=True).iloc[0]
    print(vote.round(2).to_string())
    print(f"\nBonne famille : {(p.famille == p.prediction).mean():.2f} des images, "
          f"{(vote.famille == vote.prediction).mean():.2f} des individus "
          f"(base : {base:.2f} en répondant toujours la famille la plus fréquente, "
          f"{1 / len(gardees):.2f} au hasard)")


def analyse_jour(m: pd.DataFrame) -> None:
    print("\n=== C. Effet du JOUR de prise de vue ===")
    z = m[m.date_prise != "illisible"].copy()
    for _, idx in z.groupby("grossissement").groups.items():  # comparer à grossissement égal
        z.loc[idx, MESURES] = (z.loc[idx, MESURES] - z.loc[idx, MESURES].mean()) / z.loc[idx, MESURES].std()

    # C1 : à l'intérieur d'un individu (et d'un grossissement), le jour explique-t-il la variation ?
    plusieurs = z.groupby("id_individu").date_prise.nunique()
    s = z[z.id_individu.isin(plusieurs[plusieurs > 1].index)].copy()
    cle = s.id_individu + "|" + s.grossissement
    for x in MESURES:
        s[x] = s[x] - s.groupby(cle)[x].transform("mean")  # on retire ce qui est propre à l'individu
    print(f"C1. {s.id_individu.nunique()} individus photographiés sur plusieurs jours ({len(s)} images)."
          "\n    Part de la variation INTERNE à l'individu expliquée par le jour (η²) :")
    print("    " + "  ".join(f"{x} {eta2(s[x], cle + '|' + s.date_prise):.2f}" for x in MESURES))
    print("    (pour comparer, la même chose avec des jours tirés au hasard :")
    rng = np.random.default_rng(0)
    melange = s.groupby(cle).date_prise.transform(lambda d: rng.permutation(d.values))
    print("     " + "  ".join(f"{x} {eta2(s[x], cle + '|' + melange):.2f}" for x in MESURES) + ")")

    # C2 : deux individus de lots différents, même jour vs jours différents
    med = z.groupby(["id_individu", "date_prise"])[MESURES].median().reset_index()
    v = med[MESURES].values
    d = np.linalg.norm(v[:, None] - v[None], axis=2)
    meme, diff = [], []
    for a in range(len(med)):
        for b in range(a + 1, len(med)):
            if med.id_individu[a][:5] == med.id_individu[b][:5]:
                continue  # même lot : on l'écarte (même lot = souvent même famille)
            (meme if med.date_prise[a] == med.date_prise[b] else diff).append(d[a, b])
    print(f"\nC2. Individus de LOTS DIFFÉRENTS (médiane par individu et par jour) :"
          f"\n    même jour : distance moyenne {np.mean(meme):.2f} ({len(meme)} paires) ;"
          f" jours différents : {np.mean(diff):.2f} ({len(diff)} paires)")
    print("Lecture : si le jour comptait beaucoup, le même jour donnerait une distance nettement plus petite (C2)"
          "\net le jour expliquerait bien plus que le hasard (C1).")


# --------------------------------------------------------------------------
# 3. Figures
# --------------------------------------------------------------------------
def figure_mesures(m: pd.DataFrame, sortie: Path) -> None:
    ordre = m.groupby("id_individu").lot.first().sort_values().index
    couleurs = plt.cm.tab20(np.linspace(0, 1, m.lot.nunique()))
    coul_lot = dict(zip(sorted(m.lot.unique()), couleurs))
    fig, axes = plt.subplots(len(MESURES), 1, figsize=(12, 2.0 * len(MESURES)), sharex=True)
    pos = {ind: k for k, ind in enumerate(ordre)}
    rng = np.random.default_rng(0)
    for ax, x in zip(axes, MESURES):
        ax.scatter(m.id_individu.map(pos) + rng.uniform(-0.25, 0.25, len(m)), m[x], s=5, alpha=0.6,
                   c=[coul_lot[l] for l in m.lot])
        ax.set_ylabel(x, fontsize=8)
        ax.grid(axis="y", color="#e7e7e7")
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[-1].set_xticks(range(len(ordre)), [f"{i} ({m[m.id_individu == i].famille.iloc[0][:10]})" for i in ordre],
                        rotation=70, fontsize=7)
    axes[0].set_title("Mesures techniques par individu (une couleur par lot, toutes les images micro)",
                      fontsize=10, fontweight="bold", color=TEXTE)
    fig.tight_layout()
    sortie.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(sortie, dpi=100)
    plt.close(fig)
    print(f"\nFigure écrite : {sortie}")


def planche_dates(m: pd.DataFrame, racine: Path, sortie: Path) -> None:
    ex = m.groupby(["id_individu", "date_prise"]).head(1).sort_values(["id_individu", "date_prise"])
    ex = ex.groupby("id_individu").head(6)  # au plus 6 dates différentes par individu
    x0, y0, x1, y1 = DATE_BOITE
    cw, ch = x1 - x0, y1 - y0
    marge = 14
    lignes = ex.id_individu.unique()
    planche = Image.new("RGB", (6 * (cw + 4) + 120, len(lignes) * (ch + marge)), "white")
    from PIL import ImageDraw

    dessin = ImageDraw.Draw(planche)
    for k, ind in enumerate(lignes):
        y = k * (ch + marge)
        dessin.text((2, y + ch // 2), ind, fill="black")
        for j, r in enumerate(ex[ex.id_individu == ind].itertuples(index=False)):
            with Image.open(racine / "micro" / ind / r.nom_image) as im:
                coin = im.convert("RGB").crop(DATE_BOITE)
            planche.paste(coin, (120 + j * (cw + 4), y))
            dessin.text((120 + j * (cw + 4), y + ch), f"lu : {r.date_prise}", fill="black")
    sortie.parent.mkdir(parents=True, exist_ok=True)
    planche.save(sortie, quality=80)
    print(f"Planche des dates écrite : {sortie} ({len(ex)} vignettes)")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--csv", default="data/raw/dataset_nacre_train.csv")
    p.add_argument("--racine", default="data/raw")
    p.add_argument("--cache", default="data/processed/mesures_pixels_micro.csv")
    p.add_argument("--figure", default="figures/images/mesures_par_individu.png")
    p.add_argument("--planche", default="figures/images/dates_incrustees.jpg")
    p.add_argument("--grossissement", default="200x1500")
    p.add_argument("--recalculer", action="store_true")
    a = p.parse_args()

    cache = Path(a.cache)
    if cache.exists() and not a.recalculer:
        print(f"Cache relu : {cache}")
    else:
        print("Mesure des images micro (centre 1024 x 1024, réduit de moitié)...")
        m = construire(Path(a.csv), Path(a.racine))
        cache.parent.mkdir(parents=True, exist_ok=True)
        m.to_csv(cache, index=False)
        print(f"Cache écrit : {cache} ({len(m)} images)")
    m = pd.read_csv(cache, dtype={"lot": str, "zone": str, "date_prise": str})
    if "date_prise" not in m.columns:  # cache de la version 1 : on ne relit que les dates
        print("Lecture des dates incrustées (le reste du cache est gardé)...")
        racine = Path(a.racine) / "micro"
        m["date_prise"] = [date_image(racine / i / n) for i, n in zip(m.id_individu, m.nom_image)]
        m.drop(columns=["signature_date"], errors="ignore").to_csv(cache, index=False)
        m = m.drop(columns=["signature_date"], errors="ignore")

    pd.set_option("display.width", 200)
    print("\nMédiane des mesures par grossissement :")
    print(m.groupby("grossissement")[MESURES].median().round(3).to_string())
    analyse_dates(m)
    analyse_variance(m)
    analyse_prediction(m, a.grossissement)
    analyse_jour(m)
    figure_mesures(m, Path(a.figure))
    planche_dates(m, Path(a.racine), Path(a.planche))


if __name__ == "__main__":
    main()
