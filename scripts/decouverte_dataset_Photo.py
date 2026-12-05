"""Étape 1b : découverte du dataset nacre du point de vue des PHOTOS (CSV seulement).

Script jumeau de decouverte_dataset_Individu.py : on se pose les mêmes questions,
mais on compte des photos (une ligne du CSV = une photo) au lieu d'individus.

Pourquoi les deux ? Un modèle apprend sur des photos, mais on l'évalue sur des
individus qu'il n'a jamais vus. Si une catégorie a beaucoup de photos mais peu
d'individus, le modèle croit en savoir beaucoup sur elle alors qu'il n'a vu
qu'un ou deux coquillages. Comparer les deux points de vue montre ces écarts.

On regarde aussi ce que le CSV dit de la prise de vue (grossissement en micro ;
angle d'éclairage, ouverture et vitesse d'obturation en macro), car un réglage
qui change d'un individu à l'autre peut servir de « triche » involontaire.

Lancement (depuis la racine du projet, dans le conteneur) :
    python scripts/decouverte_dataset_Photo.py
Options :
    python scripts/decouverte_dataset_Photo.py --csv data/raw/dataset_nacre_train.csv --sortie figures/photos
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # pas d'écran dans le conteneur : on écrit des PNG
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

NIVEAUX = ["classe", "ordre", "famille", "genre", "espece"]
INCONNU = "Inconnu"

# Couleurs (palette accessible, testée pour les daltoniens)
BLEU = "#257de0"
ORANGE = "#f47230"
GRIS = "#9a9a9a"
TEXTE = "#2b2b2b"
COULEUR_MODALITE = {"micro": BLEU, "macro": ORANGE}
RAMPE_BLEUE = ["#f4f8fd", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]

plt.rcParams.update(
    {
        "figure.dpi": 110,
        "savefig.dpi": 110,
        "font.size": 9,
        "axes.edgecolor": "#c2c2c2",
        "axes.labelcolor": TEXTE,
        "axes.titlesize": 10,
        "axes.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.color": TEXTE,
        "ytick.color": TEXTE,
        "axes.grid": True,
        "grid.color": "#e7e7e7",
        "grid.linewidth": 0.6,
        "axes.axisbelow": True,
    }
)


# --------------------------------------------------------------------------
# 1. Charger et préparer
# --------------------------------------------------------------------------
def charger(chemin_csv: Path) -> pd.DataFrame:
    """Lit le CSV et ajoute des identifiants uniques lisibles."""
    df = pd.read_csv(chemin_csv, dtype=str)  # tout en texte : rien n'est « deviné »

    # Le numéro d'individu ne suffit pas : "individu 1" existe dans plusieurs lots.
    # Identifiant unique d'un coquillage = lot + individu (ex. lot03_ind1).
    df["id_individu"] = "lot" + df["lot"].str.zfill(2) + "_ind" + df["individu"]
    df["id_piece"] = df["id_individu"] + "_" + df["piece"]

    # Micro : la zone est le numéro dans le nom du fichier
    #   P2g_3-1a_2_200x500.tif -> zone 2 ; Ech1_3_200x1500.tif -> zone 3
    # (le dictionnaire annonce un sous-dossier par zone, mais dans ce CSV le
    #  sous-dossier est celui de l'individu : on lit donc la zone dans le nom).
    micro = df["dossier"] == "micro"
    num_zone = df.loc[micro, "nom_image"].str.extract(r"_(\d+)_200x\d+\.tif$", expand=False)
    df.loc[micro, "id_zone"] = df.loc[micro, "id_piece"] + "_zone" + num_zone.str.zfill(2)
    return df


def verifier(df: pd.DataFrame) -> None:
    """Quelques contrôles de cohérence : on vérifie avant de compter."""
    print("\n=== Contrôles de cohérence ===")
    print(f"Lignes (images) : {len(df)} | colonnes : {len(df.columns)}")
    print(f"Doublons de chemin d'image : {df.duplicated(['dossier', 'sous_dossier', 'nom_image']).sum()}")

    # Un coquillage n'a qu'une seule taxonomie : chaque individu doit avoir
    # une seule valeur par niveau.
    nb = df.groupby("id_individu")[NIVEAUX].nunique()
    print(f"Individus avec une taxonomie contradictoire : {(nb > 1).any(axis=1).sum()}")

    micro = df[df["dossier"] == "micro"]
    print(f"Images micro dont la zone n'a pas pu être lue : {micro['id_zone'].isna().sum()}")
    par_zone = micro.groupby("id_zone")["grossissement"].nunique()
    print(f"Zones micro avec les 3 grossissements : {(par_zone == 3).sum()} / {len(par_zone)}")

    # Une catégorie "Inconnu" au-dessus d'une catégorie connue serait bizarre
    # (genre connu mais famille inconnue, par exemple).
    ind = df.drop_duplicates("id_individu")
    trous = 0
    for haut, bas in zip(NIVEAUX[:-1], NIVEAUX[1:]):
        trous += ((ind[haut] == INCONNU) & (ind[bas] != INCONNU)).sum()
    print(f"Individus avec un niveau connu sous un niveau inconnu : {trous}")

    # Un même nom d'espèce peut exister dans deux genres différents :
    # l'espèce ne se lit qu'avec son genre (ex. Pinctada margaritifera).
    connues = ind[ind["espece"] != INCONNU]
    homonymes = connues.groupby("espece")["genre"].unique()
    homonymes = homonymes[homonymes.apply(len) > 1]
    for esp, genres in homonymes.items():
        print(f"Attention : l'espèce « {esp} » existe dans plusieurs genres : {list(genres)}")


# --------------------------------------------------------------------------
# 2. Petits outils graphiques
# --------------------------------------------------------------------------
def sauver(fig, dossier: Path, nom: str) -> None:
    fig.tight_layout()
    chemin = dossier / nom
    fig.savefig(chemin, facecolor="white", bbox_inches="tight", pad_inches=0.15)  # rien de coupé
    plt.close(fig)
    print(f"  -> figure : {chemin}")


def barres_horizontales(ax, serie: pd.Series, titre: str, couleur=BLEU) -> None:
    """Barres triées, la catégorie Inconnu en gris, valeur écrite au bout."""
    serie = serie.sort_values()
    couleurs = [GRIS if str(k) == INCONNU else couleur for k in serie.index]
    ax.barh(serie.index.astype(str), serie.values, color=couleurs, height=0.7)
    for y, v in enumerate(serie.values):
        ax.text(v, y, f" {v}", va="center", color=TEXTE, fontsize=8)
    ax.set_title(titre, loc="left")
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, serie.max() * 1.18)


def carte_chaleur(ax, table: pd.DataFrame, titre: str, xlabel: str, ylabel: str) -> None:
    """Tableau croisé dessiné : plus la case est foncée, plus il y a d'individus.
    Le nombre est écrit dans chaque case ; une case vide = 0."""
    valeurs = table.values.astype(float)
    cmap = matplotlib.colors.ListedColormap(RAMPE_BLEUE)
    vmax = max(valeurs.max(), 1)
    ax.imshow(np.where(valeurs == 0, np.nan, valeurs), cmap=cmap, vmin=0, vmax=vmax, aspect="auto")
    ax.set_xticks(range(table.shape[1]), table.columns.astype(str), rotation=40, ha="right")
    ax.set_yticks(range(table.shape[0]), table.index.astype(str))
    ax.grid(False)
    for i in range(table.shape[0]):
        for j in range(table.shape[1]):
            v = int(valeurs[i, j])
            if v:
                fonce = v > vmax * 0.55
                ax.text(j, i, v, ha="center", va="center", fontsize=8, color="white" if fonce else TEXTE)
    ax.set_title(titre, loc="left")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    for s in ax.spines.values():
        s.set_visible(False)


def croiser_photos(df: pd.DataFrame, lignes: str, colonnes: str) -> pd.DataFrame:
    """Nombre de PHOTOS pour chaque couple (lignes, colonnes)."""
    return pd.crosstab(df[lignes], df[colonnes])


def en_secondes(vitesse: pd.Series) -> pd.Series:
    """Vitesse d'obturation écrite en texte ("1/4") -> nombre de secondes (0.25)."""
    parties = vitesse.str.split("/", expand=True).astype(float)
    return parties[0] / parties[1] if parties.shape[1] == 2 else parties[0]


# --------------------------------------------------------------------------
# 3. Les analyses, une par figure
# --------------------------------------------------------------------------
def volumes(df: pd.DataFrame, sortie: Path) -> None:
    print("\n=== 1. Combien de photos, et de quel type ? ===")
    par_modalite = df["dossier"].value_counts().reindex(["micro", "macro"])
    print(f"Photos par modalité :\n{par_modalite.to_string()}")

    micro = df[df["dossier"] == "micro"]
    gross = micro["grossissement"].value_counts().reindex(["200x200", "200x500", "200x1500"])
    print(f"\nMicro, photos par grossissement :\n{gross.to_string()}")

    macro = df[df["dossier"] == "macro"]
    angles = macro["angle_illumination"].astype(float).astype(int).value_counts().sort_index()
    print(f"\nMacro, photos par angle d'illumination (°) :\n{angles.to_string()}")

    fig, axes = plt.subplots(1, 3, figsize=(12, 3), gridspec_kw={"width_ratios": [0.7, 1, 1.8]})
    for ax, s, titre, couleur in [
        (axes[0], par_modalite, "Photos par modalité", None),
        (axes[1], gross, "Micro : par grossissement", BLEU),
        (axes[2], angles, "Macro : par angle d'éclairage (°)", ORANGE),
    ]:
        couleurs = [COULEUR_MODALITE[m] for m in s.index] if couleur is None else couleur
        ax.bar(s.index.astype(str), s.values, color=couleurs, width=0.65)
        for x, v in enumerate(s.values):
            ax.text(x, v, f"{v}", ha="center", va="bottom", color=TEXTE, fontsize=8)
        ax.set_title(titre, loc="left")
        ax.grid(axis="x", visible=False)
        ax.set_ylim(0, s.max() * 1.18)
    sauver(fig, sortie, "01_volumes_photos.png")


def photos_par_niveau(df: pd.DataFrame, sortie: Path) -> None:
    print("\n=== 2. Photos par catégorie, à chaque niveau taxonomique ===")
    fig, axes = plt.subplots(2, 3, figsize=(13, 6.5))
    axes = axes.ravel()
    axes[-1].axis("off")  # 5 niveaux pour 6 cases : la dernière reste vide
    for ax, niveau in zip(axes, NIVEAUX):
        s = df[niveau].value_counts()
        print(f"\n{niveau} :\n{s.to_string()}")
        barres_horizontales(ax, s, niveau)
    fig.suptitle(
        f"Nombre de photos par catégorie ({len(df)} photos au total, Inconnu en gris)",
        x=0.01, ha="left", fontweight="bold",
    )
    sauver(fig, sortie, "02_photos_par_niveau.png")


def photos_contre_individus(df: pd.DataFrame, sortie: Path) -> None:
    print("\n=== 3. Le poids des photos face au poids des individus ===")
    print("(Si une catégorie pèse bien plus en photos qu'en individus, le modèle")
    print(" la verra souvent, mais toujours sur les mêmes coquillages.)")
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
    for ax, niveau in zip(axes, ["famille", "genre"]):
        t = pd.DataFrame(
            {
                "% photos": df[niveau].value_counts(normalize=True) * 100,
                "% individus": df.drop_duplicates("id_individu")[niveau].value_counts(normalize=True) * 100,
            }
        ).fillna(0)
        t["photos par individu"] = (
            df[niveau].value_counts() / df.groupby(niveau)["id_individu"].nunique()
        ).round(1)
        t = t.sort_values("% photos")
        print(f"\n{niveau} :\n{t.round(1).to_string()}")

        y = np.arange(len(t))
        ax.barh(y + 0.2, t["% photos"], height=0.38, color=BLEU, label="% des photos")
        ax.barh(y - 0.2, t["% individus"], height=0.38, color=ORANGE, label="% des individus")
        ax.set_yticks(y, t.index)
        ax.grid(axis="y", visible=False)
        ax.set_title(f"{niveau} : part des photos et des individus", loc="left")
        ax.legend(frameon=False, loc="lower right")
        ax.set_xlabel("%")
    sauver(fig, sortie, "03_photos_contre_individus.png")


def part_inconnu(df: pd.DataFrame, sortie: Path) -> None:
    print("\n=== 4. Part de photos « Inconnu », selon la modalité ===")
    t = df.groupby("dossier")[NIVEAUX].agg(lambda s: (s == INCONNU).mean() * 100).T
    t = t[["micro", "macro"]].round(1)
    t["toutes"] = ((df[NIVEAUX] == INCONNU).mean() * 100).round(1)
    print(t.to_string())

    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    y = np.arange(len(NIVEAUX))
    ax.barh(y - 0.2, t["micro"], height=0.38, color=BLEU, label="photos micro")
    ax.barh(y + 0.2, t["macro"], height=0.38, color=ORANGE, label="photos macro")
    ax.set_yticks(y, NIVEAUX)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("% de photos dont le niveau est « Inconnu »")
    ax.set_title("Part d'« Inconnu » en photos, par niveau", loc="left")
    ax.legend(frameon=False, loc="lower right")
    ax.grid(axis="y", visible=False)
    sauver(fig, sortie, "04_part_inconnu_photos.png")


def croisements(df: pd.DataFrame, sortie: Path) -> None:
    print("\n=== 5. Croisements (nombre de photos) ===")
    paires = [
        ("ordre", "classe", "05a_ordre_selon_classe.png"),
        ("famille", "ordre", "05b_famille_selon_ordre.png"),
        ("genre", "famille", "05c_genre_selon_famille.png"),
        ("espece", "genre", "05d_espece_selon_genre.png"),
    ]
    for lig, col, nom in paires:
        t = croiser_photos(df, lig, col)
        print(f"\n{lig} x {col} :\n{t.to_string()}")
        fig, ax = plt.subplots(figsize=(max(5.0, 2.5 + 0.75 * t.shape[1]), 1.2 + 0.4 * t.shape[0]))
        carte_chaleur(ax, t, f"Photos : {lig} selon {col}", col, lig)
        sauver(fig, sortie, nom)


def lots(df: pd.DataFrame, sortie: Path) -> None:
    print("\n=== 6. Taxon selon le lot (en photos) ===")
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.2))
    for ax, niveau in zip(axes, ["famille", "genre"]):
        t = croiser_photos(df, niveau, "lot")
        t = t[sorted(t.columns, key=int)]
        print(f"\n{niveau} x lot :\n{t.to_string()}")
        carte_chaleur(ax, t, f"Photos : {niveau} selon le lot", "lot", niveau)
    sauver(fig, sortie, "06_taxon_selon_lot.png")


def modalites(df: pd.DataFrame, sortie: Path) -> None:
    print("\n=== 7. Modalité et grossissement selon la taxonomie (en photos) ===")
    micro = df[df["dossier"] == "micro"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 3.8))
    for ax, niveau in zip(axes[:2], ["famille", "genre"]):
        t = croiser_photos(df, niveau, "dossier")[["micro", "macro"]]
        print(f"\n{niveau} x modalité :\n{t.to_string()}")
        carte_chaleur(ax, t, f"Photos : {niveau} selon la modalité", "modalité", niveau)
    g = croiser_photos(micro, "famille", "grossissement")[["200x200", "200x500", "200x1500"]]
    print(f"\nfamille x grossissement (micro) :\n{g.to_string()}")
    carte_chaleur(axes[2], g, "Micro : famille selon le grossissement", "grossissement", "famille")
    sauver(fig, sortie, "07_modalite_selon_taxon.png")


def concentration(df: pd.DataFrame, sortie: Path) -> None:
    print("\n=== 8. Comment les photos se répartissent dans la hiérarchie ===")
    micro = df[df["dossier"] == "micro"]
    par_individu = df.groupby("id_individu").size()
    par_piece = df.groupby("id_piece").size()
    par_zone = micro.groupby("id_zone").size()
    for nom, s in [("individu", par_individu), ("pièce", par_piece), ("zone (micro)", par_zone)]:
        print(f"Photos par {nom:<13}: min {s.min():>3}, médiane {s.median():>5.0f}, max {s.max():>3} ({len(s)} groupes)")

    # Dans chaque famille, quelle part des photos vient de son plus gros individu ?
    # Proche de 100 % = la famille n'est en pratique qu'UN coquillage photographié.
    t = df.groupby(["famille", "id_individu"]).size().rename("photos").reset_index()
    resume = t.groupby("famille").agg(
        photos=("photos", "sum"), individus=("id_individu", "nunique"), max_un_individu=("photos", "max")
    )
    resume["% du plus gros individu"] = (resume["max_un_individu"] / resume["photos"] * 100).round(0)
    resume = resume.sort_values("% du plus gros individu")
    print(f"\nPar famille :\n{resume.to_string()}")

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 3.6))
    a1.hist(par_individu.values, bins=range(0, par_individu.max() + 10, 5), color=BLEU, edgecolor="white")
    a1.set_title("Nombre de photos par individu", loc="left")
    a1.set_xlabel("photos d'un individu")
    a1.set_ylabel("nombre d'individus")
    a1.grid(axis="x", visible=False)

    a2.barh(resume.index, resume["% du plus gros individu"], color=BLEU, height=0.7)
    for y, (p, n) in enumerate(zip(resume["% du plus gros individu"], resume["individus"])):
        a2.text(p, y, f" {p:.0f} %  ({n} ind.)", va="center", color=TEXTE, fontsize=8)
    a2.set_xlim(0, 125)
    a2.set_title("Part des photos d'une famille venant de son plus gros individu", loc="left")
    a2.set_xlabel("%")
    a2.grid(axis="y", visible=False)
    sauver(fig, sortie, "08_concentration_photos.png")


def reglages_macro(df: pd.DataFrame, sortie: Path) -> None:
    print("\n=== 9. Réglages de l'appareil en macro ===")
    print("(Même éclairage pour tous, mais l'appareil adapte vitesse et ouverture.")
    print(" Si ces réglages diffèrent d'un individu à l'autre, ils « trahissent »")
    print(" l'individu et un modèle pourrait les apprendre au lieu de la nacre.)")
    macro = df[df["dossier"] == "macro"].copy()
    macro["angle"] = macro["angle_illumination"].astype(float).astype(int)
    macro["vitesse_s"] = en_secondes(macro["vitesse_obturation_(s)"])

    o = croiser_photos(macro, "id_individu", "ouverture")
    print(f"\nPhotos par individu et ouverture (f/) :\n{o.to_string()}")
    v = macro.groupby("id_individu")["vitesse_s"].describe()[["min", "50%", "max"]].rename(columns={"50%": "médiane"})
    print(f"\nVitesse d'obturation par individu (secondes) :\n{v.round(3).to_string()}")
    va = macro.pivot_table(index="id_individu", columns="angle", values="vitesse_s", aggfunc="median")
    print(f"\nVitesse médiane (s) par individu et angle :\n{va.round(3).to_string()}")

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 3.8), gridspec_kw={"width_ratios": [1, 1.6]})
    carte_chaleur(a1, o, "Photos par individu et ouverture (f/)", "ouverture (f/)", "individu")

    # Vitesse selon l'angle, une ligne par individu (échelle log : 1/160 s à 1/2 s)
    couleurs = [BLEU, ORANGE, "#00b894", "#f2a600", "#ee7fac"]
    marqueurs = ["o", "s", "^", "D", "v"]  # forme + couleur : lisible même sans les couleurs
    for c, m, (ind, g) in zip(couleurs, marqueurs, va.iterrows()):
        a2.plot(g.index, g.values, color=c, linewidth=2, marker=m, markersize=6, label=ind)
    a2.set_yscale("log")
    a2.set_xticks(va.columns)
    a2.set_xlabel("angle d'éclairage (°)")
    a2.set_ylabel("vitesse médiane (s, échelle log)")
    a2.set_title("Macro : vitesse d'obturation selon l'angle, par individu", loc="left")
    a2.legend(frameon=False, fontsize=8, ncol=1, loc="center left", bbox_to_anchor=(1.0, 0.5))
    sauver(fig, sortie, "09_reglages_macro.png")


# --------------------------------------------------------------------------
def main() -> None:
    racine = Path(__file__).resolve().parents[1]
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--csv", type=Path, default=racine / "data/raw/dataset_nacre_train.csv")
    p.add_argument("--sortie", type=Path, default=racine / "figures" / "photos")
    args = p.parse_args()

    args.sortie.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 200)
    df = charger(args.csv)

    verifier(df)
    volumes(df, args.sortie)
    photos_par_niveau(df, args.sortie)
    photos_contre_individus(df, args.sortie)
    part_inconnu(df, args.sortie)
    croisements(df, args.sortie)
    lots(df, args.sortie)
    modalites(df, args.sortie)
    concentration(df, args.sortie)
    reglages_macro(df, args.sortie)
    print(f"\nTerminé. Figures dans : {args.sortie}")


if __name__ == "__main__":
    main()
