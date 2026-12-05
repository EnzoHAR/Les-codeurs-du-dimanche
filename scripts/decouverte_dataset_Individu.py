"""Étape 1a : découverte du dataset nacre du point de vue des INDIVIDUS (CSV seulement).

Script jumeau : decouverte_dataset_Photo.py (mêmes questions, comptées en photos).

On n'ouvre aucune image ici. Le CSV décrit chaque image (une ligne = une image) :
sa taxonomie (classe > ordre > famille > genre > espece), son identifiant
(lot > individu > pièce > zone) et sa prise de vue (micro ou macro).

Question à laquelle ce script répond : « Qu'est-ce qu'on a vraiment dans les
données, et combien d'exemples avons-nous pour apprendre chaque catégorie ? »

L'unité qui compte est l'INDIVIDU (un coquillage), pas l'image : toutes les
images d'un même coquillage se ressemblent, donc 100 images d'un seul individu
n'apprennent qu'un seul exemple au modèle.

Lancement (depuis la racine du projet, dans le conteneur) :
    python scripts/decouverte_dataset_Individu.py
Options :
    python scripts/decouverte_dataset_Individu.py --csv data/raw/dataset_nacre_train.csv --sortie figures/individus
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


def croiser_individus(df: pd.DataFrame, lignes: str, colonnes: str) -> pd.DataFrame:
    """Nombre d'INDIVIDUS distincts pour chaque couple (lignes, colonnes)."""
    return df.pivot_table(index=lignes, columns=colonnes, values="id_individu", aggfunc="nunique", fill_value=0)


# --------------------------------------------------------------------------
# 3. Les analyses, une par figure
# --------------------------------------------------------------------------
def volumes(df: pd.DataFrame, sortie: Path) -> None:
    print("\n=== 1. Volumes par modalité (micro / macro) ===")
    t = df.groupby("dossier").agg(
        images=("nom_image", "size"),
        individus=("id_individu", "nunique"),
        pieces=("id_piece", "nunique"),
        zones=("id_zone", "nunique"),
    )
    t.loc["total (distincts)"] = [
        len(df), df["id_individu"].nunique(), df["id_piece"].nunique(), df["id_zone"].nunique()
    ]
    print(t.to_string())

    # Attention : un même individu (ou une même pièce) peut avoir des photos micro
    # ET macro. Il est alors compté dans les deux colonnes ci-dessus, mais une
    # seule fois dans le total. D'où 27 + 5 = 32, mais 28 individus distincts.
    def repartition(colonne: str) -> pd.Series:
        modalites_par_id = df.groupby(colonne)["dossier"].agg(set)
        return pd.Series(
            {
                "micro seul": (modalites_par_id == {"micro"}).sum(),
                "micro + macro": (modalites_par_id == {"micro", "macro"}).sum(),
                "macro seul": (modalites_par_id == {"macro"}).sum(),
            }
        )

    rep = {"individus": repartition("id_individu"), "pieces": repartition("id_piece")}
    for libelle, r in [("Individus distincts", rep["individus"]), ("Pièces distinctes", rep["pieces"])]:
        print(f"\n{libelle} : {r.sum()} = " + " + ".join(f"{v} ({k})" for k, v in r.items()))
    commun = sorted(df.groupby("id_individu")["dossier"].nunique().loc[lambda x: x == 2].index)
    seulement_macro = sorted(set(df.loc[df.dossier == "macro", "id_individu"]) - set(commun))
    print(f"Individus vus en micro ET en macro : {commun}")
    print(f"Individus seulement en macro (aucune photo micro dans ce CSV) : {seulement_macro}")

    couleurs_rep = [BLEU, "#00b894", ORANGE]  # micro seul, les deux, macro seul
    fig, axes = plt.subplots(1, 4, figsize=(12.5, 3.2), gridspec_kw={"width_ratios": [0.8, 1.15, 1.15, 0.8]})
    panneaux = [
        ("Images", t.loc[["micro", "macro"], "images"], [BLEU, ORANGE]),
        (f"Individus : {rep['individus'].sum()} distincts", rep["individus"], couleurs_rep),
        (f"Pièces : {rep['pieces'].sum()} distinctes", rep["pieces"], couleurs_rep),
        ("Zones (micro seulement)", t.loc[["micro"], "zones"], [BLEU]),
    ]
    for ax, (titre, serie, couleurs) in zip(axes, panneaux):
        ax.bar(serie.index, serie.values, color=couleurs, width=0.6)
        for x, v in enumerate(serie.values):
            ax.text(x, v, f"{v}", ha="center", va="bottom", color=TEXTE)
        ax.set_title(titre, loc="left")
        ax.grid(axis="x", visible=False)
        ax.set_ylim(0, max(serie.max(), 1) * 1.2)
        ax.tick_params(axis="x", labelsize=8)
    fig.suptitle("Combien de données par modalité ?", x=0.01, ha="left", fontweight="bold")
    sauver(fig, sortie, "01_volumes_par_modalite.png")


def individus_par_niveau(df: pd.DataFrame, sortie: Path) -> None:
    print("\n=== 2. Individus par catégorie, à chaque niveau taxonomique ===")
    ind = df.drop_duplicates("id_individu")
    fig, axes = plt.subplots(2, 3, figsize=(13, 6.5))
    axes = axes.ravel()
    axes[-1].axis("off")  # 5 niveaux pour 6 cases : la dernière reste vide
    for ax, niveau in zip(axes, NIVEAUX):
        s = ind[niveau].value_counts()
        print(f"\n{niveau} :\n{s.to_string()}")
        barres_horizontales(ax, s, niveau)
    fig.suptitle(
        f"Nombre d'individus par catégorie ({ind.shape[0]} individus au total, Inconnu en gris)",
        x=0.01, ha="left", fontweight="bold",
    )
    sauver(fig, sortie, "02_individus_par_niveau.png")


def part_inconnu(df: pd.DataFrame, sortie: Path) -> None:
    print("\n=== 3. Part d'Inconnu ===")
    ind = df.drop_duplicates("id_individu")
    t = pd.DataFrame(
        {
            "% individus": (ind[NIVEAUX] == INCONNU).mean() * 100,
            "% images": (df[NIVEAUX] == INCONNU).mean() * 100,
        }
    ).round(1)
    print(t.to_string())

    # Jusqu'où connaît-on la taxonomie de chaque individu ?
    # On descend classe -> ordre -> famille -> genre -> espece et on regarde
    # le dernier niveau connu. La classe et l'ordre sont toujours connus, donc
    # chaque individu tombe dans l'une des 4 cases ci-dessous.
    def dernier_connu(ligne):
        connu = [n for n in NIVEAUX if ligne[n] != INCONNU]
        return connu[-1] if connu else "aucun"

    cases = {
        "ordre": "s'arrête à l'ordre\n(famille inconnue)",
        "famille": "s'arrête à la famille\n(genre inconnu)",
        "genre": "s'arrête au genre\n(espèce inconnue)",
        "espece": "connu jusqu'à\nl'espèce",
    }
    precis = ind.apply(dernier_connu, axis=1).value_counts().reindex(list(cases), fill_value=0)
    print(f"\nJusqu'où la taxonomie est connue (nombre d'individus) :\n{precis.to_string()}")

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.4))
    y = np.arange(len(NIVEAUX))
    a1.barh(y - 0.2, t["% individus"], height=0.38, color=BLEU, label="% des individus")
    a1.barh(y + 0.2, t["% images"], height=0.38, color=ORANGE, label="% des images")
    a1.set_yticks(y, NIVEAUX)
    a1.invert_yaxis()
    a1.set_xlim(0, 100)
    a1.set_title("Part d'« Inconnu » par niveau", loc="left")
    a1.legend(frameon=False, loc="upper right")
    for yy, (pi, pim) in enumerate(zip(t["% individus"], t["% images"])):
        a1.text(max(pi, pim) + 1, yy, f"{pi:.0f} % / {pim:.0f} %", va="center", color=TEXTE, fontsize=8)
    a1.grid(axis="y", visible=False)

    a2.bar([cases[k] for k in precis.index], precis.values, color=BLEU, width=0.6)
    for x, v in enumerate(precis.values):
        a2.text(x, v, f"{v}", ha="center", va="bottom", color=TEXTE)
    a2.set_ylim(0, precis.max() * 1.2)
    a2.tick_params(axis="x", labelsize=8)
    a2.set_ylabel("nombre d'individus")
    a2.set_title(f"Jusqu'où connaît-on chaque individu ? ({len(ind)} individus)", loc="left")
    a2.grid(axis="x", visible=False)
    sauver(fig, sortie, "03_part_inconnu.png")


def croisements(df: pd.DataFrame, sortie: Path) -> None:
    print("\n=== 4. Croisements (nombre d'individus) ===")
    paires = [
        ("ordre", "classe", "04a_ordre_selon_classe.png"),
        ("famille", "ordre", "04b_famille_selon_ordre.png"),
        ("genre", "famille", "04c_genre_selon_famille.png"),
        ("espece", "genre", "04d_espece_selon_genre.png"),
    ]
    for lig, col, nom in paires:
        t = croiser_individus(df, lig, col)
        print(f"\n{lig} x {col} :\n{t.to_string()}")
        fig, ax = plt.subplots(figsize=(max(5.0, 2.5 + 0.75 * t.shape[1]), 1.2 + 0.4 * t.shape[0]))
        carte_chaleur(ax, t, f"Individus : {lig} selon {col}", col, lig)
        sauver(fig, sortie, nom)

    # La hiérarchie complète, en une seule table lisible
    arbre = df.drop_duplicates("id_individu").groupby(NIVEAUX).size().rename("individus")
    print(f"\nArbre taxonomique complet :\n{arbre.to_string()}")


def lots(df: pd.DataFrame, sortie: Path) -> None:
    print("\n=== 5. Taxon selon le lot ===")
    print("(Le lot est un rangement de musée, sans sens biologique : on vérifie s'il")
    print(" est mélangé avec la taxonomie, ce qui pourrait tromper un modèle.)")
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.2))
    for ax, niveau in zip(axes, ["famille", "genre"]):
        t = croiser_individus(df, niveau, "lot")
        t = t[sorted(t.columns, key=int)]
        print(f"\n{niveau} x lot :\n{t.to_string()}")
        carte_chaleur(ax, t, f"Individus : {niveau} selon le lot", "lot", niveau)
    sauver(fig, sortie, "05_taxon_selon_lot.png")

    # Combien de catégories différentes par lot ? 1 = le lot "révèle" la catégorie
    n = df.drop_duplicates("id_individu").groupby("lot")[["famille", "genre"]].nunique()
    n = n.sort_index(key=lambda idx: idx.astype(int))
    print(f"\nNombre de familles / genres différents dans chaque lot :\n{n.to_string()}")


def modalites(df: pd.DataFrame, sortie: Path) -> None:
    print("\n=== 6. Modalité selon la taxonomie ===")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for ax, niveau in zip(axes, ["famille", "genre"]):
        t = croiser_individus(df, niveau, "dossier")[["micro", "macro"]]
        print(f"\n{niveau} x modalité :\n{t.to_string()}")
        carte_chaleur(ax, t, f"Individus : {niveau} selon la modalité", "modalité", niveau)
    sauver(fig, sortie, "06_modalite_selon_taxon.png")


def images_par_individu(df: pd.DataFrame, sortie: Path) -> None:
    print("\n=== 7. Images, pièces et zones par individu ===")
    t = df.pivot_table(index="id_individu", columns="dossier", values="nom_image", aggfunc="size", fill_value=0)
    t = t.reindex(columns=["micro", "macro"], fill_value=0)
    info = df.groupby("id_individu").agg(
        famille=("famille", "first"),
        pieces=("id_piece", "nunique"),
        zones_micro=("id_zone", "nunique"),
    )
    t = t.join(info).sort_values(["famille", "micro"])
    print(t.to_string())
    total = t[["micro", "macro"]].sum(axis=1)
    print(f"\nImages par individu : min {total.min()}, médiane {total.median():.0f}, max {total.max()}")

    fig, ax = plt.subplots(figsize=(9, 0.28 * len(t) + 1.2))
    y = np.arange(len(t))
    ax.barh(y, t["micro"], color=BLEU, height=0.7, label="micro")
    ax.barh(y, t["macro"], left=t["micro"], color=ORANGE, height=0.7, label="macro",
            edgecolor="white", linewidth=1.5)  # liseré blanc entre micro et macro
    ax.set_yticks(y, [f"{i}  ({f})" for i, f in zip(t.index, t["famille"])])
    ax.grid(axis="y", visible=False)
    ax.legend(frameon=False, loc="upper right")
    ax.set_xlabel("nombre d'images")
    ax.set_title("Images par individu (famille entre parenthèses)", loc="left")
    sauver(fig, sortie, "07_images_par_individu.png")


def prises_de_vue(df: pd.DataFrame, sortie: Path) -> None:
    print("\n=== 8. Prises de vue ===")
    micro = df[df["dossier"] == "micro"]
    ordre_g = ["200x200", "200x500", "200x1500"]
    g = micro.pivot_table(index="famille", columns="grossissement", values="nom_image", aggfunc="size", fill_value=0)
    g = g.reindex(columns=ordre_g, fill_value=0)
    print(f"Images micro par famille et grossissement :\n{g.to_string()}")

    macro = df[df["dossier"] == "macro"].copy()
    macro["angle"] = macro["angle_illumination"].astype(float).astype(int)
    a = macro.pivot_table(index="id_individu", columns="angle", values="nom_image", aggfunc="size", fill_value=0)
    print(f"\nImages macro par individu et angle d'illumination (°) :\n{a.to_string()}")
    print(f"\nOuvertures macro (f/) : {macro['ouverture'].value_counts().to_dict()}")
    print(f"Vitesses d'obturation macro : {macro['vitesse_obturation_(s)'].nunique()} valeurs différentes")

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 3.6), gridspec_kw={"width_ratios": [1, 1.6]})
    carte_chaleur(a1, g, "Micro : images par grossissement", "grossissement", "famille")
    carte_chaleur(a2, a, "Macro : images par angle d'illumination", "angle (°)", "individu")
    sauver(fig, sortie, "08_prises_de_vue.png")


# --------------------------------------------------------------------------
def main() -> None:
    racine = Path(__file__).resolve().parents[1]
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--csv", type=Path, default=racine / "data/raw/dataset_nacre_train.csv")
    p.add_argument("--sortie", type=Path, default=racine / "figures" / "individus")
    args = p.parse_args()

    args.sortie.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 200)
    df = charger(args.csv)

    verifier(df)
    volumes(df, args.sortie)
    individus_par_niveau(df, args.sortie)
    part_inconnu(df, args.sortie)
    croisements(df, args.sortie)
    lots(df, args.sortie)
    modalites(df, args.sortie)
    images_par_individu(df, args.sortie)
    prises_de_vue(df, args.sortie)
    print(f"\nTerminé. Figures dans : {args.sortie}")


if __name__ == "__main__":
    main()
