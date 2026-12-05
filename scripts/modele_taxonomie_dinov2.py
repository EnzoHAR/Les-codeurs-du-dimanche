"""Modèle candidat : DINOv2 (gelé) + régression logistique, à chaque niveau de la taxonomie,
avec vote par individu et ABSTENTION (« je ne sais pas »).

Principe :
  1. Chaque image micro (3 grossissements) passe dans DINOv2 : centre 1024 x 1024 réduit à 448,
     en couleur => un vecteur de 768 nombres (« embedding »). DINOv2 n'est pas ré-entraîné.
  2. Pour chaque niveau (classe, ordre, famille, genre) et chaque grossissement, une régression
     logistique apprend à reconnaître les catégories à partir de ces vecteurs
     (normalisation -> ACP gardant 90 % de l'information -> régression logistique équilibrée).
  3. Pour un coquillage, on fait la MOYENNE des probabilités de toutes ses images
     (tous grossissements) : c'est le vote de l'individu.
  4. On descend classe -> ordre -> famille -> genre. À chaque niveau, on ne garde que les
     catégories compatibles avec le niveau du dessus (une famille de l'ordre prédit), et on
     s'arrête dès que la probabilité est sous un SEUIL : le modèle répond alors « je ne sais pas »
     pour ce niveau et tous ceux du dessous.

« Inconnu » n'est PAS une catégorie : c'est une étiquette manquante. À chaque niveau, on
entraîne seulement sur les individus connus à ce niveau. Les individus « Inconnu » reçoivent
une proposition (avec sa confiance) : ce sont des pistes, pas des réponses vérifiables.

Validation : chaque individu (27) est mis de côté à tour de rôle ; le modèle est entraîné sur
les autres et juge toutes ses images. Trois cas par niveau :
  « déjà vu »     sa vraie catégorie existe chez d'autres individus : on mesure s'il a raison ;
  « jamais vu »   il est le seul de sa catégorie (ex. Anomiidae) : le bon comportement est de
                  S'ABSTENIR (sinon il répond forcément faux) ;
  « inconnu »     étiquette manquante : on montre seulement ce qu'il propose.

Sorties :
  data/processed/dinov2_<grossissement>_448.npz   embeddings (ceux du x1500 viennent de l'étape 4b)
  data/processed/taxonomie_dinov2_individus.csv   probabilités et réponses par individu et niveau
  figures/images/taxonomie_seuil.png              couverture et justesse selon le seuil

Lancement (depuis la racine du projet, dans le conteneur) :
    python scripts/modele_taxonomie_dinov2.py
Au premier lancement, calcule les embeddings x200 et x500 (≈ 5 minutes sur CPU).
Options : --seuil 0.5 (seuil d'abstention du tableau détaillé), --grossissements 200x1500,
         --poids aucun (régression non équilibrée, pour comparer)
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

NIVEAUX = ["classe", "ordre", "famille", "genre"]
INCONNU = "Inconnu"
GROSSISSEMENTS = ["200x200", "200x500", "200x1500"]
SEUILS = [0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
TEXTE = "#2b2b2b"
COULEURS = {"classe": "#257de0", "ordre": "#f47230", "famille": "#2a9d5c", "genre": "#8a5cf5"}


# --------------------------------------------------------------------------
# 1. Données et embeddings
# --------------------------------------------------------------------------
def charger_images(csv: Path) -> pd.DataFrame:
    df = pd.read_csv(csv, dtype=str)
    df = df[df.dossier == "micro"].copy()
    df["id_individu"] = "lot" + df["lot"].str.zfill(2) + "_ind" + df["individu"]
    return df.sort_values("nom_image").reset_index(drop=True)


def embeddings(df: pd.DataFrame, gross: str, racine: Path, dossier_cache: Path, taille: int) -> np.ndarray:
    """Embeddings DINOv2 couleur d'un grossissement. Relus depuis le cache ; seules les images
    absentes du cache sont calculées, puis ajoutées au cache."""
    sous = df[df.grossissement == gross]
    cache = dossier_cache / f"dinov2_{gross}_{taille}.npz"
    noms, vecteurs = [], np.zeros((0, 768), dtype=np.float16)
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        noms, vecteurs = list(z["noms"]), z["couleur"]
    position = {n: k for k, n in enumerate(noms)}
    manquants = sous[~sous.nom_image.isin(position)]
    if len(manquants):
        from dinov2_explorer import Dino, tout_embedder

        print(f"Calcul des embeddings DINOv2 pour {len(manquants)} nouvelles images {gross}...")
        chemins = [racine / i / n for i, n in zip(manquants.id_individu, manquants.nom_image)]
        e = tout_embedder(Dino(taille), chemins, "couleur")
        noms = noms + list(manquants.nom_image)
        vecteurs = np.concatenate([vecteurs, e.astype(np.float16)]) if len(vecteurs) else e.astype(np.float16)
        np.savez_compressed(cache, noms=np.array(noms), couleur=vecteurs)
        print(f"Cache complété : {cache}")
        position = {n: k for k, n in enumerate(noms)}
    else:
        print(f"Cache relu : {cache}")
    return vecteurs[[position[n] for n in sous.nom_image]].astype(np.float32)


POIDS = "equilibre"  # "equilibre" : chaque catégorie pèse autant ; "aucun" : chaque image pèse autant


def classifieur():
    poids = "balanced" if POIDS == "equilibre" else None
    return make_pipeline(StandardScaler(), PCA(n_components=0.9, random_state=0),
                         LogisticRegression(max_iter=3000, C=0.1, class_weight=poids))


# --------------------------------------------------------------------------
# 2. Validation : chaque individu mis de côté, probabilités moyennes par niveau
# --------------------------------------------------------------------------
def valider(df: pd.DataFrame, emb: dict[str, np.ndarray]) -> pd.DataFrame:
    individus = df.groupby("id_individu")[NIVEAUX].first()
    lignes = []
    for ind in individus.index:
        for niv in NIVEAUX:
            probas, classes = [], None
            for gross, e in emb.items():
                d = df[df.grossissement == gross].reset_index(drop=True)
                appr = ((d.id_individu != ind) & (d[niv] != INCONNU)).to_numpy(dtype=bool)
                test = (d.id_individu == ind).to_numpy(dtype=bool)
                y = d[niv].to_numpy(dtype=object)[appr]
                if test.sum() == 0:
                    continue
                classes = sorted(set(y))
                if len(classes) == 1:
                    probas.append(np.ones((test.sum(), 1)))
                    continue
                clf = classifieur().fit(e[appr], y)
                p = pd.DataFrame(clf.predict_proba(e[test]), columns=clf.classes_)[classes].to_numpy()
                probas.append(p)
            p = np.concatenate(probas).mean(axis=0)  # vote : moyenne sur toutes les images
            vrai = individus.loc[ind, niv]
            cas = "inconnu" if vrai == INCONNU else ("déjà vu" if vrai in classes else "jamais vu")
            lignes.append({"id_individu": ind, "niveau": niv, "vrai": vrai, "cas": cas,
                           **{f"p_{c}": v for c, v in zip(classes, p)}})
        print(f"  {ind} fait")
    return pd.DataFrame(lignes)


def parents(df: pd.DataFrame) -> dict[str, dict[str, str]]:
    """Pour chaque niveau sous la classe : catégorie -> catégorie du niveau au-dessus."""
    out = {}
    for haut, bas in zip(NIVEAUX[:-1], NIVEAUX[1:]):
        connu = df[df[bas] != INCONNU]
        out[bas] = dict(zip(connu[bas], connu[haut]))
    return out


def descendre(res: pd.DataFrame, par: dict, seuil: float) -> pd.DataFrame:
    """Réponse hiérarchique de chaque individu : on s'arrête au premier niveau incertain."""
    lignes = []
    for ind, d in res.groupby("id_individu"):
        d = d.set_index("niveau")
        au_dessus, arret = None, False
        for niv in NIVEAUX:
            p = d.loc[niv].filter(like="p_").dropna()
            p.index = p.index.str[2:]
            if au_dessus is not None and niv in par:
                p = p[[c for c in p.index if par[niv].get(c) == au_dessus]]  # catégories compatibles
            if arret or p.empty or p.max() < seuil:
                arret, reponse, conf = True, "je ne sais pas", (p.max() if not p.empty else 0.0)
            else:
                reponse, conf = p.idxmax(), p.max()
                au_dessus = reponse
            lignes.append({"id_individu": ind, "niveau": niv, "vrai": d.loc[niv, "vrai"], "cas": d.loc[niv, "cas"],
                           "reponse": reponse, "confiance": round(float(conf), 2)})
    return pd.DataFrame(lignes)


def bilan(rep: pd.DataFrame) -> pd.DataFrame:
    out = {}
    for niv in NIVEAUX:
        r = rep[rep.niveau == niv]
        vu, jamais = r[r.cas == "déjà vu"], r[r.cas == "jamais vu"]
        repondu = vu[vu.reponse != "je ne sais pas"]
        out[niv] = {"individus déjà vus": len(vu),
                    "répond (couverture)": f"{len(repondu)}/{len(vu)}",
                    "juste quand il répond": f"{(repondu.reponse == repondu.vrai).sum()}/{len(repondu)}",
                    "jamais vus": len(jamais),
                    "s'abstient (bien)": f"{(jamais.reponse == 'je ne sais pas').sum()}/{len(jamais)}",
                    "inconnus : propose": int(((r.cas == "inconnu") & (r.reponse != "je ne sais pas")).sum())}
    return pd.DataFrame(out).T


def figure(res: pd.DataFrame, par: dict, sortie: Path) -> None:
    seuils = np.round(np.arange(0.3, 0.96, 0.05), 2)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for niv in NIVEAUX:
        cov, juste, absj = [], [], []
        for s in seuils:
            r = descendre(res, par, s)
            r = r[r.niveau == niv]
            vu = r[r.cas == "déjà vu"]
            rep = vu[vu.reponse != "je ne sais pas"]
            cov.append(len(rep) / max(len(vu), 1))
            juste.append((rep.reponse == rep.vrai).mean() if len(rep) else np.nan)
            j = r[r.cas == "jamais vu"]
            absj.append((j.reponse == "je ne sais pas").mean() if len(j) else np.nan)
        axes[0].plot(cov, juste, marker="o", ms=3, color=COULEURS[niv], label=niv)
        axes[1].plot(seuils, absj, marker="o", ms=3, color=COULEURS[niv], label=niv)
    axes[0].set_xlabel("couverture : part des individus « déjà vus » où le modèle répond")
    axes[0].set_ylabel("part de réponses justes")
    axes[0].set_title("Plus on exige de confiance, moins il répond, mieux il répond", fontsize=9,
                      fontweight="bold", color=TEXTE)
    axes[1].set_xlabel("seuil de confiance")
    axes[1].set_ylabel("part d'abstentions")
    axes[1].set_title("Individus d'une catégorie jamais vue : s'abstient-il ?", fontsize=9,
                      fontweight="bold", color=TEXTE)
    for ax in axes:
        ax.set_ylim(0, 1.05)
        ax.grid(color="#e7e7e7")
        ax.legend(frameon=False, fontsize=8)
        for s_ in ("top", "right"):
            ax.spines[s_].set_visible(False)
    fig.tight_layout()
    sortie.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(sortie, dpi=100)
    plt.close(fig)
    print(f"\nFigure écrite : {sortie}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--csv", default="data/raw/dataset_nacre_train.csv")
    p.add_argument("--racine", default="data/raw")
    p.add_argument("--cache", default="data/processed")
    p.add_argument("--sortie", default="data/processed/taxonomie_dinov2_individus.csv")
    p.add_argument("--figure", default="figures/images/taxonomie_seuil.png")
    p.add_argument("--grossissements", nargs="+", default=GROSSISSEMENTS)
    p.add_argument("--taille", type=int, default=448)
    p.add_argument("--seuil", type=float, default=0.5)
    p.add_argument("--poids", choices=["equilibre", "aucun"], default="equilibre",
                   help="poids des catégories dans la régression logistique")
    a = p.parse_args()
    global POIDS
    POIDS = a.poids
    if a.poids != "equilibre":
        a.sortie = a.sortie.replace(".csv", f"_{a.poids}.csv")
        a.figure = a.figure.replace(".png", f"_{a.poids}.png")
    print(f"Poids des catégories : {POIDS}")

    df = charger_images(Path(a.csv))
    df = df[df.grossissement.isin(a.grossissements)].reset_index(drop=True)
    emb = {g: embeddings(df, g, Path(a.racine) / "micro", Path(a.cache), a.taille) for g in a.grossissements}

    print(f"\nValidation : {df.id_individu.nunique()} individus mis de côté à tour de rôle, niveaux {NIVEAUX}")
    res = valider(df, emb)
    res.to_csv(a.sortie, index=False)
    par = parents(df)

    pd.set_option("display.width", 220)
    print("\n=== Sans abstention : la catégorie la plus probable est-elle la bonne ? (individus « déjà vus ») ===")
    for niv in NIVEAUX:
        r = res[(res.niveau == niv) & (res.cas == "déjà vu")]
        top = r.filter(like="p_").idxmax(axis=1).str[2:]
        print(f"  {niv:8s} : {(top == r.vrai).sum()}/{len(r)} individus")

    print("\n=== Avec abstention, selon le seuil de confiance ===")
    for s in SEUILS:
        print(f"\n-- seuil {s} --")
        print(bilan(descendre(res, par, s)).to_string())

    rep = descendre(res, par, a.seuil)
    print(f"\n=== Réponse de chaque individu (seuil {a.seuil}) : réponse (confiance) ; [vraie valeur] ===")
    t = rep.assign(txt=lambda r: r.reponse + " (" + r.confiance.astype(str) + ")"
                   + np.where(r.reponse == r.vrai, "", " [" + r.vrai + "]"))
    print(t.pivot(index="id_individu", columns="niveau", values="txt")[NIVEAUX].to_string())
    print("\nLecture : [crochets] = vraie valeur quand la réponse diffère ; « Inconnu » entre crochets ="
          " le musée ne sait pas, la réponse est alors une piste.")
    figure(res, par, Path(a.figure))


if __name__ == "__main__":
    main()
