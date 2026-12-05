"""Question 2 du sujet : pour la microstructure, quels grossissements (ou ensemble de grossissements)
sont les plus pertinents ?

On ne change PAS le modèle figé. On reprend exactement sa recette (DINOv2 gelé, centre 1024 -> 448,
normalisation -> ACP 90 % -> régression logistique équilibrée, un classifieur par grossissement,
vote = moyenne des probabilités des images de l'individu, descente « actuelle » dans le schéma
strict, abstention sous 0,5) et on fait seulement varier les images utilisées.

Trois analyses, toutes en laissant un individu de côté à tour de rôle (28 individus) :
  A. Les 7 combinaisons : x200, x500, x1500 seuls, les 3 paires, les 3 ensemble.
     Pour chaque niveau : top-1 sans abstention, réponse avec abstention (seuil 0,5),
     abstention sur les « jamais vus », et probabilité moyenne donnée à la vraie catégorie.
  B. À NOMBRE DE PHOTOS ÉGAL : avec 3 grossissements, un individu a 3 fois plus de photos.
     On tire au hasard n photos d'un individu (n = 1, 2, 3, 5, 8, 12) dans un seul grossissement
     ou dans les trois mélangés, et on regarde si le vote donne la bonne famille / le bon ordre.
     C'est la question pratique : combien de photos, et à quel grossissement, faut-il prendre ?
  C. Désaccords : pour chaque individu, la famille donnée par chaque grossissement seul.
     Les grossissements se trompent-ils sur les mêmes coquillages (redondants) ou sur des
     coquillages différents (complémentaires) ?
  D. Séance ou coquille ? Pour chaque image, sa plus proche voisine DINOv2 chez un AUTRE individu :
     est-elle du même jour de prise de vue (date lue dans data/processed/mesures_pixels_micro.csv)
     ou de la même famille ? Un grossissement qui gagnerait grâce à la séance aurait plus de
     voisines « même jour » que les autres.
  E. Le modèle figé à qui on ne donne QUE des images x200 répond-il comme avec les trois ?
     Dans le modèle figé, chaque grossissement a son propre classifieur : le classifieur x200 n'a
     vu que des images x200. Ne lui donner que du x200 revient donc à utiliser un modèle « x200 seul ».
     On compare, individu par individu et niveau par niveau, les deux réponses (seuil 0,5).

Les embeddings sont relus dans le cache (data/processed/dinov2_<gross>_448.npz) : aucune image
n'est relue, aucun calcul DINOv2. Durée ≈ 2 à 4 minutes sur CPU.

Lancement (racine du projet, dans le conteneur) :
    python scripts/q2_grossissements.py
Sorties :
    data/processed/q2_probas_images.csv.gz     probabilités de chaque image (validation croisée)
    data/processed/q2_combinaisons.csv         tableau A
    data/processed/q2_budget.csv               tableau B
    figures/questions/q2_grossissements.png    figure A + B
"""

from __future__ import annotations

import argparse
from itertools import combinations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from modele_taxonomie_dinov2 import GROSSISSEMENTS, INCONNU, charger_images, classifieur, embeddings
from modele_taxonomie_schema import NIVEAUX, NSP, descendre, preparer

COURT = {"200x200": "x200", "200x500": "x500", "200x1500": "x1500"}
SEUIL = 0.5
TEXTE, GRILLE = "#2b2b2b", "#e7e7e7"
COULEURS = {"x200": "#257de0", "x500": "#f47230", "x1500": "#2a9d5c", "3 mélangés": "#2b2b2b"}


# --------------------------------------------------------------------------
# 1. Probabilités de chaque image, individu mis de côté (une fois pour toutes)
# --------------------------------------------------------------------------
def probas_images(df: pd.DataFrame, emb: dict[str, np.ndarray]) -> pd.DataFrame:
    """Une ligne par (image, niveau) : probabilités de toutes les catégories connues du niveau.
    Chaque grossissement a son propre classifieur, comme dans le modèle figé."""
    morceaux = []
    for ind in sorted(df.id_individu.unique()):
        for niv in NIVEAUX:
            for gross, e in emb.items():
                d = df[df.grossissement == gross].reset_index(drop=True)
                appr = ((d.id_individu != ind) & (d[niv] != INCONNU)).to_numpy(dtype=bool)
                test = (d.id_individu == ind).to_numpy(dtype=bool)
                if test.sum() == 0:
                    continue
                y = d[niv].to_numpy(dtype=object)[appr]
                cl = sorted(set(y))
                if len(cl) == 1:
                    p = pd.DataFrame(np.ones((test.sum(), 1)), columns=cl)
                else:
                    p = pd.DataFrame(classifieur().fit(e[appr], y).predict_proba(e[test]), columns=cl)
                p.columns = ["p_" + c for c in p.columns]
                p.insert(0, "zone", d.zone[test].to_numpy())
                p.insert(0, "nom_image", d.nom_image[test].to_numpy())
                p.insert(0, "grossissement", COURT[gross])
                p.insert(0, "niveau", niv)
                p.insert(0, "id_individu", ind)
                morceaux.append(p)
        print(f"  {ind} fait")
    return pd.concat(morceaux, ignore_index=True)


def cas_par_individu(df: pd.DataFrame) -> pd.DataFrame:
    """vrai / cas (déjà vu, jamais vu, inconnu) par individu et niveau."""
    ind = df.groupby("id_individu")[NIVEAUX].first()
    lignes = []
    for i in ind.index:
        for niv in NIVEAUX:
            vrai = ind.loc[i, niv]
            autres = set(df.loc[(df.id_individu != i) & (df[niv] != INCONNU), niv])
            cas = "inconnu" if vrai == INCONNU else ("déjà vu" if vrai in autres else "jamais vu")
            lignes.append({"id_individu": i, "niveau": niv, "vrai": vrai, "cas": cas})
    return pd.DataFrame(lignes)


def vote(pi: pd.DataFrame, cas: pd.DataFrame, garder) -> pd.DataFrame:
    """Probabilités par individu = moyenne des images retenues (même forme que le modèle figé)."""
    sel = pi[garder(pi)]
    p = sel.groupby(["id_individu", "niveau"]).mean(numeric_only=True).reset_index()
    return cas.merge(p, on=["id_individu", "niveau"], how="inner")


# --------------------------------------------------------------------------
# A. Les 7 combinaisons de grossissements
# --------------------------------------------------------------------------
def bilan_combinaison(res: pd.DataFrame) -> dict:
    rep = descendre(res, "actuelle", SEUIL)
    out = {}
    for niv in NIVEAUX:
        r = res[(res.niveau == niv) & (res.cas == "déjà vu")]
        pv = r.filter(like="p_").astype(float)
        top = pv.idxmax(axis=1).str[2:]
        p_vrai = [row[f"p_{v}"] for v, (_, row) in zip(r.vrai, pv.iterrows())]
        a = rep[rep.niveau == niv]
        vu, jamais = a[a.cas == "déjà vu"], a[a.cas == "jamais vu"]
        dit = vu[vu.reponse != NSP]
        out[niv] = {"top1": f"{(top == r.vrai).sum()}/{len(r)}",
                    "p_vraie_moy": round(float(np.mean(p_vrai)), 2) if len(r) else np.nan,
                    "repond": f"{len(dit)}/{len(vu)}",
                    "juste": f"{(dit.reponse == dit.vrai).sum()}/{len(dit)}",
                    "jamais_vu_abstient": f"{(jamais.reponse == NSP).sum()}/{len(jamais)}"}
    return out


def analyse_combinaisons(pi: pd.DataFrame, cas: pd.DataFrame) -> pd.DataFrame:
    noms = list(COURT.values())
    combis = [c for k in (1, 2, 3) for c in combinations(noms, k)]
    lignes = []
    for c in combis:
        res = vote(pi, cas, lambda d, c=c: d.grossissement.isin(c))
        for niv, v in bilan_combinaison(res).items():
            lignes.append({"grossissements": " + ".join(c), "niveau": niv, **v})
    return pd.DataFrame(lignes)


# --------------------------------------------------------------------------
# B. À nombre de photos égal
# --------------------------------------------------------------------------
def analyse_budget(pi: pd.DataFrame, cas: pd.DataFrame, niveaux: list[str], tailles: list[int],
                   tirages: int, graine: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(graine)
    lignes = []
    for niv in niveaux:
        vus = cas[(cas.niveau == niv) & (cas.cas == "déjà vu")].set_index("id_individu").vrai
        d = pi[(pi.niveau == niv) & pi.id_individu.isin(vus.index)]
        colonnes = [c for c in d.columns if c.startswith("p_") and d[c].notna().any()]
        for source in ["x200", "x500", "x1500", "3 mélangés"]:
            s = d if source == "3 mélangés" else d[d.grossissement == source]
            for n in tailles:
                justes = []
                for ind, g in s.groupby("id_individu"):
                    P = g[colonnes].fillna(0).to_numpy()
                    k = min(n, len(P))
                    for _ in range(tirages):
                        idx = rng.choice(len(P), size=k, replace=False)
                        justes.append(colonnes[P[idx].mean(axis=0).argmax()][2:] == vus[ind])
                lignes.append({"niveau": niv, "source": source, "n_photos": n,
                               "part_individus_justes": round(float(np.mean(justes)), 3)})
    return pd.DataFrame(lignes)


# --------------------------------------------------------------------------
# D. Séance ou coquille : plus proche voisine chez un autre individu
# --------------------------------------------------------------------------
def analyse_seance(cache: Path) -> pd.DataFrame | None:
    mesures = cache / "mesures_pixels_micro.csv"
    if not mesures.exists():
        print(f"  {mesures} absent : analyse D sautée (lancer decouverte_images_pixels.py)")
        return None
    m = pd.read_csv(mesures, dtype=str).set_index("nom_image")
    lignes = []
    for gross, court in COURT.items():
        z = np.load(cache / f"dinov2_{gross}_448.npz", allow_pickle=True)
        noms = list(z["noms"])
        garde = [i for i, n in enumerate(noms) if n in m.index and str(m.loc[n, "date_prise"]) not in ("illisible", "nan")]
        e = z["couleur"][garde].astype(float)
        e -= e.mean(axis=0)
        e /= np.linalg.norm(e, axis=1, keepdims=True)
        noms = [noms[i] for i in garde]
        ind, jour, fam = (np.asarray(m.loc[noms, c], dtype=object) for c in ("id_individu", "date_prise", "famille"))
        sim = e @ e.T
        sim[ind[:, None] == ind[None, :]] = -9  # voisine obligatoirement chez un autre individu
        nn = sim.argmax(axis=1)
        autre = ind[:, None] != ind[None, :]
        hasard = (((jour[:, None] == jour[None, :]) & autre).sum(axis=1) / autre.sum(axis=1)).mean()
        autre_fam = fam[nn] != fam
        lignes.append({"grossissement": court, "images": len(noms),
                       "voisine_meme_famille": round(float(((fam[nn] == fam) & (fam != INCONNU)).mean()), 2),
                       "voisine_meme_jour": round(float((jour[nn] == jour).mean()), 2),
                       "meme_jour_au_hasard": round(float(hasard), 2),
                       "meme_jour_si_autre_famille": round(float((jour[nn] == jour)[autre_fam].mean()), 2)})
    return pd.DataFrame(lignes).set_index("grossissement")


# --------------------------------------------------------------------------
# Figure
# --------------------------------------------------------------------------
def figure(comb: pd.DataFrame, budget: pd.DataFrame, sortie: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4), gridspec_kw={"width_ratios": [1.3, 1, 1]})

    # A : probabilité moyenne de la vraie catégorie, par niveau et combinaison
    ax = axes[0]
    niveaux = [n for n in NIVEAUX if comb[comb.niveau == n].p_vraie_moy.notna().any()]
    ordre = list(comb.grossissements.drop_duplicates())
    mat = comb.pivot(index="grossissements", columns="niveau", values="p_vraie_moy").loc[ordre, niveaux]
    im = ax.imshow(mat.to_numpy(dtype=float), cmap="Greens", vmin=0.4, vmax=1.0, aspect="auto")
    ax.set_xticks(range(len(niveaux)), niveaux)
    ax.set_yticks(range(len(ordre)), ordre)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat.iat[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8,
                    color="white" if v > 0.8 else TEXTE)
    ax.set_title("Probabilité moyenne donnée à la bonne catégorie\n(individus « déjà vus », vote sur ses images)",
                 fontsize=9, fontweight="bold", color=TEXTE)
    fig.colorbar(im, ax=ax, fraction=0.04)

    # B : à nombre de photos égal
    for ax, niv in zip(axes[1:], ["ordre", "famille"]):
        b = budget[budget.niveau == niv]
        for source, g in b.groupby("source", sort=False):
            ax.plot(g.n_photos, g.part_individus_justes, marker="o", ms=4, lw=2,
                    color=COULEURS[source], label=source)
        ax.set_xscale("log")
        ax.set_xticks(sorted(b.n_photos.unique()), [str(n) for n in sorted(b.n_photos.unique())])
        ax.set_ylim(0.4, 1.02)
        ax.set_xlabel("nombre de photos tirées au hasard par individu")
        ax.set_ylabel("part des individus bien classés")
        ax.set_title(f"{niv.capitalize()} : à nombre de photos égal", fontsize=9, fontweight="bold", color=TEXTE)
        ax.grid(color=GRILLE)
        ax.legend(frameon=False, fontsize=8, loc="lower right")
        for s_ in ("top", "right"):
            ax.spines[s_].set_visible(False)
    fig.tight_layout()
    sortie.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(sortie, dpi=110)
    plt.close(fig)
    print(f"\nFigure écrite : {sortie}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--csv", default="data/raw/dataset_nacre_train_complet.csv")
    p.add_argument("--racine", default="data/raw")
    p.add_argument("--cache", default="data/processed")
    p.add_argument("--tirages", type=int, default=200, help="tirages au hasard par individu (analyse B)")
    p.add_argument("--recalculer", action="store_true", help="refaire la validation croisée même si q2_probas_images existe")
    a = p.parse_args()

    df = preparer(charger_images(Path(a.csv)))
    df = df[df.grossissement.isin(GROSSISSEMENTS)].reset_index(drop=True)
    df["zone"] = df.nom_image.str.extract(r"_(\d+)_200x\d+\.tif$", expand=False)
    cas = cas_par_individu(df)
    print(f"{df.id_individu.nunique()} individus, {len(df)} images micro "
          + ", ".join(f"{COURT[g]} : {(df.grossissement == g).sum()}" for g in GROSSISSEMENTS))

    fichier = Path(a.cache) / "q2_probas_images.csv.gz"
    if fichier.exists() and not a.recalculer:
        pi = pd.read_csv(fichier)
        print(f"Probabilités relues : {fichier}")
    else:
        emb = {g: embeddings(df, g, Path(a.racine) / "micro", Path(a.cache), 448) for g in GROSSISSEMENTS}
        print("\nValidation : chaque individu mis de côté, un classifieur par grossissement et par niveau")
        pi = probas_images(df, emb)
        pi.to_csv(fichier, index=False)

    pd.set_option("display.width", 220)
    comb = analyse_combinaisons(pi, cas)
    comb.to_csv(Path(a.cache) / "q2_combinaisons.csv", index=False)
    print(f"\n=== A. Combinaisons de grossissements (seuil {SEUIL}, descente du modèle figé) ===")
    print("top1 = catégorie la plus probable juste (sans abstention) ; p_vraie_moy = probabilité moyenne de la")
    print("bonne catégorie ; repond / juste = avec abstention ; jamais_vu_abstient = bon comportement\n")
    for niv in NIVEAUX:
        print(f"-- {niv} --")
        print(comb[comb.niveau == niv].drop(columns="niveau").set_index("grossissements").to_string(), "\n")

    budget = analyse_budget(pi, cas, ["ordre", "famille", "genre"], [1, 2, 3, 5, 8, 12], a.tirages)
    budget.to_csv(Path(a.cache) / "q2_budget.csv", index=False)
    print("=== B. À nombre de photos égal : part des individus « déjà vus » bien classés (top-1) ===")
    print(budget.pivot_table(index=["niveau", "source"], columns="n_photos",
                             values="part_individus_justes", sort=False).to_string())

    print("\n=== C. Famille donnée par chaque grossissement seul (individus « déjà vus ») ===")
    vus = cas[(cas.niveau == "famille") & (cas.cas == "déjà vu")]
    t = {}
    for g in COURT.values():
        r = vote(pi, cas, lambda d, g=g: d.grossissement == g)
        r = r[(r.niveau == "famille") & (r.cas == "déjà vu")].set_index("id_individu")
        pv = r.filter(like="p_").astype(float)
        t[g] = pv.idxmax(axis=1).str[2:] + " (" + pv.max(axis=1).round(2).astype(str) + ")"
    t = pd.DataFrame(t)
    t.insert(0, "vrai", vus.set_index("id_individu").vrai)
    faux = t.apply(lambda r: [c for c in COURT.values() if not r[c].startswith(r.vrai + " ")], axis=1)
    t["faux_avec"] = faux.map(lambda l: ", ".join(l) if l else "")
    print(t[t.faux_avec != ""].to_string() if (t.faux_avec != "").any() else "  aucune erreur")
    n_faux = faux.map(len)
    print(f"\nIndividus faux avec 0 / 1 / 2 / 3 grossissements : "
          + " / ".join(str((n_faux == k).sum()) for k in range(4)))
    print("Lecture : beaucoup de « 1 » = les grossissements se trompent sur des coquillages différents"
          " (complémentaires) ; beaucoup de « 3 » = ils se trompent ensemble (l'erreur vient du coquillage"
          " ou de la séance, pas du grossissement).")

    print("\n=== D. Séance ou coquille : plus proche voisine DINOv2 chez un autre individu ===")
    d = analyse_seance(Path(a.cache))
    if d is not None:
        print(d.to_string())
        print("Lecture : « meme_jour_si_autre_famille » = la voisine vient d'une autre famille mais du même jour,"
              " c'est la part due à la séance seule.")

    print(f"\n=== E. Modèle figé avec les images x200 seulement vs avec les 3 grossissements (seuil {SEUIL}) ===")
    r3 = descendre(vote(pi, cas, lambda d: d.grossissement.notna()), "actuelle", SEUIL).set_index(["id_individu", "niveau"])
    r1 = descendre(vote(pi, cas, lambda d: d.grossissement == "x200"), "actuelle", SEUIL).set_index(["id_individu", "niveau"])
    e = r3[["vrai", "cas"]].assign(trois=r3.reponse + " (" + r3.confiance.astype(str) + ")",
                                   x200=r1.reponse + " (" + r1.confiance.astype(str) + ")",
                                   meme=r3.reponse == r1.reponse)
    for niv in NIVEAUX:
        s_ = e.xs(niv, level="niveau")
        print(f"  {niv:8s} : même réponse pour {s_.meme.sum()}/{len(s_)} individus")
    print("\nRéponses différentes :")
    print(e[~e.meme].drop(columns="meme").to_string())
    e.reset_index().to_csv(Path(a.cache) / "q2_x200_contre_3.csv", index=False)

    figure(comb, budget, Path("figures/questions/q2_grossissements.png"))


if __name__ == "__main__":
    main()
