"""Le modèle micro reconnaît-il les coquillages sur des vignettes MACRO en pleine résolution ?

Idée : une photo macro en pleine résolution ferait environ 1,2 µm par pixel (objectifs 105 + 28 mm
en tandem, estimation NON confirmée), du même ordre que nos images micro x200. Si le modèle
micro (DINOv2 gelé + régression logistique) « transfère », la macro pourrait compléter la
micro, par exemple pour lot20_ind6 du jury, où la micro s'arrête à « Gasteropode ».

Test honnête : les 5 individus macro du train ont des étiquettes connues, mais leurs images
MICRO sont dans l'entraînement du modèle final. Pour chaque individu, on ré-entraîne donc les
classifieurs SANS ses images micro (même recette que le modèle figé), puis on prédit ses
vignettes macro. Pour lot20_ind6 du jury (option --jury-csv), on entraîne sur tout le train.

Étapes :
1. Pour chaque individu et chaque angle, on choisit dans la série d'expositions la photo la
   mieux exposée (coquillage ni trop sombre ni brûlé). Lecture une fois, rien n'est copié.
2. Dans cette photo, on découpe jusqu'à 3 vignettes entièrement sur le coquillage :
   - le coquillage = pixels au moins 10 fois plus lumineux que le fond noir ;
   - on écarte le carton clair de lot20_ind4 par sa teinte orangée (rouge/bleu > 1,3) ;
   - 3 tailles de vignette : 307, 614 et 1228 pixels (614 px ≈ le champ d'une image micro x200
     si l'estimation de 1,2 µm/px est juste) ;
   - 2 versions : brute, et « étirée » (contraste ramené entre les centiles 1 et 99, car la
     macro est beaucoup plus sombre que la micro).
3. Embeddings DINOv2 (même réseau, 448 px), cache data/processed/macro_vignettes_448.npz.
4. Classifieurs x200 et x500, vote par individu (moyenne des probabilités des vignettes),
   descente dans l'arbre officiel au seuil 0,5.

Lancement (depuis la racine du projet, dans le conteneur) :
    python scripts/macro_vers_micro.py --csv data/raw/dataset_nacre_train_complet.csv
avec le jury (clé USB montée sur /jury, comme pour predire_taxonomie.py) :
    ... --jury-csv /jury/dataset_nacre_test.csv --jury-racine /jury
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from modele_taxonomie_dinov2 import (
    GROSSISSEMENTS,
    INCONNU,
    charger_images,
    classifieur,
    embeddings,
)
from modele_taxonomie_schema import NIVEAUX, NSP, descendre, preparer

Image.MAX_IMAGE_PIXELS = None  # photos macro de 46 Mpx, ce n'est pas une attaque

COTES = [307, 614, 1228]
VERSIONS = ["brute", "etiree"]
GROSS_TESTES = ["200x200", "200x500"]
REDUCTION = 32
PAR_IMAGE = 3
SEUIL = 0.5
REFERENCE = ("614", "etiree", "200x200")  # variante annoncée d'avance comme principale


# --------------------------------------------------------------------------
# 1. Les photos macro
# --------------------------------------------------------------------------
def en_secondes(v: str) -> float:
    v = str(v).strip()
    if "/" in v:
        a, b = v.split("/")
        return float(a) / float(b)
    return float(v)


def charger_macro(csv: Path, racine: Path, source: str) -> pd.DataFrame:
    df = pd.read_csv(csv, dtype=str)
    df = df.rename(
        columns={"angle": "angle_illumination", "vitesse": "vitesse_obturation_(s)"}
    )
    df = df[df.dossier == "macro"].copy()
    df["id_individu"] = "lot" + df["lot"].str.zfill(2) + "_ind" + df["individu"]
    df["angle"] = df["angle_illumination"].astype(float).astype(int)
    df["t"] = df["vitesse_obturation_(s)"].map(en_secondes)
    df["chemin"] = [
        str(racine / r.dossier / r.sous_dossier / r.nom_image) for r in df.itertuples()
    ]
    df["source"] = source
    return df.sort_values(["id_individu", "angle", "t"]).reset_index(drop=True)


def lin(x: np.ndarray) -> np.ndarray:
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def masque(petite: np.ndarray) -> np.ndarray:
    """Cases (/32) du coquillage : 10 fois plus lumineuses que le fond, et pas orangées (carton)."""
    y = lin(petite) @ np.array([0.2126, 0.7152, 0.0722])
    fond = np.percentile(y[y > 0], 2) if (y > 0).any() else 0.0
    rouge_bleu = (petite[..., 0] + 1e-3) / (petite[..., 2] + 1e-3)
    return (y > max(10 * fond, 0.002)) & (rouge_bleu < 1.3)


def note_exposition(petite: np.ndarray, m: np.ndarray) -> float:
    """Plus petit = mieux : coquillage proche d'un gris moyen, peu de pixels brûlés."""
    if m.sum() < 20:
        return np.inf
    v = petite[m]
    brules = (v.max(axis=1) > 0.97).mean()
    return abs(np.median(v.max(axis=1)) - 0.45) + 3 * brules


def lire(chemin: str) -> np.ndarray | None:
    try:
        with Image.open(chemin) as im:
            x = np.asarray(im.convert("RGB"))
    except Exception as e:  # noqa: BLE001 - fichier illisible : on le signale et on continue
        print(f"    illisible : {chemin} ({type(e).__name__})")
        return None
    return np.rot90(x) if x.shape[0] > x.shape[1] else x


def choisir_vignettes(
    x: np.ndarray, m: np.ndarray, rng: np.random.Generator
) -> dict[int, list[tuple[int, int]]]:
    """Pour chaque taille, jusqu'à PAR_IMAGE centres de vignettes couvertes à 90 % par le coquillage."""
    out = {}
    H, W = x.shape[:2]
    for cote in COTES:
        demi, pas = cote // 2, max(cote // 2, REDUCTION)
        cands = []
        for cy in range(demi, H - demi, pas):
            for cx in range(demi, W - demi, pas):
                y0, y1 = (cy - demi) // REDUCTION, (cy + demi) // REDUCTION + 1
                x0, x1 = (cx - demi) // REDUCTION, (cx + demi) // REDUCTION + 1
                if m[y0:y1, x0:x1].mean() >= 0.9:
                    cands.append((cy, cx))
        if len(cands) > PAR_IMAGE:
            cands = [
                cands[i]
                for i in sorted(rng.choice(len(cands), PAR_IMAGE, replace=False))
            ]
        out[cote] = cands
    return out


def preparer_vignette(
    x: np.ndarray, cy: int, cx: int, cote: int, taille: int, version: str
) -> np.ndarray:
    demi = cote // 2
    v = Image.fromarray(x[cy - demi : cy + demi, cx - demi : cx + demi]).resize(
        (taille, taille), Image.BICUBIC
    )
    v = np.asarray(v, dtype=np.float32) / 255
    if version == "etiree":
        bas, haut = np.percentile(v, [1, 99])
        v = np.clip((v - bas) / max(haut - bas, 1e-3), 0, 1)
    return v.astype(np.float32)


def vignettes(
    macro: pd.DataFrame, cache: Path, taille: int
) -> tuple[pd.DataFrame, np.ndarray]:
    if cache.exists():
        z = np.load(cache, allow_pickle=False)
        meta = pd.DataFrame({k[5:]: z[k] for k in z.files if k.startswith("meta_")})
        if set(macro.id_individu) <= set(meta.id_individu):
            print(f"Vignettes relues depuis {cache} ({len(meta)} vignettes)")
            return meta, z["e"].astype(np.float32)
        print("Cache incomplet (nouvel individu) : on recalcule tout")
    from dinov2_explorer import Dino

    dino, rng = Dino(taille), np.random.default_rng(0)
    lignes, embs, debut = [], [], time.time()
    for (ind, angle), g in macro.groupby(["id_individu", "angle"]):
        meilleure, note = None, np.inf
        for chemin in g.chemin:  # une série d'expositions : on garde la meilleure
            x = lire(chemin)
            if x is None:
                continue
            petite = (
                np.asarray(Image.fromarray(x).reduce(REDUCTION), dtype=np.float32) / 255
            )
            m = masque(petite)
            n = note_exposition(petite, m)
            if n < note:
                meilleure, note, choix_m, choix_c = x, n, m, chemin
        if meilleure is None:
            continue
        centres = choisir_vignettes(meilleure, choix_m, rng)
        lot_img, lot_meta = [], []
        for cote, cs in centres.items():
            for cy, cx in cs:
                for version in VERSIONS:
                    lot_img.append(
                        preparer_vignette(meilleure, cy, cx, cote, taille, version)
                    )
                    lot_meta.append(
                        {
                            "id_individu": ind,
                            "source": g.source.iloc[0],
                            "angle": angle,
                            "photo": Path(choix_c).name,
                            "cote": str(cote),
                            "version": version,
                            "cy": cy,
                            "cx": cx,
                        }
                    )
        if lot_img:
            for k in range(0, len(lot_img), 8):
                embs.append(dino.embeddings(lot_img[k : k + 8]))
            lignes += lot_meta
        print(
            f"  {ind} {angle:2d}° : {Path(choix_c).name}, vignettes "
            f"{ {c: len(v) for c, v in centres.items()} } ({time.time() - debut:.0f} s)"
        )
    meta, e = pd.DataFrame(lignes), np.concatenate(embs)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache,
        e=e.astype(np.float16),
        **{
            f"meta_{c}": (
                meta[c].astype(str).to_numpy(dtype="U")
                if not pd.api.types.is_numeric_dtype(meta[c])
                else meta[c].to_numpy()
            )
            for c in meta.columns
        },
    )
    print(f"Cache écrit : {cache} ({cache.stat().st_size / 1e6:.1f} Mo)")
    return meta, e.astype(np.float32)


# --------------------------------------------------------------------------
# 2. Classifieurs micro (sans l'individu testé) appliqués aux vignettes
# --------------------------------------------------------------------------
def probabilites(
    micro: pd.DataFrame,
    emb: dict,
    meta: pd.DataFrame,
    e: np.ndarray,
    verite: pd.DataFrame,
) -> pd.DataFrame:
    lignes, modeles = [], {}
    for ind in sorted(meta.id_individu.unique()):
        exclu = ind if ind in set(micro.id_individu) else None
        for niv in NIVEAUX:
            for gross in GROSS_TESTES:
                cle = (exclu, niv, gross)
                if cle not in modeles:
                    d = micro[micro.grossissement == gross].reset_index(drop=True)
                    appr = ((d.id_individu != exclu) & (d[niv] != INCONNU)).to_numpy(
                        dtype=bool
                    )
                    y = d[niv].to_numpy(dtype=object)[appr]
                    modeles[cle] = (
                        classifieur().fit(emb[gross][appr], y)
                        if len(set(y)) > 1
                        else sorted(set(y))
                    )
                clf = modeles[cle]
                for (cote, version), mv in meta[meta.id_individu == ind].groupby(
                    ["cote", "version"]
                ):
                    k = mv.index.to_numpy()
                    if isinstance(clf, list):
                        p = pd.Series(1.0, index=clf)
                    else:
                        p = pd.Series(
                            clf.predict_proba(e[k]).mean(axis=0), index=clf.classes_
                        )
                    vrai = verite.loc[ind, niv] if ind in verite.index else "?"
                    cas = (
                        "à prédire"
                        if vrai == "?"
                        else "inconnu"
                        if vrai == INCONNU
                        else "déjà vu"
                        if vrai in p.index
                        else "jamais vu"
                    )
                    lignes.append(
                        {
                            "variante": f"{cote}|{version}|{gross}",
                            "id_individu": ind,
                            "niveau": niv,
                            "vrai": vrai,
                            "cas": cas,
                            "n_vignettes": len(k),
                            **{f"p_{c}": v for c, v in p.items()},
                        }
                    )
    return pd.DataFrame(lignes)


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--csv", default="data/raw/dataset_nacre_train_complet.csv")
    p.add_argument("--racine", default="data/raw")
    p.add_argument("--jury-csv", default=None)
    p.add_argument("--jury-racine", default="/jury")
    p.add_argument("--cache", default="data/processed")
    a = p.parse_args()
    cache = Path(a.cache)

    micro = preparer(charger_images(Path(a.csv)))
    micro = micro[micro.grossissement.isin(GROSSISSEMENTS)].reset_index(drop=True)
    emb = {
        g: embeddings(micro, g, Path(a.racine) / "micro", cache, 448)
        for g in GROSS_TESTES
    }

    macro = charger_macro(Path(a.csv), Path(a.racine), "train")
    if a.jury_csv:
        macro = pd.concat(
            [macro, charger_macro(Path(a.jury_csv), Path(a.jury_racine), "jury")],
            ignore_index=True,
        )
    verite = (
        preparer(macro[macro.source == "train"]).groupby("id_individu")[NIVEAUX].first()
    )
    print(
        f"Macro : {macro.id_individu.nunique()} individus, {len(macro)} photos "
        f"({macro.groupby('source').id_individu.nunique().to_dict()})"
    )

    meta, e = vignettes(macro, cache / "macro_vignettes_448.npz", 448)
    print("\nVignettes par individu et taille :")
    print(pd.crosstab(meta.id_individu, meta.cote).floordiv(len(VERSIONS)).to_string())

    res = probabilites(micro, emb, meta, e, verite)
    res.to_csv(cache / "macro_vers_micro_probas.csv", index=False)

    pd.set_option("display.width", 240)
    print(
        "\n=== Top-1 sans abstention : réponse (probabilité), vérité entre crochets ==="
    )
    for niv in ["classe", "ordre", "famille"]:
        r = res[res.niveau == niv].copy()
        pc = r.filter(like="p_")
        r["top"] = (
            pc.idxmax(axis=1).str[2:] + " (" + pc.max(axis=1).round(2).astype(str) + ")"
        )
        r["ok"] = np.where(
            r.cas == "déjà vu",
            (pc.idxmax(axis=1).str[2:] == r.vrai).map({True: "✓", False: "✗"}),
            " ",
        )
        t = r.assign(txt=r.top + " " + r.ok).pivot(
            index="variante", columns="id_individu", values="txt"
        )
        t.columns = [
            f"{c} [{verite.loc[c, niv]}]" if c in verite.index else c for c in t.columns
        ]
        print(f"\n--- {niv} ---")
        print(t.to_string())
        justes = (
            r[r.cas == "déjà vu"]
            .groupby("variante")
            .ok.apply(lambda s: f"{(s == '✓').sum()}/{len(s)}")
        )
        print(
            "justes (individus déjà vus) : "
            + ", ".join(f"{v}: {j}" for v, j in justes.items())
        )

    cote, version, gross = REFERENCE
    ref = res[res.variante == f"{cote}|{version}|{gross}"].drop(columns="variante")
    rep = descendre(ref, "actuelle", SEUIL)
    print(
        f"\n=== Variante principale ({cote} px, {version}, classifieur {gross}), descente seuil {SEUIL} ==="
    )
    t = rep.assign(txt=rep.reponse + " (" + rep.confiance.astype(str) + ")")
    t = t.pivot(index="id_individu", columns="niveau", values="txt")[NIVEAUX]
    t["vérité"] = [
        " / ".join(verite.loc[i, ["classe", "ordre", "famille", "genre"]])
        if i in verite.index
        else "?"
        for i in t.index
    ]
    print(t.to_string())
    faux = rep[
        (rep.cas == "déjà vu") & (rep.reponse != NSP) & (rep.reponse != rep.vrai)
    ]
    print(f"\nErreurs (réponse donnée mais fausse) : {len(faux)}")
    if len(faux):
        print(
            faux[["id_individu", "niveau", "reponse", "confiance", "vrai"]].to_string(
                index=False
            )
        )
    print(f"\nProbabilités détaillées : {cache / 'macro_vers_micro_probas.csv'}")


if __name__ == "__main__":
    main()
