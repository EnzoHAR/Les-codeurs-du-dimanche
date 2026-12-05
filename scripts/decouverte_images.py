"""Étape 3a : découverte des IMAGES (fichiers et métadonnées), avant toute mesure de pixels.

Question : les photos d'un même lot ont-elles été prises le même jour, avec le même
appareil et les mêmes réglages ? Autrement dit : est-ce que les CONDITIONS DE PRISE
DE VUE trahissent le lot (et donc la famille, puisque lot et famille sont confondus,
par exemple les 5 Veneridae sont tous dans le lot 11) ?

Cette première étape ne regarde PAS le contenu des images. Elle lit seulement :
  1. l'en-tête de chaque fichier TIFF (dimensions, profondeur de bits, compression,
     résolution, logiciel, appareil, dates, profil couleur...), ce qui est très rapide ;
  2. les quatre COINS d'une image par individu (micro), là où le microscope incruste
     la date, l'objectif et la barre d'échelle, pour lire la date à l'œil.

Ensuite, pour chaque information, on se demande : est-elle identique partout ? change-t-elle
d'un lot à l'autre ? Si une information est constante dans un lot et différente entre lots,
un modèle peut s'en servir pour « reconnaître le lot » au lieu de la coquille.

« Pureté » d'une information = part des images dont on devinerait le bon lot (ou le bon
individu) en connaissant seulement cette information. À comparer à la « base » : la part
du plus gros lot (ce qu'on obtient en répondant toujours la même chose).

Sorties (petites, aucune copie d'image) :
  data/processed/metadonnees_images.csv   une ligne par photo (≈ 1394 lignes)
  figures/images/coins_micro.jpg          les 4 coins d'une image x1500 par individu micro

Lancement (depuis la racine du projet, dans le conteneur) :
    python scripts/decouverte_images.py
Options :
    --recalculer        relire les en-têtes même si le cache existe
    --grossissement     grossissement utilisé pour la planche des coins (défaut 200x1500)
"""

from __future__ import annotations

import argparse
import hashlib
import re
import time
from pathlib import Path

import pandas as pd
from PIL import ExifTags, Image, ImageDraw, TiffTags

Image.MAX_IMAGE_PIXELS = None  # les images macro sont grandes (Nikon D850), ce n'est pas une attaque

# Tags techniques sans intérêt ici (positions des données dans le fichier)
TAGS_IGNORES = {
    "StripOffsets", "StripByteCounts", "TileOffsets", "TileByteCounts", "JPEGTables",
    "ExifIFD", "ExifOffset", "GPSInfo", "GPSInfoIFD", "SubIFDs", "MakerNote",
    "ImageWidth", "ImageLength",  # remplacés par largeur / hauteur
}
TAG_ICC, TAG_XMP, TAG_IPTC, TAG_PHOTOSHOP = 34675, 700, 33723, 34377


# --------------------------------------------------------------------------
# 1. Lire l'en-tête d'un fichier
# --------------------------------------------------------------------------
def en_texte(v) -> str:
    """Transforme une valeur de tag en texte court et comparable."""
    if isinstance(v, bytes):
        v = v.decode("latin-1", errors="replace")
    if isinstance(v, tuple) and len(v) == 1:
        v = v[0]
    s = str(v).replace("\x00", "").strip()
    return s[:80]


def lire_entete(chemin: Path) -> dict:
    """Lit les métadonnées SANS décoder les pixels (Image.open ne lit que l'en-tête)."""
    m: dict = {"taille_Mo": round(chemin.stat().st_size / 1e6, 2)}
    with Image.open(chemin) as im:
        m["largeur"], m["hauteur"] = im.size
        m["mode"] = im.mode
        m["format"] = im.format
        m["compression"] = im.info.get("compression", "")
        m["dpi"] = en_texte(im.info.get("dpi", ""))

        tags = getattr(im, "tag_v2", {})
        for cle, val in tags.items():
            if cle == TAG_ICC:
                m["icc_empreinte"] = hashlib.md5(bytes(val)).hexdigest()[:8]
                m["icc_description"] = description_icc(bytes(val))
                continue
            if cle == TAG_XMP:
                m.update(lire_xmp(bytes(val) if not isinstance(val, str) else val.encode()))
                continue
            if cle in (TAG_IPTC, TAG_PHOTOSHOP):
                m[f"present_{cle}"] = "oui"
                continue
            nom = TiffTags.lookup(cle).name
            if nom in TAGS_IGNORES or nom == "unknown":
                nom = f"tag_{cle}" if nom == "unknown" else None
            if nom:
                m[nom] = en_texte(val)

        # Sous-dossier EXIF (appareil photo : ISO, date de prise de vue, balance des blancs...)
        try:
            exif_ifd = im.getexif().get_ifd(0x8769)
        except Exception:  # noqa: BLE001 - un fichier sans EXIF n'est pas une erreur
            exif_ifd = {}
        for cle, val in exif_ifd.items():
            nom = ExifTags.TAGS.get(cle, f"exif_{cle}")
            if nom in TAGS_IGNORES:
                continue
            m[f"exif_{nom}"] = en_texte(val)
    return m


def description_icc(octets: bytes) -> str:
    try:
        from PIL import ImageCms
        import io

        return en_texte(ImageCms.getProfileDescription(ImageCms.ImageCmsProfile(io.BytesIO(octets))))
    except Exception:  # noqa: BLE001
        return "illisible"


def lire_xmp(octets: bytes) -> dict:
    """Quelques champs utiles du bloc XMP (texte XML) : dates, logiciel, réglages Lightroom."""
    t = octets.decode("utf-8", errors="replace")
    out = {}
    for champ in ("CreateDate", "ModifyDate", "MetadataDate", "DateTimeOriginal", "CreatorTool",
                  "WhiteBalance", "Temperature", "Tint", "Exposure2012", "ISOSpeedRatings",
                  "LensModel", "Lens", "SerialNumber", "Make", "Model"):
        r = re.search(rf'{champ}="([^"]*)"', t) or re.search(rf"<[^>]*:{champ}>([^<]*)<", t)
        if r:
            out[f"xmp_{champ}"] = r.group(1)[:80]
    out["xmp_present"] = "oui"
    return out


# --------------------------------------------------------------------------
# 2. Construire (ou relire) le tableau des métadonnées
# --------------------------------------------------------------------------
def construire(csv: Path, racine: Path) -> pd.DataFrame:
    df = pd.read_csv(csv, dtype=str)
    df["id_individu"] = "lot" + df["lot"].str.zfill(2) + "_ind" + df["individu"]
    lignes, t0, manquants = [], time.time(), 0
    for i, r in enumerate(df.itertuples(index=False), 1):
        chemin = racine / r.dossier / r.sous_dossier / r.nom_image
        if not chemin.exists():
            manquants += 1
            continue
        base = {"dossier": r.dossier, "lot": r.lot.zfill(2), "id_individu": r.id_individu,
                "famille": r.famille, "grossissement": r.grossissement, "nom_image": r.nom_image}
        try:
            base.update(lire_entete(chemin))
        except Exception as e:  # noqa: BLE001
            base["erreur"] = en_texte(repr(e))
        lignes.append(base)
        if i % 200 == 0:
            print(f"  {i}/{len(df)} en-têtes lus ({time.time() - t0:.0f} s)")
    if manquants:
        print(f"  Attention : {manquants} fichiers du CSV introuvables sur le disque")
    meta = pd.DataFrame(lignes)

    # Dates : on garde aussi le JOUR seul (l'heure rend chaque photo unique)
    for col in [c for c in meta.columns if "Date" in c or "date" in c]:
        jour = meta[col].astype(str).str.extract(r"(\d{4}[:\-]\d{2}[:\-]\d{2})")[0]
        if jour.notna().any():
            meta[f"{col}_jour"] = jour.str.replace("-", ":")
    return meta


# --------------------------------------------------------------------------
# 3. Quelles informations trahissent le lot ?
# --------------------------------------------------------------------------
def purete(meta: pd.DataFrame, col: str, cible: str) -> float:
    """Part des images dont on devine la bonne cible en connaissant seulement `col`."""
    sous = meta[[col, cible]].fillna("(absent)")
    return sous.groupby(col)[cible].agg(lambda s: s.value_counts().iloc[0]).sum() / len(sous)


def bilan(meta: pd.DataFrame, cible: str, titre: str) -> None:
    exclues = {"dossier", "lot", "id_individu", "famille", "grossissement", "nom_image", "taille_Mo"}
    cols = [c for c in meta.columns if c not in exclues]
    n = len(meta)
    base = meta[cible].value_counts().iloc[0] / n
    print(f"\n=== {titre} : {n} photos, {meta[cible].nunique()} {cible}s, base = {base:.2f} ===")

    lignes = []
    for c in cols:
        v = meta[c].fillna("(absent)")
        nv = v.nunique()
        if nv == 1:
            lignes.append((c, 1, "identique partout", "", "", v.iloc[0][:40]))
            continue
        constant = (meta.assign(_v=v).groupby(cible)["_v"].nunique() == 1).mean()
        if nv > n / 2:
            verdict = "quasi unique par photo (non interprétable)"
        else:
            p = purete(meta.assign(**{c: v}), c, cible)
            verdict = "TRAHIT le " + cible if p > base + 0.2 and nv < n / 5 else "varie"
        p_txt = "" if nv > n / 2 else f"{purete(meta.assign(**{c: v}), c, cible):.2f}"
        lignes.append((c, nv, verdict, f"{constant:.0%}", p_txt, v.iloc[0][:40]))

    t = pd.DataFrame(lignes, columns=["information", "n_valeurs", "verdict",
                                      f"{cible}s_constants", "pureté", "exemple"])
    ordre = {"TRAHIT le " + cible: 0, "varie": 1, "quasi unique par photo (non interprétable)": 2,
             "identique partout": 3}
    t = t.sort_values(["verdict", "n_valeurs"], key=lambda s: s.map(ordre) if s.name == "verdict" else s)
    print(t.to_string(index=False))

    # Détail : tableau croisé pour les informations qui trahissent la cible
    for c in t.loc[t.verdict.str.startswith("TRAHIT"), "information"]:
        print(f"\n--- {c} par {cible} ---")
        print(pd.crosstab(meta[cible], meta[c].fillna("(absent)")).to_string())

    # Dates : premier et dernier jour par lot (si une date existe)
    for c in [c for c in meta.columns if c.endswith("_jour")]:
        print(f"\n--- {c} : premier et dernier jour par {cible} ---")
        g = meta.groupby(cible)[c].agg(["min", "max", "nunique"])
        print(g.rename(columns={"nunique": "n_jours"}).to_string())

    print(f"\n--- Taille du fichier (Mo) par {cible} : dépend surtout du CONTENU (compression) ---")
    print(meta.groupby(cible)["taille_Mo"].describe()[["count", "min", "50%", "max"]].round(1).to_string())


# --------------------------------------------------------------------------
# 4. Planche des coins (pour lire la date incrustée à l'œil)
# --------------------------------------------------------------------------
def planche_coins(meta: pd.DataFrame, racine: Path, grossissement: str, sortie: Path,
                  cw: int = 560, ch: int = 170, echelle: float = 0.6) -> None:
    choix = (meta[(meta.dossier == "micro") & (meta.grossissement == grossissement)]
             .sort_values("nom_image").groupby("id_individu").head(1))
    if choix.empty:
        print("Planche des coins : aucune image trouvée")
        return
    marge = 20
    lw, lh = int(4 * cw * echelle) + 3 * 6, int(ch * echelle) + marge
    planche = Image.new("RGB", (lw, lh * len(choix)), "white")
    dessin = ImageDraw.Draw(planche)
    for k, r in enumerate(choix.itertuples(index=False)):
        with Image.open(racine / "micro" / r.id_individu / r.nom_image) as im:
            im = im.convert("RGB")
            w, h = im.size
            boites = [(0, 0), (w - cw, 0), (0, h - ch), (w - cw, h - ch)]  # HG, HD, BG, BD
            y = k * lh
            dessin.text((4, y + 3), f"{r.id_individu} ({r.famille}) - {r.nom_image}  |  "
                        "haut-gauche, haut-droite, bas-gauche, bas-droite", fill="black")
            for j, (x0, y0) in enumerate(boites):
                coin = im.crop((x0, y0, x0 + cw, y0 + ch))
                coin = coin.resize((int(cw * echelle), int(ch * echelle)), Image.LANCZOS)
                planche.paste(coin, (j * (int(cw * echelle) + 6), y + marge))
    sortie.parent.mkdir(parents=True, exist_ok=True)
    planche.save(sortie, quality=80)
    print(f"\nPlanche des coins écrite : {sortie} ({len(choix)} individus)")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--csv", default="data/raw/dataset_nacre_train.csv")
    p.add_argument("--racine", default="data/raw", help="dossier qui contient micro/ et macro/")
    p.add_argument("--cache", default="data/processed/metadonnees_images.csv")
    p.add_argument("--planche", default="figures/images/coins_micro.jpg")
    p.add_argument("--grossissement", default="200x1500")
    p.add_argument("--recalculer", action="store_true")
    a = p.parse_args()

    cache = Path(a.cache)
    if cache.exists() and not a.recalculer:
        meta = pd.read_csv(cache, dtype=str)
        meta["taille_Mo"] = meta["taille_Mo"].astype(float)
        print(f"Cache relu : {cache} ({len(meta)} photos)")
    else:
        print("Lecture des en-têtes (sans décoder les pixels)...")
        meta = construire(Path(a.csv), Path(a.racine))
        cache.parent.mkdir(parents=True, exist_ok=True)
        meta.to_csv(cache, index=False)
        print(f"Cache écrit : {cache} ({len(meta)} photos, {meta.shape[1]} colonnes)")
        meta = pd.read_csv(cache, dtype=str)  # tout en texte, comme à la relecture
        meta["taille_Mo"] = meta["taille_Mo"].astype(float)

    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 30)
    pd.set_option("display.max_colwidth", 45)

    micro = meta[meta.dossier == "micro"].dropna(axis=1, how="all")
    macro = meta[meta.dossier == "macro"].dropna(axis=1, how="all")
    bilan(micro, "lot", "MICRO, par lot")
    bilan(micro, "id_individu", "MICRO, par individu")
    bilan(macro, "id_individu", "MACRO (tout le lot 20), par individu")

    planche_coins(meta, Path(a.racine), a.grossissement, Path(a.planche))


if __name__ == "__main__":
    main()
