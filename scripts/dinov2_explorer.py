"""Étape 4b : ce que « voit » DINOv2, avec le même banc d'essai que les modèles simples.

DINOv2 est un réseau (Vision Transformer) pré-entraîné par Meta sur 142 millions d'images,
SANS étiquettes. Il découpe l'image en petits carrés (« patchs » de 14 x 14 pixels) et
produit pour l'image un vecteur de 384 nombres (un « embedding ») qui résume ce qu'il voit.
Nous ne le ré-entraînons pas : nous regardons seulement où il place nos images.

Réglages : image x1500, centre 1024 x 1024 (sans la date ni la barre d'échelle) réduit à
448 x 448 => un patch ≈ 3 µm de côté (la taille des plaquettes de nacre).
Deux versions de chaque image :
  « couleur »  l'image telle quelle
  « gris »     la même en niveaux de gris : DINOv2 ne peut plus utiliser la teinte

Analyses :
  A. Voisins : pour chaque image, quelle est l'image la plus ressemblante parmi les AUTRES
     individus ? A-t-elle la même famille ? le même jour de prise de vue ? le même lot ?
     (comparé au hasard). Si « même jour » sort plus que le hasard, DINOv2 voit la séance.
  B. Deviner la famille (3 familles, 18 individus), un individu laissé de côté à chaque fois.
  C. Carte t-SNE (les images placées sur un plan) colorée par famille puis par jour.
  D. Cartes d'attention : sur quelles zones de l'image DINOv2 se concentre-t-il ?
  E. Test de robustesse : mêmes modifications calibrées que scripts/test_robustesse.py
     (sur 4 images par individu et 8 modifications, pour limiter le temps de calcul).

Prérequis : decouverte_images_pixels.py lancé (dates), test_robustesse.py dans scripts/,
torch et timm installés (image Docker de l'équipe). Au premier lancement, les poids de
DINOv2 (≈ 90 Mo) sont téléchargés depuis Hugging Face.

Sorties :
  data/processed/dinov2_200x1500.npz        les embeddings (≈ 1 Mo, recalcul évité)
  data/processed/dinov2_robustesse.csv
  figures/images/dinov2_tsne.png, dinov2_attention.jpg, dinov2_robustesse.png

Lancement (depuis la racine du projet, dans le conteneur) — compter 15 à 30 minutes sur CPU :
    python scripts/dinov2_explorer.py
Options : --sans-robustesse (s'arrête après D), --taille 224 (4 fois plus rapide, patchs de 6 µm)
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import TSNE
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from test_robustesse import calibrer_flou, charger_centre, ecarts_entre_jours, versions

GROSS = "200x1500"
COTE = 1024
NOM_MODELE = "vit_small_patch14_reg4_dinov2.lvd142m"  # version « avec registres » : cartes d'attention plus propres
MODES = ["couleur", "gris"]
VERSIONS_TEST = ["original", "plus_clair_x1", "plus_chaud_x1", "plus_froid_x1",
                 "flou_x1", "flou_x2", "autre_jour_x1", "autre_jour_x2"]
TEXTE, BLEU, ORANGE = "#2b2b2b", "#257de0", "#f47230"


# --------------------------------------------------------------------------
# 1. DINOv2
# --------------------------------------------------------------------------
class Dino:
    def __init__(self, taille: int):
        import timm
        import torch

        torch.set_num_threads(os.cpu_count() or 4)
        self.torch = torch
        self.taille = taille
        print(f"Chargement de {NOM_MODELE} (taille {taille})...")
        self.modele = timm.create_model(NOM_MODELE, pretrained=True, img_size=taille, num_classes=0).eval()
        cfg = self.modele.pretrained_cfg
        self.moy = torch.tensor(cfg["mean"]).view(1, 3, 1, 1)
        self.ecart = torch.tensor(cfg["std"]).view(1, 3, 1, 1)
        self.n_prefixe = self.modele.num_prefix_tokens  # 1 jeton CLS + 4 registres

    def preparer(self, rgb: np.ndarray, mode: str) -> np.ndarray:
        h, w = rgb.shape[:2]
        c = rgb[(h - COTE) // 2 : (h + COTE) // 2, (w - COTE) // 2 : (w + COTE) // 2]
        im = Image.fromarray(np.clip(c, 0, 255).astype(np.uint8))
        if mode == "gris":
            im = im.convert("L").convert("RGB")
        im = im.resize((self.taille, self.taille), Image.BICUBIC)
        return np.asarray(im, dtype=np.float32) / 255

    def embeddings(self, lot: list[np.ndarray]) -> np.ndarray:
        """Vecteur d'une image = [jeton CLS, moyenne des patchs] (2 x 384 nombres)."""
        x = self.torch.from_numpy(np.stack(lot)).permute(0, 3, 1, 2)
        x = (x - self.moy) / self.ecart
        with self.torch.no_grad():
            t = self.modele.forward_features(x)
        return np.concatenate([t[:, 0].numpy(), t[:, self.n_prefixe :].mean(1).numpy()], axis=1)

    def attention(self, img: np.ndarray) -> np.ndarray:
        """Attention du jeton CLS vers chaque patch, dernier bloc, moyenne des têtes."""
        bloc = self.modele.blocks[-1].attn
        capture = {}
        crochet = bloc.qkv.register_forward_hook(lambda m, i, o: capture.__setitem__("qkv", o))
        x = (self.torch.from_numpy(img[None]).permute(0, 3, 1, 2) - self.moy) / self.ecart
        with self.torch.no_grad():
            self.modele.forward_features(x)
        crochet.remove()
        qkv = capture["qkv"]
        b, n, _ = qkv.shape
        qkv = qkv.reshape(b, n, 3, bloc.num_heads, -1).permute(2, 0, 3, 1, 4)
        q, k = qkv[0], qkv[1]
        attn = ((q @ k.transpose(-2, -1)) * q.shape[-1] ** -0.5).softmax(-1)
        cote = int(round((n - self.n_prefixe) ** 0.5))
        return attn[0, :, 0, self.n_prefixe :].mean(0).reshape(cote, cote).numpy()


def tout_embedder(dino: Dino, chemins: list[Path], mode: str, lot: int = 8) -> np.ndarray:
    sortie, t0 = [], time.time()
    for k in range(0, len(chemins), lot):
        imgs = [dino.preparer(charger_centre(c), mode) for c in chemins[k : k + lot]]
        sortie.append(dino.embeddings(imgs))
        print(f"  {mode} : {min(k + lot, len(chemins))}/{len(chemins)} images ({time.time() - t0:.0f} s)")
    return np.concatenate(sortie)


# --------------------------------------------------------------------------
# 2. Analyses
# --------------------------------------------------------------------------
def cosinus(e: np.ndarray) -> np.ndarray:
    n = e / np.linalg.norm(e, axis=1, keepdims=True)
    return n @ n.T


def analyse_voisins(m: pd.DataFrame, e: np.ndarray, mode: str) -> None:
    s = cosinus(e)
    ind = m.id_individu.to_numpy(dtype=object)
    s[ind[:, None] == ind[None, :]] = -np.inf  # on interdit les images du même individu
    v = s.argmax(axis=1)
    connue = (m.famille != "Inconnu").to_numpy(dtype=bool)
    lignes = {}
    for cle in ("famille", "date_prise", "lot"):
        val = m[cle].astype(str).to_numpy(dtype=object)
        obs = (val[v] == val)[connue].mean() if cle == "famille" else (val[v] == val).mean()
        # hasard : même valeur chez une image tirée au hasard parmi les autres individus
        autres = ind[:, None] != ind[None, :]
        meme = (val[:, None] == val[None, :]) & autres
        hasard = (meme.sum(1) / autres.sum(1))
        hasard = hasard[connue].mean() if cle == "famille" else hasard.mean()
        lignes[cle] = {"plus proche voisin": round(obs, 2), "hasard": round(hasard, 2)}
    print(f"\n=== A. Voisins ({mode}) : l'image la plus ressemblante, chez un AUTRE individu, a-t-elle... ===")
    print(pd.DataFrame(lignes).T.rename(index={"famille": "la même famille", "date_prise": "le même jour",
                                               "lot": "le même lot"}).to_string())


def classifieur():
    return make_pipeline(StandardScaler(), PCA(n_components=0.9, random_state=0),  # 90 % de l'information
                         LogisticRegression(max_iter=3000, C=0.1, class_weight="balanced"))


def analyse_prediction(m: pd.DataFrame, emb: dict[str, np.ndarray]) -> dict:
    connue = (m.famille != "Inconnu").to_numpy(dtype=bool)
    n_ind = m[connue].groupby("famille").id_individu.nunique()
    sel = connue & m.famille.isin(n_ind[n_ind >= 2].index).to_numpy(dtype=bool)
    s = m[sel]
    print(f"\n=== B. Deviner la famille (individu laissé de côté) : {s.id_individu.nunique()} individus ===")
    modeles, tableau = {}, {}
    for mode in MODES:
        x = emb[mode][sel]
        preds = pd.Series(index=s.index, dtype=object)
        for ind in s.id_individu.unique():
            test = (s.id_individu == ind).to_numpy(dtype=bool)
            clf = classifieur().fit(x[~test], s.famille.to_numpy(dtype=object)[~test])
            modeles[(mode, ind)] = clf
            preds[s.index[test]] = clf.predict(x[test])
        ok = preds == s.famille
        vote = preds.groupby(s.id_individu).agg(lambda p: p.value_counts().index[0])
        bon = (vote == s.groupby("id_individu").famille.first())
        tableau[f"DINOv2 {mode}"] = vote
        print(f"DINOv2 {mode:8s} : bonne famille pour {bon.sum()} individus sur {len(bon)}"
              f" ({ok.groupby(s.id_individu).mean().mean():.2f} des images en moyenne)")
    t = pd.DataFrame(tableau)
    t.insert(0, "famille", s.groupby("id_individu").famille.first())
    print(t.to_string())
    return {"selection": sel, "modeles": modeles}


def figure_tsne(m: pd.DataFrame, emb: dict[str, np.ndarray], sortie: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    for ligne, mode in zip(axes, MODES):
        n = len(emb[mode])
        xy = TSNE(n_components=2, perplexity=min(20, max(2, n // 4)), init="pca", random_state=0).fit_transform(
            PCA(n_components=min(30, n - 1), random_state=0).fit_transform(StandardScaler().fit_transform(emb[mode])))
        for ax, cle in zip(ligne, ["famille_affichee", "date_prise"]):
            cats = sorted(m[cle].unique())
            couleurs = plt.cm.tab20(np.linspace(0, 1, len(cats)))
            for c, coul in zip(cats, couleurs):
                sel = (m[cle] == c).to_numpy(dtype=bool)
                ax.scatter(xy[sel, 0], xy[sel, 1], s=10, color=coul, label=c)
            ax.set_title(f"DINOv2 {mode} : couleur = {'famille' if cle == 'famille_affichee' else 'jour de prise de vue'}",
                         fontsize=10, fontweight="bold", color=TEXTE)
            ax.legend(fontsize=6, frameon=False, markerscale=1.5, loc="best")
            ax.set_xticks([])
            ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(sortie, dpi=90)
    plt.close(fig)
    print(f"\nFigure écrite : {sortie}")


def figure_attention(m: pd.DataFrame, dino: Dino, racine: Path, sortie: Path) -> None:
    choix = m.sort_values("nom_image").groupby("famille_affichee").head(1).sort_values("famille_affichee")
    fig, axes = plt.subplots(len(choix), 2, figsize=(5, 2.4 * len(choix)))
    for ligne, r in zip(np.atleast_2d(axes), choix.itertuples(index=False)):
        img = dino.preparer(charger_centre(racine / r.id_individu / r.nom_image), "couleur")
        att = dino.attention(img)
        att = np.asarray(Image.fromarray(att / att.max()).resize(img.shape[:2][::-1], Image.BILINEAR))
        ligne[0].imshow(img)
        ligne[0].set_title(f"{r.famille_affichee}\n{r.id_individu}", fontsize=7, color=TEXTE)
        ligne[1].imshow(img.mean(axis=2), cmap="gray")
        ligne[1].imshow(att, cmap="inferno", alpha=0.6)
        ligne[1].set_title("attention de DINOv2", fontsize=7, color=TEXTE)
        for ax in ligne:
            ax.axis("off")
    fig.tight_layout()
    fig.savefig(sortie, dpi=80, pil_kwargs={"quality": 80})
    plt.close(fig)
    print(f"Figure écrite : {sortie}")


def test_robustesse(m: pd.DataFrame, dino: Dino, pred: dict, pix_tout: pd.DataFrame, racine: Path,
                    n_par_ind: int, sortie_csv: Path, sortie_fig: Path) -> None:
    print("\n=== E. Test de robustesse (mêmes modifications que scripts/test_robustesse.py) ===")
    e = ecarts_entre_jours(pix_tout)
    s = m[pred["selection"]]
    exemples = [charger_centre(racine / r.id_individu / r.nom_image) for r in s.groupby("id_individu").head(1).head(8).itertuples()]
    flou_px = calibrer_flou(exemples, e["rapport_nettete"])
    rng = np.random.default_rng(0)
    lignes, t0 = [], time.time()
    for ind, d in s.groupby("id_individu"):
        for r in d.head(n_par_ind).itertuples(index=False):
            vs = versions(charger_centre(racine / ind / r.nom_image), e, flou_px, rng)
            for mode in MODES:
                x = dino.embeddings([dino.preparer(vs[v], mode) for v in VERSIONS_TEST])
                p = pred["modeles"][(mode, ind)].predict(x)
                for v, pv in zip(VERSIONS_TEST, p):
                    lignes.append({"id_individu": ind, "famille": r.famille, "nom_image": r.nom_image,
                                   "mode": mode, "version": v, "prediction": pv})
        print(f"  {ind} fait ({time.time() - t0:.0f} s)")
    res = pd.DataFrame(lignes)
    res.to_csv(sortie_csv, index=False)
    res["ok"] = res.prediction == res.famille

    t = res.groupby(["version", "mode", "id_individu"]).ok.mean().groupby(level=[0, 1]).mean().unstack("mode").loc[VERSIONS_TEST]
    print("\nPart des images bien classées :")
    print(t.round(2).to_string())
    print("\nPar famille réelle :")
    tf = res.groupby(["version", "mode", "famille", "id_individu"]).ok.mean().groupby(level=[0, 1, 2]).mean()
    print(tf.unstack(["mode", "famille"]).loc[VERSIONS_TEST].round(2).to_string())
    vote = res.groupby(["version", "mode", "id_individu"]).apply(
        lambda d: d.prediction.value_counts().index[0] == d.famille.iloc[0])
    n = res.id_individu.nunique()
    print("\nIndividus bien classés (vote de leurs images testées) :")
    print(vote.groupby(level=[0, 1]).sum().unstack("mode").loc[VERSIONS_TEST].astype(int).astype(str).add(f" / {n}").to_string())

    fig, ax = plt.subplots(figsize=(10, 3.6))
    x = np.arange(len(VERSIONS_TEST))
    ax.bar(x - 0.2, t["couleur"], 0.4, color=ORANGE, label="DINOv2 couleur")
    ax.bar(x + 0.2, t["gris"], 0.4, color=BLEU, label="DINOv2 gris")
    ax.set_xticks(x, VERSIONS_TEST, rotation=45, ha="right", fontsize=8)
    ax.set_ylim(0, 1)
    ax.set_ylabel("part des images bien classées")
    ax.set_title(f"DINOv2 : test de robustesse ({n} individus, {n_par_ind} images chacun)", fontsize=10,
                 fontweight="bold", color=TEXTE)
    ax.legend(frameon=False, fontsize=8)
    ax.grid(axis="y", color="#e7e7e7")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    fig.tight_layout()
    fig.savefig(sortie_fig, dpi=100)
    plt.close(fig)
    print(f"Figure écrite : {sortie_fig}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--racine", default="data/raw")
    p.add_argument("--pixels", default="data/processed/mesures_pixels_micro.csv")
    p.add_argument("--cache", default="data/processed/dinov2_200x1500.npz")
    p.add_argument("--figures", default="figures/images")
    p.add_argument("--taille", type=int, default=448)
    p.add_argument("--n-robustesse", type=int, default=4, help="images testées par individu")
    p.add_argument("--sans-robustesse", action="store_true")
    a = p.parse_args()
    racine, figs = Path(a.racine) / "micro", Path(a.figures)
    figs.mkdir(parents=True, exist_ok=True)

    pix_tout = pd.read_csv(a.pixels, dtype={"lot": str, "zone": str})
    m = pix_tout[pix_tout.grossissement == GROSS].sort_values("nom_image").reset_index(drop=True)
    m["famille_affichee"] = np.where(m.famille == "Inconnu", m.ordre + " (fam. inconnue)", m.famille)

    dino = None
    cache = Path(a.cache.replace(".npz", f"_{a.taille}.npz"))
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        if list(z["noms"]) == list(m.nom_image):
            emb = {mode: z[mode] for mode in MODES}
            print(f"Cache relu : {cache}")
        else:
            z = None
    if not cache.exists() or z is None:
        dino = Dino(a.taille)
        chemins = [racine / i / n for i, n in zip(m.id_individu, m.nom_image)]
        emb = {mode: tout_embedder(dino, chemins, mode) for mode in MODES}
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache, noms=np.array(m.nom_image), **{k: v.astype(np.float16) for k, v in emb.items()})
        print(f"Cache écrit : {cache}")
    emb = {k: v.astype(np.float32) for k, v in emb.items()}

    pd.set_option("display.width", 220)
    for mode in MODES:
        analyse_voisins(m, emb[mode], mode)
    pred = analyse_prediction(m, emb)
    figure_tsne(m, emb, figs / "dinov2_tsne.png")
    if dino is None:
        dino = Dino(a.taille)
    figure_attention(m, dino, racine, figs / "dinov2_attention.jpg")
    if not a.sans_robustesse:
        test_robustesse(m, dino, pred, pix_tout, racine, a.n_robustesse,
                        Path(a.cache).parent / "dinov2_robustesse.csv", figs / "dinov2_robustesse.png")


if __name__ == "__main__":
    main()
