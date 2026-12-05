"""Mesurer l'énergie consommée par notre modèle : entraînement ET utilisation.

Modèle mesuré = le modèle figé (DINOv2 ViT-S/14 gelé + régressions logistiques, seuil 0,5,
models/taxonomie_dinov2.joblib). On ne change rien au modèle : on le chronomètre et on le « wattmètre ».

Phases mesurées, chacune séparément :
  0. repos            : la machine qui ne fait rien pendant 15 s (consommation « de fond »)
  1. chargement       : charger DINOv2 en mémoire (poids déjà dans l'image Docker)
  2. classifieurs     : réentraîner les 15 régressions logistiques à partir du cache d'embeddings
                        (= la partie « apprentissage » proprement dite, DINOv2 n'est pas entraîné)
  3. prediction_3gross : identifier UN coquillage avec toutes ses images (x200, x500, x1500)
  4. prediction_x200   : identifier le même coquillage avec ses seules images x200
Puis on EXTRAPOLE : calcul de tous les embeddings du jeu d'entraînement, validation complète
(un individu mis de côté à tour de rôle), et un an d'utilisation au musée.

Trois façons de compter l'énergie, affichées côte à côte (on garde la meilleure disponible) :
  - RAPL  : compteur d'énergie du processeur (Intel/AMD), lu directement dans /sys/class/powercap.
            C'est une vraie mesure. Souvent illisible par défaut (fichiers réservés à root) :
            voir « Rendre RAPL lisible » ci-dessous.
  - CodeCarbon : utilise RAPL s'il est lisible, sinon une ESTIMATION (TDP du processeur x charge).
  - durée x TDP : estimation grossière, puissance constante = --tdp watts (pire cas).
La RAM n'est mesurée par aucune méthode : CodeCarbon l'estime (≈ 5 W par barrette).

Lancement (racine du projet, dans le conteneur ; ≈ 2 minutes, n'écrit qu'un petit CSV) :
    python scripts/mesure_energie.py
    python scripts/mesure_energie.py --individu lot03_ind1 --tdp 28 --coquillages-par-an 500

Rendre RAPL lisible (facultatif, SUR LA MACHINE HÔTE, hors conteneur, annulé au prochain redémarrage) :
    sudo chmod -R a+r /sys/class/powercap/intel-rapl
Sortie : data/processed/mesure_energie.csv (une ligne par phase).
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

import modele_taxonomie_dinov2 as mt
from modele_taxonomie_dinov2 import GROSSISSEMENTS, INCONNU, charger_images, classifieur, embeddings
from modele_taxonomie_schema import NIVEAUX, preparer

# Intensité carbone de l'électricité française, bilan RTE 2025 :
#   19,6 g CO2/kWh pour la production seule, 29 g CO2e/kWh en cycle de vie (centrales construites, etc.)
G_CO2_KWH = 29.0
RAPL = Path("/sys/class/powercap")


# --------------------------------------------------------------------------
# 1. Les compteurs
# --------------------------------------------------------------------------
def domaines_rapl() -> list[Path]:
    """Domaines « package » (processeur entier) lisibles. Liste vide si RAPL absent ou réservé à root."""
    trouves = []
    for d in sorted(RAPL.glob("intel-rapl*:*")):
        nom, fichier = d / "name", d / "energy_uj"
        if d.name.count(":") != 1 or not nom.exists():  # sous-domaines (core, uncore) ignorés
            continue
        try:
            if nom.read_text().strip().startswith("package") and os.access(fichier, os.R_OK):
                int(fichier.read_text())
                trouves.append(d)
        except (OSError, ValueError):
            pass
    return trouves


def lire_rapl(domaines: list[Path]) -> list[int]:
    return [int((d / "energy_uj").read_text()) for d in domaines]


def joules_rapl(domaines: list[Path], avant: list[int], apres: list[int]) -> float:
    total = 0
    for d, a, b in zip(domaines, avant, apres):
        if b < a:  # le compteur a fait le tour
            b += int((d / "max_energy_range_uj").read_text())
        total += b - a
    return total / 1e6


def tracker_codecarbon():
    try:
        from codecarbon import OfflineEmissionsTracker
    except ImportError:
        return None
    options = dict(country_iso_code="FRA", measure_power_secs=1, save_to_file=False, log_level="error")
    try:
        return OfflineEmissionsTracker(tracking_mode="process", **options)
    except TypeError:
        return OfflineEmissionsTracker(**options)


class Mesure:
    """with Mesure("nom") as m: ...  -> durée, énergie RAPL, énergie CodeCarbon."""

    def __init__(self, nom: str, domaines: list[Path], codecarbon: bool):
        self.nom, self.domaines, self.cc = nom, domaines, codecarbon
        self.res = {"phase": nom}

    def __enter__(self):
        self.tracker = tracker_codecarbon() if self.cc else None
        if self.tracker is not None:
            self.tracker.start()
        self.r0 = lire_rapl(self.domaines) if self.domaines else None
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        duree = time.perf_counter() - self.t0
        self.res["duree_s"] = duree
        if self.domaines:
            self.res["cpu_rapl_J"] = joules_rapl(self.domaines, self.r0, lire_rapl(self.domaines))
        if self.tracker is not None:
            self.tracker.stop()
            data = getattr(self.tracker, "final_emissions_data", None)
            if data is not None:
                self.res["cpu_codecarbon_J"] = getattr(data, "cpu_energy", np.nan) * 3.6e6
                self.res["ram_codecarbon_J"] = getattr(data, "ram_energy", np.nan) * 3.6e6
                self.res["cpu_modele"] = getattr(data, "cpu_model", "")
        print(f"  {self.nom:18s} {duree:7.1f} s")
        return False


# --------------------------------------------------------------------------
# 2. Les phases
# --------------------------------------------------------------------------
def phase_classifieurs(df: pd.DataFrame, a) -> None:
    """Même boucle que « predire_taxonomie.py entrainer », sans réécrire le modèle figé."""
    mt.POIDS = "equilibre"
    for gross in GROSSISSEMENTS:
        e = embeddings(df, gross, Path(a.racine) / "micro", Path(a.cache), 448)
        d = df[df.grossissement == gross].reset_index(drop=True)
        for niv in NIVEAUX:
            connu = (d[niv] != INCONNU).to_numpy(dtype=bool)
            y = d[niv].to_numpy(dtype=object)[connu]
            if len(set(y)) > 1:
                classifieur().fit(e[connu], y)


def phase_prediction(dino, d: pd.DataFrame, modele: dict, seuil: float) -> pd.DataFrame:
    """Chemin complet d'une vraie prédiction : lire les .tif, DINOv2, régressions, vote, descente."""
    from dinov2_explorer import tout_embedder
    from predire_taxonomie import descendre, probabilites

    d = d.reset_index(drop=True)
    e = tout_embedder(dino, list(d.chemin), "couleur").astype(np.float32)
    return descendre(probabilites(d.drop(columns=NIVEAUX, errors="ignore"), e, modele["modeles"]), seuil)


# --------------------------------------------------------------------------
# 3. Bilan
# --------------------------------------------------------------------------
def energie(r: pd.Series, p_repos: float, tdp: float) -> tuple[float, str]:
    """Énergie CPU d'une phase en joules, meilleure méthode disponible, consommation de fond retirée."""
    if not np.isnan(r.get("cpu_rapl_J", np.nan)):
        return r.cpu_rapl_J - p_repos * r.duree_s, "RAPL (mesure)"
    if not np.isnan(r.get("cpu_codecarbon_J", np.nan)):
        return r.cpu_codecarbon_J, "CodeCarbon (estimation)"
    return tdp * r.duree_s, "durée x TDP (pire cas)"


def wh(j: float) -> str:
    return f"{j / 3600:8.3f} Wh"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--csv", default="data/raw/dataset_nacre_train.csv")
    p.add_argument("--racine", default="data/raw", help="dossier qui contient micro/")
    p.add_argument("--cache", default="data/processed")
    p.add_argument("--modele", default="models/taxonomie_dinov2.joblib")
    p.add_argument("--individu", default="lot03_ind1", help="coquillage utilisé pour la prédiction")
    p.add_argument("--tdp", type=float, default=28.0, help="puissance max du processeur (W), cf. sa fiche")
    p.add_argument("--coquillages-par-an", type=int, default=500, help="scénario d'utilisation au musée")
    p.add_argument("--sans-codecarbon", action="store_true")
    p.add_argument("--sortie", default="data/processed/mesure_energie.csv")
    a = p.parse_args()

    import joblib

    # ---- Machine -------------------------------------------------------
    cpu = next((l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")), "?")
    domaines = domaines_rapl()
    print(f"Processeur : {cpu} ({os.cpu_count()} fils)")
    print(f"RAPL : {'lisible, ' + str(len(domaines)) + ' domaine(s) package' if domaines else 'ILLISIBLE'}"
          f" -> {'vraie mesure' if domaines else 'estimations seulement (voir le haut du script)'}")
    cc = not a.sans_codecarbon and tracker_codecarbon() is not None
    print(f"CodeCarbon : {'oui' if cc else 'non'}\n")

    df = preparer(charger_images(Path(a.csv)))
    df = df[df.grossissement.isin(GROSSISSEMENTS)].reset_index(drop=True)
    d_ind = df[df.id_individu == a.individu].copy()
    if d_ind.empty:
        raise SystemExit(f"Individu {a.individu} absent du CSV")
    d_ind["chemin"] = [Path(a.racine) / "micro" / i / n for i, n in zip(d_ind.id_individu, d_ind.nom_image)]
    d_200 = d_ind[d_ind.grossissement == "200x200"]
    modele = joblib.load(a.modele)

    # ---- Mesures ---------------------------------------------------------
    print("Mesures :")
    lignes = []
    with Mesure("repos", domaines, cc) as m:
        time.sleep(15)
    lignes.append(m.res)
    with Mesure("chargement", domaines, cc) as m:
        from dinov2_explorer import Dino

        dino = Dino(448)
    lignes.append(m.res)
    with Mesure("classifieurs", domaines, cc) as m:
        phase_classifieurs(df, a)
    lignes.append(m.res)
    with Mesure("prediction_3gross", domaines, cc) as m:
        rep3 = phase_prediction(dino, d_ind, modele, modele["seuil"])
    lignes.append({**m.res, "n_images": len(d_ind)})
    with Mesure("prediction_x200", domaines, cc) as m:
        rep1 = phase_prediction(dino, d_200, modele, modele["seuil"])
    lignes.append({**m.res, "n_images": len(d_200)})

    t = pd.DataFrame(lignes).set_index("phase")
    for col in ("cpu_rapl_J", "cpu_codecarbon_J", "ram_codecarbon_J", "n_images"):
        if col not in t:
            t[col] = np.nan
    p_repos = t.loc["repos", "cpu_rapl_J"] / t.loc["repos", "duree_s"] if domaines else 0.0
    calcul = [energie(r, p_repos, a.tdp) for _, r in t.iterrows()]
    t["cpu_J"] = [float(c[0]) for c in calcul]
    t["methode"] = [c[1] for c in calcul]
    t["puissance_W"] = t.cpu_J / t.duree_s
    Path(a.sortie).parent.mkdir(parents=True, exist_ok=True)
    t.to_csv(a.sortie)

    pd.set_option("display.width", 200)
    print("\n=== Mesures brutes (J = joules ; 3600 J = 1 Wh) ===")
    print(t.drop(columns=["cpu_modele"], errors="ignore").round(2).to_string())
    if domaines:
        print(f"\nConsommation de fond (repos) : {p_repos:.1f} W, retirée des autres phases.")
    if t.ram_codecarbon_J.notna().any():
        print("RAM (estimation CodeCarbon, non incluse dans cpu_J) : "
              + ", ".join(f"{k} {v / 3600:.3f} Wh" for k, v in t.ram_codecarbon_J.drop("repos").items()))

    same3 = (rep3.reponse.to_numpy() == rep1.reponse.to_numpy()).all()
    print(f"\nRéponses x200 seule identiques aux 3 grossissements pour {a.individu} : {'oui' if same3 else 'NON'}")

    # ---- Extrapolations ------------------------------------------------
    j_img = t.loc["prediction_3gross", "cpu_J"] / t.loc["prediction_3gross", "n_images"]
    s_img = t.loc["prediction_3gross", "duree_s"] / t.loc["prediction_3gross", "n_images"]
    n_train = len(df)
    n_ind = df.id_individu.nunique()
    j_extr = j_img * n_train
    j_clf = t.loc["classifieurs", "cpu_J"]
    j_valid = j_clf * n_ind  # la validation réentraîne les classifieurs une fois par individu mis de côté
    j_3 = t.loc["prediction_3gross", "cpu_J"]
    j_1 = t.loc["prediction_x200", "cpu_J"]
    n_an = a.coquillages_par_an

    def co2(j: float) -> str:
        return f"{j / 3.6e6 * G_CO2_KWH:8.3f} g CO2e"

    print(f"\n=== Extrapolations (méthode : {t.loc['prediction_3gross', 'methode']}) ===")
    print(f"Par image : {s_img:.2f} s, {j_img:.1f} J")
    print(f"{'Entraînement':48s}")
    print(f"  {'embeddings DINOv2 des ' + str(n_train) + ' images (une fois)':46s} {wh(j_extr)}  {co2(j_extr)}"
          f"  ({s_img * n_train / 60:.0f} min)")
    print(f"  {'15 régressions logistiques':46s} {wh(j_clf)}  {co2(j_clf)}")
    print(f"  {'validation (' + str(n_ind) + ' individus mis de côté)':46s} {wh(j_valid)}  {co2(j_valid)}")
    print("Utilisation")
    print(f"  {'1 coquillage, 3 grossissements (' + str(len(d_ind)) + ' images)':46s} {wh(j_3)}  {co2(j_3)}")
    print(f"  {'1 coquillage, x200 seule (' + str(len(d_200)) + ' images)':46s} {wh(j_1)}  {co2(j_1)}")
    print(f"  {str(n_an) + ' coquillages/an, 3 grossissements':46s} {wh(j_3 * n_an)}  {co2(j_3 * n_an)}")
    print(f"  {str(n_an) + ' coquillages/an, x200 seule':46s} {wh(j_1 * n_an)}  {co2(j_1 * n_an)}")
    print(f"\nTaille du modèle : {Path(a.modele).stat().st_size / 1e6:.1f} Mo ; caches d'embeddings : "
          f"{sum(f.stat().st_size for f in Path(a.cache).glob('dinov2_*_448.npz')) / 1e6:.1f} Mo")
    print(f"Intensité carbone utilisée : {G_CO2_KWH} g CO2e/kWh (France, RTE 2025, cycle de vie)")
    print(f"Mesures écrites : {a.sortie}")


if __name__ == "__main__":
    main()
