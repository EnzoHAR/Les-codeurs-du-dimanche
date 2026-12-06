"""Serveur local de l'interface Iris (page Identifier).

Uniquement la bibliothèque standard de Python : rien à installer en plus.
Routes :
  GET  /                    la page app/index.html
  GET  /api/modeles         modèles disponibles et grossissements lus par chacun
  POST /api/predire         images envoyées par la page Identifier (+ champs topk, modele)
  GET  /api/jury            liste des individus de data/raw/dataset_jury/micro/
  POST /api/jury/predire    {"individu": "lot06_ind1", "topk": 3, "modele": "x200"}

Lancement, depuis la racine du dépôt :
    python scripts/serveur_interface.py                  -> http://localhost:5000
    python scripts/serveur_interface.py --host 0.0.0.0   (dans un conteneur Docker)
"""

import argparse
import json
import os
import sys
import tempfile
import traceback
from email.parser import BytesParser
from email.policy import default as POLITIQUE
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

RACINE = Path(__file__).resolve().parent.parent
PAGE = RACINE / "app" / "index.html"
JURY = RACINE / "data" / "raw" / "dataset_jury"
EXT_TIFF = {".tif", ".tiff"}

# Les scripts du modèle utilisent des chemins relatifs (ex. models/taxonomie_dinov2.joblib) :
# on se place à la racine du dépôt, quel que soit le dossier d'où la commande est lancée.
os.chdir(RACINE)
if not (RACINE / "models" / "taxonomie_dinov2.joblib").exists():
    sys.exit(
        f"Fichier du modèle introuvable : {RACINE / 'models' / 'taxonomie_dinov2.joblib'}\n"
        "Entraînez-le une fois avec :  python scripts/predire_taxonomie.py entrainer\n"
        "puis relancez :  python scripts/serveur_interface.py"
    )

print(
    "Chargement du modèle… (environ 5 s, plus le téléchargement de DINOv2 la première fois)",
    flush=True,
)
from pont_interface import DEFAUT, PAQUETS, grossissements, identifier  # noqa: E402  (charge DINOv2 et les .joblib une seule fois)

print(f"Modèle(s) chargé(s) : {', '.join(PAQUETS)}.", flush=True)


def lire_formulaire(entetes, corps: bytes):
    """Découpe un envoi multipart/form-data en (fichiers, champs)."""
    msg = BytesParser(policy=POLITIQUE).parsebytes(
        b"Content-Type: " + entetes["Content-Type"].encode() + b"\r\n\r\n" + corps
    )
    fichiers, champs = [], {}
    for partie in msg.iter_parts():
        nom = partie.get_param("name", header="content-disposition")
        nom_fichier = partie.get_filename()
        contenu = partie.get_payload(decode=True) or b""
        if nom_fichier is not None:
            fichiers.append((nom_fichier, contenu))
        elif nom:
            champs[nom] = contenu.decode("utf-8", "replace")
    return fichiers, champs


def individus(sous_dossier: str) -> list[dict]:
    """Dossiers d'individus réellement présents dans dataset_jury/<sous_dossier>/."""
    base = JURY / sous_dossier
    if not base.is_dir():
        return []
    sortie = []
    for d in sorted(
        p for p in base.iterdir() if p.is_dir() and not p.name.startswith(".")
    ):
        nb = sum(
            1 for f in d.rglob("*") if f.is_file() and f.suffix.lower() in EXT_TIFF
        )
        sortie.append({"id": d.name, "nb": nb})
    return sortie


def lire_modele(valeur):
    return valeur if valeur in PAQUETS else DEFAUT


def lancer_identification(chemins, topk, modele=DEFAUT):
    """Appelle identifier() et renvoie (code HTTP, réponse JSON)."""
    try:
        return 200, identifier(chemins, topk=topk, modele=modele)
    except ValueError as e:
        return 400, {"erreur": str(e)}
    except Exception as e:  # TIFF illisible, etc.
        traceback.print_exc()
        return 500, {
            "erreur": f"Une image n'a pas pu être lue ({type(e).__name__} : {e})."
        }


def lire_topk(valeur):
    try:
        return max(1, min(5, int(valeur)))
    except (TypeError, ValueError):
        return 3


class Gestionnaire(BaseHTTPRequestHandler):
    def envoyer(self, code, corps: bytes, type_="application/json; charset=utf-8"):
        self.send_response(code)
        self.send_header("Content-Type", type_)
        self.send_header("Content-Length", str(len(corps)))
        self.end_headers()
        self.wfile.write(corps)

    def json(self, code, objet):
        self.envoyer(code, json.dumps(objet, ensure_ascii=False).encode("utf-8"))

    def do_GET(self):
        chemin = self.path.split("?")[0].split("#")[0]
        if chemin in ("/", "/index.html"):
            self.envoyer(200, PAGE.read_bytes(), "text/html; charset=utf-8")
        elif chemin == "/api/modeles":
            self.json(200, {"defaut": DEFAUT,
                            "modeles": {nom: grossissements(nom) for nom in PAQUETS}})
        elif chemin == "/api/jury":
            self.json(
                200,
                {
                    "existe": JURY.is_dir(),
                    "dossier": "data/raw/dataset_jury",
                    "micro": individus("micro"),
                    "macro": [x["id"] for x in individus("macro")],
                },
            )
        else:
            self.json(404, {"erreur": "Page introuvable."})

    def do_POST(self):
        if self.path == "/api/jury/predire":
            return self.predire_jury()
        if self.path != "/api/predire":
            return self.json(404, {"erreur": "Adresse inconnue."})
        if "multipart/form-data" not in self.headers.get("Content-Type", ""):
            return self.json(
                400, {"erreur": "Envoi attendu au format multipart/form-data."}
            )
        corps = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        fichiers, champs = lire_formulaire(self.headers, corps)
        if not fichiers:
            return self.json(400, {"erreur": "Aucune image reçue."})
        topk = lire_topk(champs.get("topk", 3))
        with tempfile.TemporaryDirectory() as d:
            chemins = []
            for nom, contenu in fichiers:
                # on garde le nom d'origine : le grossissement y est écrit
                chemin = Path(d) / Path(nom.replace("\\", "/")).name
                chemin.write_bytes(contenu)
                chemins.append(str(chemin))
            return self.json(*lancer_identification(chemins, topk, lire_modele(champs.get("modele"))))

    def predire_jury(self):
        try:
            donnees = json.loads(
                self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}"
            )
        except json.JSONDecodeError:
            return self.json(400, {"erreur": "Requête illisible."})
        individu = str(donnees.get("individu", ""))
        # on n'accepte qu'un nom de dossier réellement présent (pas de chemin arbitraire)
        if individu not in {x["id"] for x in individus("micro")}:
            return self.json(
                404,
                {
                    "erreur": f"Individu introuvable dans data/raw/dataset_jury/micro/ : {individu}"
                },
            )
        dossier = JURY / "micro" / individu
        chemins = sorted(
            str(f)
            for f in dossier.rglob("*")
            if f.is_file() and not f.name.startswith(".")
        )
        return self.json(
            *lancer_identification(chemins, lire_topk(donnees.get("topk", 3)),
                                   lire_modele(donnees.get("modele")))
        )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Serveur de l'interface Iris")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=5000)
    a = ap.parse_args()
    print(
        f"Interface disponible sur http://localhost:{a.port}  (Ctrl + C pour arrêter)",
        flush=True,
    )
    try:
        ThreadingHTTPServer((a.host, a.port), Gestionnaire).serve_forever()
    except KeyboardInterrupt:
        pass
