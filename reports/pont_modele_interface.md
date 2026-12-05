# Brancher le modèle sur l'interface

5 décembre 2026 · Mariam (version en ligne : https://claude.ai/artifact/L485qbamDB6FuBhQFerfb9)

> **Mise à jour du 5 décembre, 23 h : deux modèles, au choix de l'utilisateur.** Le modèle recommandé (par défaut) n'utilise que les images x200 : avec lui, l'interface demande des images `…_200x200.tif`, et les x500 et x1500 sont ignorées. Le premier modèle, à 3 grossissements, reste proposé dans le réglage « Modèle utilisé ».

## En bref

L'interface envoie au modèle les images **micro** d'un seul coquillage. Le modèle renvoie, pour chaque rang (classe, ordre, famille, genre, espèce), une catégorie et une certitude entre 0 et 1.

- **Ce que fait le modèle** : DINOv2 (un réseau pré-entraîné, gelé) transforme chaque image en un vecteur de 768 nombres. Une régression logistique par rang (et par grossissement pour le modèle à 3 grossissements) donne des probabilités. On fait la moyenne sur toutes les images du coquillage, puis on descend l'arbre taxonomique officiel de l'équipe, de la classe à l'espèce.
- **Deux modèles au choix** : « x200 seul » (recommandé, par défaut) attend des fichiers `…_200x200.tif` ; « 3 grossissements » attend des fichiers `…_200x200.tif`, `…_200x500.tif` et `…_200x1500.tif`.
- **Ce que l'interface donne** : une liste de fichiers TIFF micro d'un même coquillage, dont le nom indique le grossissement, plus le nom du modèle choisi.
- **Pourquoi le x200 seul** : en validation (28 coquillages, chacun laissé de côté à tour de rôle), le x200 seul fait au moins aussi bien que les trois grossissements réunis, à chaque rang. Ajouter le x500 et le x1500 n'apporte rien et triple le nombre de photos à prendre. Comme pour la macro, nous réduisons donc la prise de vue au strict nécessaire.
- **Ce que l'interface reçoit** : pour chaque rang, la catégorie la plus probable compatible avec le rang du dessus, sa certitude, et si on le souhaite les autres propositions.
- **Le modèle tourne en Python.** La page `app/index.html` est une page statique dans le navigateur : il faut un petit serveur Python entre les deux (section « Appel Python »).
- **Le modèle est figé** : seuil de certitude validé 0,5, moyenne des probabilités, cohérence hiérarchique toujours imposée. Les autres réglages de la page Paramètres sont possibles, mais n'ont pas été validés (section « Paramètres »).

## Fichiers et installation

Le serveur de l'interface a besoin du fichier du modèle, de 7 scripts Python et des poids de DINOv2. Tout est déjà dans le dépôt de l'équipe et dans l'image Docker.

| Fichier | Rôle |
| --- | --- |
| `models/taxonomie_dinov2.joblib` (environ 1 Mo) | Les 5 classifieurs entraînés (un par rang, sur les images x200), la liste des grossissements utilisés (`200x200`), le seuil 0,5 et la taille d'image 448 |
| `models/taxonomie_dinov2_3grossissements.joblib` (2,7 Mo) | Le premier modèle : 15 classifieurs (5 rangs × 3 grossissements), le seuil 0,5. Proposé au choix dans l'interface |
| `scripts/predire_taxonomie.py` | Lecture des images, vote par coquillage, sorties |
| `scripts/modele_taxonomie_dinov2.py` | Calcul des vecteurs DINOv2 et classifieur |
| `scripts/modele_taxonomie_schema.py` | Descente dans l'arbre et abstention |
| `scripts/conditional_parent_descent.py` | L'arbre taxonomique officiel (`SCHEMA_CHILDREN`) |
| `scripts/dinov2_explorer.py`, `scripts/test_robustesse.py`, `scripts/decouverte_images_filtres.py` | Chargement de DINOv2 et recadrage du centre de l'image |

- **Dépendances** : torch, timm, scikit-learn, pandas, numpy, pillow, scipy, matplotlib, joblib, toutes déjà dans l'image Docker. Gardez **la même version de scikit-learn** que celle qui a entraîné le modèle : un fichier `.joblib` ne se relit pas toujours avec une autre version.
- **Poids de DINOv2** (environ 90 Mo) : ils sont téléchargés depuis Hugging Face au premier lancement, puis gardés en cache. Le jour du jury, la machine n'aura peut-être pas internet. Il faut donc les télécharger pendant la construction de l'image Docker, ou monter le dossier de cache `~/.cache/huggingface`.
- **Réentraîner** n'est utile que si les données d'entraînement changent : `python scripts/predire_taxonomie.py entrainer --csv data/raw/dataset_nacre_train_complet.csv` (quelques secondes, grâce aux vecteurs en cache). Par défaut, il n'utilise que le x200 (`--grossissements 200x200`). Pour le modèle à 3 grossissements : `--grossissements 200x200,200x500,200x1500 --modele models/taxonomie_dinov2_3grossissements.joblib`.

## Entrées

Le modèle attend les images TIFF micro d'un seul coquillage, avec le grossissement écrit à la fin du nom du fichier. Les grossissements utiles dépendent du modèle choisi.

| Modèle (`modele`) | Fichier | Images utilisées | Images ignorées |
| --- | --- | --- | --- |
| `x200` (recommandé, par défaut) | `models/taxonomie_dinov2.joblib` | `…_200x200.tif`, environ 9 par coquillage (5 au minimum) | x500, x1500, autres formats |
| `3gross` | `models/taxonomie_dinov2_3grossissements.joblib` | `…_200x200.tif`, `…_200x500.tif`, `…_200x1500.tif`, souvent 27 par coquillage | autres formats |

| Contrainte | Valeur attendue | Si elle n'est pas respectée |
| --- | --- | --- |
| Type d'image | Micro (nacre au microscope) | Les images macro ne sont pas utilisées par ce modèle |
| Format | `.tif` ou `.tiff`, RGB 8 bits | Les PNG, JPG et WebP sont ignorés, même si la page les accepte |
| Nom du fichier | Se termine par `_200x200` (et, pour le modèle 3 grossissements, aussi `_200x500` ou `_200x1500`) avant l'extension, par exemple `lot09_ind1_3_200x200.tif` | L'image est ignorée et listée dans `images_ignorees` |
| Taille | 2048 × 1536 px, comme les images d'entraînement | Le modèle garde le centre (1024 × 1024 px), puis le réduit à 448 px. Une image plus petite change l'échelle : le résultat n'est plus fiable |
| Coquillage | Un seul par appel | Les images de deux coquillages seraient moyennées ensemble : le résultat serait faux |
| Nombre d'images | De 1 à plus de 100 | Validé avec toutes les images d'un coquillage : souvent 9 en x200 seul, 27 avec 3 grossissements. Environ 5 images x200 suffisent. Avec 1 ou 2 images, la certitude est moins fiable |

- **Les coins de l'image** portent la date, l'objectif et la barre d'échelle. Le modèle les ignore volontairement, car il ne regarde que le centre. L'interface n'a rien à recadrer : il faut envoyer l'image d'origine.
- **Avec le modèle x200, un seul grossissement est utilisé.** Si l'utilisateur envoie aussi des x500 ou x1500, elles sont ignorées sans erreur. Si aucune image utilisable n'est envoyée, `identifier` répond par une erreur qui le dit.
- **Avec le modèle 3 grossissements**, les trois ne sont pas obligatoires : le modèle fait voter les images disponibles.
- **Pourquoi recommander le x200 seul** : en validation, il fait au moins aussi bien que les 3 grossissements à chaque rang, avec trois fois moins de photos. Le modèle 3 grossissements reste proposé pour comparer.
- **Taille des envois** : une image TIFF pèse environ 9 Mo, donc un coquillage pèse environ 80 Mo en x200 seul (9 images) et 250 Mo avec 3 grossissements (27 images). En local, ce n'est pas un problème.

## Appel Python

Une seule fonction suffit : `identifier(chemins)` reçoit les chemins des images d'un coquillage et renvoie le chemin complet dans l'arbre, sans aucun seuil. L'interface applique ensuite le seuil choisi par l'utilisateur (section « Paramètres »). Ce code réutilise les fonctions du modèle, sans rien modifier. Nous l'avons testé sur des données fictives.

```python
# scripts/pont_interface.py : exemple, à placer à côté des scripts du modèle
import time
from pathlib import Path

import joblib
import pandas as pd

from dinov2_explorer import Dino, tout_embedder
from modele_taxonomie_schema import NIVEAUX, descendre, enfants
from predire_taxonomie import MOTIF_GROSS, probabilites

# les deux modèles, chargés une seule fois au démarrage du serveur
FICHIERS = {"x200": "models/taxonomie_dinov2.joblib",
            "3gross": "models/taxonomie_dinov2_3grossissements.joblib"}
PAQUETS = {nom: joblib.load(f) for nom, f in FICHIERS.items()}
DINO = Dino(PAQUETS["x200"]["taille"])  # une seule fois (environ 5 s), commun aux deux modèles


def identifier(chemins: list[str], topk: int = 3, modele: str = "x200") -> dict:
    """Images micro d'UN coquillage -> chemin complet dans l'arbre, sans seuil."""
    t0 = time.time()
    PAQUET = PAQUETS[modele]
    GROSSISSEMENTS = PAQUET.get("grossissements", ["200x200", "200x500", "200x1500"])
    lignes, ignorees = [], []
    for c in map(Path, chemins):
        m = MOTIF_GROSS.search(c.name)
        if m and m.group(1) in GROSSISSEMENTS:
            lignes.append({"id_individu": "coquillage", "nom_image": c.name,
                           "grossissement": m.group(1), "chemin": c})
        else:
            ignorees.append(c.name)
    if not lignes:
        raise ValueError(f"Aucune image utilisable par le modèle {modele} : noms attendus « …_" + "».tif, « …_".join(GROSSISSEMENTS) + ".tif ».")
    df = pd.DataFrame(lignes)
    vecteurs = tout_embedder(DINO, list(df.chemin), "couleur")
    res = probabilites(df, vecteurs, PAQUET["modeles"], GROSSISSEMENTS).set_index("niveau")
    chemin = descendre(res.reset_index(), "actuelle", 0.0).set_index("niveau")

    sortie, parent, parent_niv = {}, None, None
    for niv in NIVEAUX:
        p = res.loc[niv].filter(like="p_").dropna().astype(float)
        p.index = p.index.str[2:]
        possibles = p[[c for c in enfants(parent_niv, parent, niv) if c in p.index]].sort_values(ascending=False)
        label = chemin.loc[niv, "reponse"]
        if label == "je ne sais pas":      # l'arbre s'arrête ici (ex. genre des Veneridae)
            sortie[niv] = None
            continue
        sortie[niv] = {"label": label, "p": round(float(possibles.iloc[0]), 4),
                       "alternatives": [{"label": k, "p": round(float(v), 4)}
                                        for k, v in possibles.iloc[1:topk].items()]}
        parent, parent_niv = label, niv
    return {**sortie, "modele": modele, "nb_images": len(df),
            "grossissements": df.grossissement.value_counts().to_dict(),
            "images_ignorees": ignorees, "temps_s": round(time.time() - t0, 1)}
```

La page HTML tourne dans le navigateur et ne peut pas appeler Python directement. Il faut un petit serveur local qui reçoit les fichiers, les enregistre dans un dossier temporaire **en gardant leur nom** (le grossissement y est écrit), appelle `identifier`, puis renvoie le résultat en JSON. Par exemple, avec Flask (licence BSD) :

```python
# exemple de route : POST /api/predire, fichiers dans le champ "images"
import tempfile
from pathlib import Path
from flask import Flask, jsonify, request, send_from_directory
from pont_interface import identifier

app = Flask(__name__)

@app.post("/api/predire")
def predire():
    with tempfile.TemporaryDirectory() as d:
        chemins = []
        for f in request.files.getlist("images"):
            chemin = Path(d) / Path(f.filename).name
            f.save(chemin)
            chemins.append(str(chemin))
        try:
            return jsonify(identifier(chemins, topk=int(request.form.get("topk", 3))))
        except ValueError as e:
            return jsonify({"erreur": str(e)}), 400

@app.get("/")
def page():
    return send_from_directory("app", "index.html")
```

Côté page, la fonction `predire(images, params)` déjà prévue dans `index.html` n'aurait qu'à envoyer les fichiers :

```javascript
const fd = new FormData();
images.forEach(f => fd.append("images", f, f.name));
fd.append("topk", params.topk);
const rep = await fetch("/api/predire", { method: "POST", body: fd });
const brut = await rep.json();   // puis appliquer le seuil (section Paramètres)
```

## Sorties

`identifier` renvoie déjà le format attendu par `afficherPredictions` dans `index.html`, `{classe:{label, p}, …, espece:{label, p}}`, plus quelques champs d'information. Exemple pour un ormeau, avec 5 fichiers dont 2 ignorés (une image x1500 et un fichier texte) :

```json
{
  "classe":  {"label": "Gasteropode", "p": 0.9281, "alternatives": [{"label": "Bivalve", "p": 0.0719}]},
  "ordre":   {"label": "Lepetellida", "p": 0.9067, "alternatives": [{"label": "Trochida", "p": 0.0295}]},
  "famille": {"label": "Haliotidae", "p": 0.9081, "alternatives": []},
  "genre":   {"label": "Haliotis", "p": 0.9185, "alternatives": []},
  "espece":  {"label": "Haliotis tuberculata", "p": 0.9401, "alternatives": []},
  "modele": "x200",
  "nb_images": 3,
  "grossissements": {"200x200": 3},
  "images_ignorees": ["lot06_ind1_2_200x1500.tif", "readme.txt"],
  "temps_s": 3.6
}
```

| Champ | Signification |
| --- | --- |
| `label` | Catégorie la plus probable parmi les enfants du rang du dessus, d'après l'arbre officiel |
| `p` | Certitude entre 0 et 1 : la probabilité moyenne de la catégorie sur toutes les images, comparée à **toutes** les catégories du rang. Elle peut donc baisser ou monter d'un rang à l'autre |
| `alternatives` | Les autres enfants possibles, du plus au moins probable (`topk - 1` au maximum). Une liste vide veut dire que l'arbre ne prévoit qu'un enfant connu |
| `null` à un rang | L'arbre n'a aucune catégorie connue sous le rang du dessus, par exemple le genre des Veneridae. À afficher comme « Non renseigné », pas comme une erreur |
| `modele`, `nb_images`, `grossissements` | Le modèle utilisé et ce qui a vraiment servi au vote |
| `images_ignorees` | Fichiers non utilisés : mauvais format, nom sans grossissement, ou grossissement que le modèle choisi n'utilise pas |
| `temps_s` | Durée du calcul, environ 1 s par image sur un ordinateur portable sans carte graphique |

Les catégories que le modèle peut répondre, écrites comme dans le CSV des organisateurs :

| Rang | Catégories |
| --- | --- |
| Classe | Bivalve, Gasteropode |
| Ordre | Lepetellida, Ostreida, Pectinida, Pteriida, Trochida, Unionoida, Veneroida |
| Famille | Anomiidae, Calliostomatidae, Haliotidae, Margaritiferidae, Pteriidae, Trochidae, Veneridae |
| Genre | Anomia, Calliostoma, Haliotis, Margaritifera, Pinctada, Trochus |
| Espèce | *Haliotis tuberculata*, *Margaritifera margaritifera*, *Pinctada margaritifera*, *Pinctada maxima*, *Trochus niloticus* |

L'espèce est renvoyée avec son genre, car le nom *margaritifera* existe dans deux genres. Les noms sont sans accent (« Gasteropode ») et la page peut les afficher autrement (« Gastéropode »), mais l'exemple de format dans `index.html` (« Bivalvia ») ne correspond pas aux noms renvoyés. Le genre Monodonta est dans l'arbre, mais aucun coquillage d'entraînement n'en est un : le modèle ne le proposera jamais.

## Paramètres modulables par l'utilisateur

Seuls le seuil de certitude, son comportement et le nombre de propositions changent vraiment le résultat. Les autres réglages de la page Paramètres n'ont pas d'équivalent validé dans le modèle.

| Réglage de la page | Ce qu'il change dans le modèle | Recommandation |
| --- | --- | --- |
| Seuil de confiance global (`seuil`) | Sous ce seuil, le rang et tous ceux du dessous deviennent « je ne sais pas » | **50 %** par défaut, et non 70 %. C'est le seuil validé. Entre 40 et 70 %, le modèle s'abstient aussi bien face aux catégories jamais vues. Plus haut, il se tait sur des coquillages qu'il aurait bien classés |
| Seuil par rang (`seuils`) | Possible, car `identifier` renvoie toute la descente sans seuil | Laisser la même valeur partout : des seuils différents par rang n'ont pas été testés |
| Si la certitude est sous le seuil (`sousSeuil`) | Voir le code ci-dessous | « S'arrêter au rang supérieur sûr » par défaut : c'est le comportement validé. « Afficher quand même » peut servir à explorer, avec la mention « incertain » |
| Nombre de propositions par rang (`topk`) | Nombre de catégories renvoyées dans `alternatives` + 1 | Libre, de 1 à 5 |
| Imposer la cohérence hiérarchique (`hier`) | Toujours imposée par le modèle, qui suit l'arbre officiel | Bloquer la case sur « oui » ou la retirer |
| Combinaison des images (`agreg`) | Le modèle fait toujours la moyenne des probabilités | Garder « Moyenne » seulement. Le vote majoritaire et l'image la plus sûre n'existent pas et n'ont pas été validés |
| Type d'images (`typeImg`) | Le modèle ne lit que les images micro | Fixer « Micro uniquement ». Il n'y a pas de modèle macro : seuls 5 coquillages ont des images macro |
| Modèle utilisé (`modele`) | Choisit le fichier : `x200` = `models/taxonomie_dinov2.joblib`, `3gross` = `models/taxonomie_dinov2_3grossissements.joblib`. Envoyer la valeur à `/api/predire` dans le champ `modele` et la passer à `identifier(..., modele=...)` | Deux choix : « x200 seul (recommandé) » par défaut, et « 3 grossissements ». Adapter le texte d'aide des formats au modèle choisi |

Le seuil s'applique côté page, sur la réponse brute de `identifier`. Dès qu'un rang est sous son seuil, tous les rangs du dessous dépendent d'un parent incertain : ils deviennent incertains eux aussi.

```javascript
function appliquerSeuil(brut, params) {
  const res = {};
  let incertain = false;
  for (const [k] of RANGS) {
    const r = brut[k];
    if (!r) { res[k] = null; continue; }                 // l'arbre s'arrête ici
    incertain = incertain || r.p < params.seuils[k] / 100;
    if (!incertain) res[k] = r;
    else if (params.sousSeuil === "afficher") res[k] = { ...r, label: r.label + " (incertain)" };
    else if (params.sousSeuil === "incertain") res[k] = { label: "Incertain", p: r.p };
    else res[k] = null;                                    // "remonter" : dernier rang sûr
  }
  return res;
}
```

Avec un seuil de 50 % et l'option « S'arrêter au rang supérieur sûr », la page donne exactement les réponses du modèle validé.

## Correspondance avec l'interface existante

Les deux fonctions vides de `index.html`, `predire` et `predireJury`, sont les seuls points de branchement. Le reste de la page peut rester tel quel, à quelques textes près.

| Page | Point de branchement | Ce que le modèle impose ou propose |
| --- | --- | --- |
| Identifier | `predire(images, params)` : envoyer les fichiers à `/api/predire`, puis `appliquerSeuil`, puis retourner le résultat à `afficherPredictions` | Le texte « Formats acceptés : TIF, TIFF, PNG, JPG, WebP » devrait devenir « TIFF micro ». Afficher `images_ignorees` s'il y en a, et `nb_images` dans le statut |
| Jeu de test jury | `predireJury(type, individu, params)` : le serveur lit `dataset_jury/micro/<individu>/*.tif` et appelle `identifier` avec le modèle choisi (le modèle x200 ignore lui-même les autres grossissements) | Le jeu du jury est sur la clé USB de Mariam (`DataChallenge_Nacre/dataset_jury/`). Il faut le monter dans le conteneur en lecture seule, là où la page l'attend (`data/raw/dataset_jury/`). Mieux vaut lister les dossiers réels que garder la liste écrite en dur (`lot06_ind1`, `lot14_ind1`, …), que nous n'avons pas vérifiée. Le bouton Macro n'a pas de modèle derrière |
| Fonctionnement | Textes à remplir | Ce n'est pas une méthode différente par rang : c'est la même méthode (DINOv2 puis une régression logistique), avec un classifieur par rang. Les textes peuvent reprendre le document [Notre modèle candidat](https://claude.ai/artifact/51cswMEKYWiuvqtzSeHPoR) |
| Guide de prise de vue | Textes à remplir | Avec le modèle recommandé : images micro TIFF au grossissement **x200 seulement**, nommées `…_200x200.tif`, nettes, environ 9 zones par coquillage (5 au minimum), un seul coquillage par dossier. Notre validation montre que le x500 et le x1500 n'améliorent pas l'identification ; ils ne servent qu'au modèle 3 grossissements. Pas de recadrage : le modèle ignore lui-même les inscriptions dans les coins |
| Paramètres | `lireParams()` | Voir la section « Paramètres » : seuil par défaut à 50 %, et « S'arrêter au rang supérieur sûr » par défaut |

Le serveur Python peut aussi servir `index.html` lui-même, à l'adresse `/`. La page et l'API partagent alors la même adresse, ce qui évite les problèmes d'autorisation du navigateur entre deux adresses différentes.

## Temps de calcul, erreurs et limites

Un coquillage prend environ 10 secondes en x200 seul (9 images) et 30 secondes avec 3 grossissements (27 images) sur un ordinateur portable sans carte graphique. La page doit donc afficher un état « en cours », ce que fait déjà son statut animé.

| Situation | Ce qui se passe | Message conseillé |
| --- | --- | --- |
| Démarrage du serveur | Chargement de DINOv2 et du modèle, une seule fois (environ 5 s, plus le téléchargement de 90 Mo la toute première fois) | « Chargement du modèle… » |
| Calcul | Environ 1 s par image | « Analyse de N image(s), environ N secondes… » |
| Aucune image utilisable | `identifier` lève une `ValueError`, la route répond 400 avec `erreur` | Afficher le texte de l'erreur : il dit quels noms de fichier sont attendus |
| Images ignorées | Liste `images_ignorees` dans la réponse | « 3 fichiers ignorés (format, nom sans grossissement ou grossissement non utilisé par ce modèle) » |
| Arrêt à un rang | Les rangs du dessous sont incertains ou `null` | « Le modèle reconnaît un Bivalve, mais ne va pas plus loin avec assez de certitude. » C'est une réponse normale, pas une panne |
| TIFF illisible | Erreur de lecture de Pillow, renvoyée en erreur 500 | « Une image n'a pas pu être lue. » |

Limites à connaître pour les textes de la page et pour le jury :

- **Les données d'entraînement sont peu nombreuses** : 28 coquillages en micro. Quatre familles n'ont qu'un seul individu. Face à une famille jamais vue, le modèle doit s'abstenir plutôt que de se tromper.
- **La certitude n'est pas une garantie.** En validation (x200 seul, seuil de 50 %), le modèle répond pour l'ordre chez 21 coquillages sur 25 et se trompe une fois ; quand il donne une famille (14), un genre (10) ou une espèce (6), il a toujours raison. Les erreurs connues viennent du lot 20, photographié lors d'une séance à part (par exemple un *Calliostoma* rangé chez les ormeaux).
- **L'espèce** n'est vraiment distinguée que pour les deux *Pinctada* (*maxima* et *margaritifera*). Chacune vient d'un seul lot du musée : le modèle distingue peut-être les lots autant que les espèces.
- **Les images doivent ressembler à celles d'entraînement** : même microscope, grossissements du modèle choisi, images nettes. Une autre séance de prise de vue fait un peu baisser les résultats (16 coquillages sur 18 restent bien classés dans notre test de robustesse).
- **Énergie** : pour afficher la consommation comme le prévoit `src/inference.py`, on peut entourer l'appel à `identifier` d'un `EmissionsTracker` de codecarbon.
