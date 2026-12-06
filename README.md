# Iris : reconnaître l'origine d'un coquillage par sa nacre

*Les codeurs du dimanche (Enzo, Romane, Mariam), Data Challenge IA Pau 2026, sujet 3 : la nacre*

## Lancer le projet

Il faut seulement **Docker** (Docker Desktop sous Windows et macOS, Docker Engine sous Linux). Tout tourne sur le processeur, sans carte graphique et sans internet une fois l'image construite.

```bash
git clone https://github.com/EnzoHAR/Les-codeurs-du-dimanche.git
cd Les-codeurs-du-dimanche
docker build --target final -t iris .
docker run --rm -p 5000:5000 iris
```

Puis ouvrir **http://localhost:5000** dans un navigateur : c'est l'interface Iris.

- Avec le jeu de test du jury (facultatif) : `docker run --rm -p 5000:5000 -v /chemin/vers/dataset_jury:/workspace/data/raw/dataset_jury:ro iris`
- Avec l'environnement de développement (dépôt monté dans le conteneur) : `docker compose run --rm -p 5000:5000 dev python scripts/serveur_interface.py --host 0.0.0.0`

Plus de détails dans [Lancer Iris avec Docker](#5-lancer-iris-avec-docker).

---

Ce dépôt contient notre réponse au sujet « nacre » : **identifier l'origine taxonomique d'un coquillage (classe, ordre, famille, genre, espèce) à partir d'images non invasives de sa nacre**, prises au microscope (micro) et en réflectance (macro).

Il contient trois choses :

- **nos analyses**, organisées comme des réponses aux six questions du sujet (dossier `reports/`) ;
- **un modèle** volontairement simple et sobre, qui sait aussi dire « je ne sais pas » ;
- **Iris**, une interface web locale qui permet à un agent de musée de déposer les images d'un coquillage et de lire la réponse du modèle.

---

## Sommaire

1. [Le sujet et notre démarche](#1-le-sujet-et-notre-démarche)
2. [Ce que nous avons appris des données](#2-ce-que-nous-avons-appris-des-données)
3. [Nos réponses aux six questions du sujet](#3-nos-réponses-aux-six-questions-du-sujet)
4. [Le modèle](#4-le-modèle)
5. [Lancer Iris avec Docker](#5-lancer-iris-avec-docker)
6. [L'interface Iris](#6-linterface-iris)
7. [Prédire en ligne de commande](#7-prédire-en-ligne-de-commande)
8. [Sobriété : ce que consomme la solution](#8-sobriété--ce-que-consomme-la-solution)
9. [Limites](#9-limites)
10. [Organisation du dépôt](#10-organisation-du-dépôt)
11. [Pour l'équipe de développement](#11-pour-léquipe-de-développement)

---

## 1. Le sujet et notre démarche

Un musée possède des pièces de nacre dont il ne connaît pas toujours l'origine. Les porteurs du sujet nous ont fourni 1 394 photos de 28 coquillages : 981 images au microscope (3 grossissements : x200, x500, x1500) et 413 photos en réflectance (10 angles d'éclairage, plusieurs expositions par angle). Les étiquettes vont de la classe à l'espèce, avec beaucoup de « Inconnu » aux rangs les plus fins.

Le besoin réel n'est pas d'avoir le plus gros modèle possible, mais de **donner au musée une réponse fiable, et de dire quand on ne sait pas**. Avec 28 coquillages, dont plusieurs familles représentées par un seul individu, un grand réseau entraîné de bout en bout apprendrait surtout les individus. Nous avons donc fait trois choix qui guident tout le projet :

- **Valider par individu** : chaque coquillage est mis de côté à tour de rôle (jamais une image du même coquillage à l'entraînement et au test). C'est la seule façon honnête de mesurer ce que le modèle ferait sur un nouveau coquillage.
- **Réutiliser plutôt qu'entraîner** : un réseau pré-entraîné (DINOv2), gelé, décrit les images ; seul un classifieur très simple est appris sur nos données.
- **S'abstenir plutôt que se tromper** : le modèle descend l'arbre taxonomique rang par rang et s'arrête dès que sa certitude est trop faible. « Inconnu » n'est pas une classe à apprendre : c'est le rang où le modèle s'arrête.

Nous avons aussi cherché à **réduire l'acquisition** elle-même (moins de photos, moins de stockage), car c'est là que se trouve le vrai coût pour un musée.

---

## 2. Ce que nous avons appris des données

Avant de construire un modèle, nous avons regardé le CSV puis les images. Les points qui ont changé nos choix :

- **Le lot est confondu avec la taxonomie.** Sauf le lot 20, chaque lot ne contient qu'une seule famille. Un modèle peut donc « tricher » en reconnaissant le lot. Le lot n'est jamais utilisé comme variable.
- **Les réglages de l'appareil trahissent l'individu en macro** (ouverture et vitesse propres à chaque coquillage). Ils ne sont jamais utilisés comme variables.
- **Le microscope incruste la date, l'objectif et une barre d'échelle dans les coins des images.** Le modèle ne regarde que le centre de l'image (1 024 x 1 024 pixels).
- **Le jour de prise de vue change un peu les images** (lumière, teinte, netteté). Le lot 20 a été photographié en une seule séance, 8 mois après les autres, et ses images sont les moins nettes. Nous avons construit un test « un autre jour » qui reproduit ces écarts.
- **La macro ne couvre que 5 coquillages**, tous du lot 20, chacun d'une famille différente.
- **Plusieurs incohérences** dans le jeu de données (voir la question 5).

Détails : [`reports/rapport_decouverte_dataset_v3.md`](reports/rapport_decouverte_dataset_v3.md) (le CSV) et [`reports/rapport_decouverte_images.md`](reports/rapport_decouverte_images.md) (les images).

---

## 3. Nos réponses aux six questions du sujet

Le rapport complet, avec les tableaux et les figures, est [`reports/reponses_questions_sujet.md`](reports/reponses_questions_sujet.md).

### Question 1 : microscopie ou réflectance ?

**La microscopie est indispensable ; la réflectance ne la remplace pas.**

- En micro, le modèle trouve la classe de 28 coquillages sur 28.
- En macro, seul l'ormeau (*Haliotis*) s'irise nettement. À environ 40 µm par pixel, la macro ne distingue pas la nacre des Trochida d'une coquille sans nacre.
- Notre modèle micro appliqué à des vignettes macro tombe au niveau du hasard (classe juste pour 3 coquillages sur 5) et devient sûr de lui quand il se trompe.
- La réflectance décrit bien l'**aspect** de la nacre (son irisation). Pour savoir si elle peut compléter la micro, il faudrait plusieurs coquillages par famille photographiés dans les deux modes.

### Question 2 : quels grossissements sont les plus pertinents ?

**Le x200 seul suffit, et fait au moins aussi bien que les trois grossissements réunis.**

| Grossissements | Ordre : répond / juste | Famille : répond / juste | Genre : répond / juste | Espèce : répond / juste |
|---|---|---|---|---|
| **x200 seul** | **21/25, 20 justes** | **14/20, 14 justes** | **10/13, 10 justes** | **6/7, 6 justes** |
| x500 seul | 20/25, 19 justes | 13/20, 13 justes | 9/13, 9 justes | 4/7, 4 justes |
| x1500 seul | 17/25, 15 justes | 12/20, 11 justes | 8/13, 8 justes | 4/7, 2 justes |
| les 3 ensemble | 19/25, 17 justes | 13/20, 12 justes | 9/13, 9 justes | 5/7, 5 justes |

*Validation en laissant chaque coquillage de côté, seuil de certitude 0,5. « Répond » compte les coquillages dont la catégorie a déjà été vue à l'entraînement.*

- À nombre de photos égal, les photos x200 sont les plus informatives ; environ 5 photos x200 par coquillage suffisent.
- Les grossissements se trompent sur les mêmes coquillages : ils ne sont pas complémentaires.
- Le x200 ne gagne pas en reconnaissant la séance de prise de vue, mais la coquille.
- Pour le musée : **trois fois moins de photos au microscope**. C'est pourquoi **notre modèle recommandé n'utilise que le x200**.

### Question 3 : quelles images de réflectance garder ?

**5 angles entre 20° et 60°, avec 3 expositions par angle**, fusionnées en une image par angle (HDR).

- Les angles de 30° à 60° portent environ 70 % de l'irisation de l'ormeau, et c'est là que les coquillages se distinguent le plus.
- Une seule exposition par angle ne suffit pas ; trois donnent une couleur indiscernable à l'œil de la référence (écart ΔE de 1,1).
- Cela fait **15 photos par coquillage au lieu de 83 en moyenne**, et une séance d'environ 4 minutes au lieu de 19.
- Six photos de lot20_ind3 étaient corrompues et doivent être écartées ou remplacées.

### Question 4 : jusqu'à quel niveau taxonomique peut-on aller ?

**De la classe à l'espèce, avec abstention.** Avec le modèle x200 (tableau de la question 2) :

- la **classe** est toujours juste (28/28) ;
- quand le modèle répond, il a presque toujours raison : 20 ordres justes sur 21, toutes les familles, tous les genres et toutes les espèces données sont justes ;
- face à une catégorie **jamais vue** à l'entraînement, il s'arrête le plus souvent au rang du dessus au lieu d'inventer une réponse.

Le niveau atteignable dépend surtout du nombre de coquillages par catégorie : les familles à un seul individu restent les plus fragiles, et l'espèce n'est vraiment distinguée que chez les *Pinctada*.

### Question 5 : quelles incohérences dans les données ?

- Le dictionnaire des données est faux sur les sous-dossiers micro (c'est l'individu, pas la zone) et annonce 6 individus macro alors que le jeu d'entraînement en a 5.
- L'espèce *margaritifera* existe dans deux genres (*Pinctada* et *Margaritifera*) : l'espèce doit toujours être lue avec son genre.
- La famille « Inconnu » apparaît dans deux ordres différents.
- lot20_ind3 est à la fois dans le jeu d'entraînement (macro) et dans le jeu du jury (micro).
- Le lot est confondu avec la famille, et le lot 20 a été photographié 8 mois plus tard.
- Les réglages macro sont propres à chaque individu.

### Question 6 : comment faire avec si peu de données ?

- **Un réseau pré-entraîné gelé et un classifieur simple** : rien de lourd à apprendre, donc peu de risque d'apprendre les individus.
- **Une validation par individu** et un **test de robustesse « un autre jour »** : DINOv2 garde la bonne famille pour 16 coquillages sur 18 quand on simule une autre séance, contre 11 sur 18 pour des modèles simples à base de couleur ou de texture.
- **L'abstention**, qui transforme le manque de données en réponse partielle plutôt qu'en erreur.
- Ce que nous n'avons pas fait : une approche non supervisée (regrouper les coquillages sans étiquette). Nous n'avons qu'une carte t-SNE, qui montre que DINOv2 regroupe surtout les images par famille.

---

## 4. Le modèle

### Comment il fonctionne

```
images micro x200 d'un coquillage
        │  centre de l'image (1 024 px), réduit à 448 px
        ▼
DINOv2 ViT-S/14 (gelé, pré-entraîné par Meta)  →  une empreinte de 768 nombres par image
        ▼
une régression logistique par rang (classe, ordre, famille, genre, espèce)
        ▼
moyenne des probabilités de toutes les images du coquillage (vote)
        ▼
descente dans l'arbre : classe → ordre (parmi ceux de cette classe) → … → espèce
on s'arrête dès que la certitude passe sous 0,5  →  « je ne sais pas » pour ce rang et ceux du dessous
```

- **DINOv2** (`vit_small_patch14_reg4_dinov2.lvd142m`, environ 22 millions de paramètres, licence Apache 2.0) n'est jamais ré-entraîné : il sert d'« œil » qui décrit la texture de la nacre.
- **Les régressions logistiques** sont entraînées avec des poids équilibrés entre catégories. Elles prennent quelques secondes à entraîner.
- **L'arbre taxonomique** est celui de l'équipe (`SCHEMA_CHILDREN` dans `scripts/conditional_parent_descent.py`) : le genre proposé appartient toujours à la famille proposée, et ainsi de suite.
- **Le seuil de 0,5** a été choisi en validation puis figé : entre 0,4 et 0,7, le modèle s'abstient aussi bien face aux catégories jamais vues ; plus haut, il se tait sur des coquillages qu'il aurait bien classés.

### Deux modèles

| Modèle | Fichier | Images lues | Usage |
|---|---|---|---|
| **x200 seul** (recommandé, par défaut) | `models/taxonomie_dinov2.joblib` (≈ 1 Mo) | `…_200x200.tif` | 5 classifieurs, un par rang |
| 3 grossissements | `models/taxonomie_dinov2_3grossissements.joblib` (≈ 2,7 Mo) | `…_200x200.tif`, `…_200x500.tif`, `…_200x1500.tif` | 15 classifieurs, un par rang et par grossissement ; notre premier modèle, gardé pour comparer |

Les deux modèles donnent les mêmes réponses sur le jeu du jury. En validation, quand leurs réponses diffèrent, le x200 seul n'est jamais moins bon : soit il répond juste là où l'autre hésitait, soit il s'abstient là où l'autre se trompait.

### Ce qu'il sait répondre

| Rang | Catégories |
|---|---|
| Classe | Bivalve, Gasteropode |
| Ordre | Lepetellida, Ostreida, Pectinida, Pteriida, Trochida, Unionoida, Veneroida |
| Famille | Anomiidae, Calliostomatidae, Haliotidae, Margaritiferidae, Pteriidae, Trochidae, Veneridae |
| Genre | Anomia, Calliostoma, Haliotis, Margaritifera, Pinctada, Trochus |
| Espèce | *Haliotis tuberculata*, *Margaritifera margaritifera*, *Pinctada margaritifera*, *Pinctada maxima*, *Trochus niloticus* |

---

## 5. Lancer Iris avec Docker

Il faut seulement **Docker** (Docker Desktop sous Windows et macOS, Docker Engine sous Linux) et **le dossier de ce dépôt**. Les poids de DINOv2 sont intégrés à l'image Docker pendant sa construction : ensuite, plus rien n'est téléchargé et l'interface fonctionne hors ligne.

### Lancement

Depuis la racine du dépôt :

```bash
docker compose run --rm -p 5000:5000 dev python scripts/serveur_interface.py --host 0.0.0.0
```

Puis ouvrir **http://localhost:5000** dans un navigateur. Le terminal affiche « Modèle(s) chargé(s) : x200, 3gross » puis « Interface disponible sur http://localhost:5000 ». `Ctrl + C` arrête le serveur.

- La **première fois**, Docker construit l'image (≈ 2 Go, PyTorch en version processeur et DINOv2 inclus) : compter 5 à 15 minutes selon la connexion. Les fois suivantes, le lancement prend quelques secondes.
- Si le port 5000 est déjà pris, remplacer `-p 5000:5000` par `-p 5001:5000` et ouvrir http://localhost:5001.
- `docker compose` démarre aussi le petit service de stockage de l'équipe (`s3`) ; il n'est pas utilisé par Iris.

### Avec le jeu de test du jury

La page « Jeu de test jury » lit les dossiers `dataset_jury/micro/<individu>/`. Il suffit de monter le dossier `dataset_jury` de l'archive du challenge, en lecture seule, à l'endroit où Iris l'attend :

```bash
docker compose run --rm -p 5000:5000 \
  -v /chemin/vers/DataChallenge_Nacre/dataset_jury:/workspace/data/raw/dataset_jury:ro \
  dev python scripts/serveur_interface.py --host 0.0.0.0
```

Si le dossier est déjà copié dans `data/raw/dataset_jury/` du dépôt, la première commande suffit.

### Image autonome (sans le reste du dépôt)

L'étape `final` du Dockerfile produit une image qui ne contient que le code, l'interface, les modèles et les poids de DINOv2, sans outils de développement ni données, et qui interdit tout accès à internet pour les modèles (`HF_HUB_OFFLINE=1`). Elle lance Iris directement :

```bash
docker build --target final -t les-codeurs-du-dimanche/iris:1.0 .
docker run --rm -p 5000:5000 les-codeurs-du-dimanche/iris:1.0
```

Puis http://localhost:5000. Pour la page « Jeu de test jury », ajouter le dossier du jury en lecture seule :

```bash
docker run --rm -p 5000:5000 \
  -v /chemin/vers/dataset_jury:/workspace/data/raw/dataset_jury:ro \
  les-codeurs-du-dimanche/iris:1.0
```

L'image peut aussi être transportée sans internet : `docker save les-codeurs-du-dimanche/iris:1.0 | gzip > iris.tar.gz`, puis `docker load < iris.tar.gz` sur l'autre machine.

---

## 6. L'interface Iris

Iris est une page web servie en local par un petit serveur Python (bibliothèque standard uniquement). Elle s'adresse à un agent de musée qui n'est pas spécialiste de l'apprentissage automatique : elle donne une réponse, sa certitude, et explique pourquoi elle se tait quand elle n'est pas sûre.

```
navigateur (app/index.html)
      │  envoi des images (multipart) ou nom d'un individu du jury
      ▼
scripts/serveur_interface.py   ←  sert la page et l'API, http://localhost:5000
      │
      ▼
scripts/pont_interface.py      ←  identifier(images, topk, modele) : charge DINOv2 et les deux modèles une seule fois
      │
      ▼
réponse JSON brute (sans seuil)  →  la page applique le seuil choisi et affiche le résultat
```

### Les pages

**Identifier.** On glisse le dossier d'un coquillage (ou on choisit des images). Iris compte les images utilisables par le modèle choisi, puis « Lancer l'identification » affiche un tableau : un rang par ligne, la catégorie proposée et sa certitude, et en option les autres catégories possibles. Les rangs sous le seuil sont affichés comme non déterminés. Les fichiers ignorés (mauvais format ou mauvais grossissement) sont signalés.

**Fonctionnement.** La méthode expliquée en quatre étapes (images micro, empreinte DINOv2, petits classifieurs, vote puis descente dans l'arbre), avec un curseur pour voir où Iris s'arrête selon le seuil, la liste de ce qu'elle sait reconnaître et ses limites.

**Guide de prise de vue.** Les étapes d'utilisation et les bonnes pratiques pour photographier la nacre.

**Jeu de test jury.** Iris liste les individus présents dans `data/raw/dataset_jury/micro/`. On en choisit un, Iris analyse toutes ses images micro et donne sa prédiction, avec les mêmes réglages que la page Identifier. Les images macro ne sont pas utilisées (il n'existe pas de modèle macro).

**Paramètres du modèle.** Les réglages s'appliquent tout de suite aux pages Identifier et Jeu de test jury, et peuvent être enregistrés dans le navigateur.

| Réglage | Choix | Valeur par défaut |
|---|---|---|
| Modèle utilisé | x200 seul, ou 3 grossissements | **x200 seul** (recommandé) |
| Seuil de certitude | de 0 à 100 % ; un seuil par rang est possible mais non testé | **50 %** (valeur validée) |
| Sous le seuil | s'arrêter au dernier rang sûr, afficher « Incertain », ou afficher quand même la prédiction marquée « incertain » | **s'arrêter au dernier rang sûr** (comportement validé) |
| Propositions par rang | de 1 à 5 | 3 |

Trois choix font partie du modèle validé et ne se règlent pas : **images micro uniquement**, **moyenne des probabilités** de toutes les images, **cohérence hiérarchique toujours imposée**. Avec un seuil de 50 % et « s'arrêter au dernier rang sûr », Iris donne exactement les réponses du modèle validé.

### Ce qu'Iris attend

| Contrainte | Valeur attendue |
|---|---|
| Type | Images **micro** (nacre au microscope) d'**un seul** coquillage à la fois |
| Format | `.tif` ou `.tiff`, RGB 8 bits, 2 048 x 1 536 pixels comme les images du challenge |
| Nom du fichier | se termine par le grossissement, par exemple `lot09_ind1_3_200x200.tif` |
| Modèle x200 | images `…_200x200.tif`, environ 9 par coquillage (5 au minimum) ; les x500 et x1500 sont ignorées |
| Modèle 3 grossissements | images `…_200x200.tif`, `…_200x500.tif`, `…_200x1500.tif` ; les grossissements absents sont simplement ignorés |
| Recadrage | aucun : envoyer l'image d'origine, Iris garde elle-même le centre |

### Ce qu'Iris renvoie

Pour chaque rang : la catégorie la plus probable **parmi les enfants du rang du dessus**, sa certitude entre 0 et 1, et les autres catégories possibles. Exemple de réponse de l'API pour un ormeau :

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

- La certitude `p` compare la catégorie à **toutes** celles du même rang : elle peut monter ou descendre d'un rang à l'autre.
- `null` à un rang veut dire que l'arbre ne connaît aucune catégorie sous le rang du dessus (par exemple le genre des Veneridae) : Iris l'affiche comme « non renseigné », pas comme une erreur.
- Le calcul prend environ 1 seconde par image sur un ordinateur portable sans carte graphique (environ 10 secondes pour un coquillage en x200).

### Les adresses du serveur

| Adresse | Rôle |
|---|---|
| `GET /` | la page Iris |
| `GET /api/modeles` | les modèles disponibles et les grossissements lus par chacun |
| `POST /api/predire` | images d'un coquillage (`multipart/form-data`) + champs `topk` et `modele` |
| `GET /api/jury` | les individus trouvés dans `data/raw/dataset_jury/` |
| `POST /api/jury/predire` | `{"individu": "lot06_ind1", "topk": 3, "modele": "x200"}` |

Le détail du branchement entre le modèle et la page est dans [`reports/pont_modele_interface.md`](reports/pont_modele_interface.md).

---

## 7. Prédire en ligne de commande

Le même modèle s'utilise sans l'interface, par exemple pour traiter tout un jeu d'un coup. Les réponses sont écrites dans un CSV (une ligne par coquillage, une réponse et une certitude par rang).

```bash
# un jeu décrit par un CSV au format du challenge (ex. le jeu du jury, monté en /jury)
docker compose run --rm -v /chemin/vers/dataset_jury:/jury:ro dev \
  python scripts/predire_taxonomie.py predire --csv /jury/dataset_nacre_test.csv --racine /jury \
  --sortie data/processed/predictions_jury.csv

# un dossier d'images (un sous-dossier par coquillage)
docker compose run --rm dev python scripts/predire_taxonomie.py predire --dossier data/raw/micro/lot03_ind1
```

- `--modele models/taxonomie_dinov2_3grossissements.joblib` pour le modèle à 3 grossissements.
- `--evaluer` compare aux vraies étiquettes si le CSV les contient.
- Réentraîner (`python scripts/predire_taxonomie.py entrainer`) n'est utile que si les données d'entraînement changent ; il faut alors le jeu d'entraînement du challenge, qui n'est pas dans ce dépôt.

---

## 8. Sobriété : ce que consomme la solution

Mesuré avec `scripts/mesure_energie.py` sur un ordinateur portable, sans carte graphique (durées mesurées, énergie estimée par CodeCarbon). Détails : [`reports/consommation_cycle_de_vie.md`](reports/consommation_cycle_de_vie.md).

| | Durée | Énergie |
|---|---|---|
| Une image | ≈ 1 s | ≈ 44 J |
| Un coquillage, x200 seul (9 images) | ≈ 10 s | ≈ 0,13 Wh |
| Un coquillage, 3 grossissements (27 images) | ≈ 27 s | ≈ 0,33 Wh |
| Entraînement final (une fois) | ≈ 17 min | ≈ 12 Wh (0,35 g CO2e) |
| 500 coquillages par an, x200 seul | ≈ 1,4 h | ≈ 66 Wh |

**Pour se représenter une identification** (modèle x200, ≈ 0,16 Wh avec la mémoire) : c'est une ampoule LED de 10 W allumée une minute, environ 1 % d'une recharge de smartphone (10 à 17 Wh), un centième d'un expresso (≈ 1 450 W pendant quelques dizaines de secondes), et un cycle éco de lave-vaisselle (1,16 kWh en moyenne selon l'ADEME) suffirait pour plus de 7 000 coquillages. Ces comparaisons figurent aussi dans la page « Fonctionnement » d'Iris.

- **L'électricité du modèle est négligeable** : le pré-entraînement de DINOv2 (fait une fois par Meta) représente près d'un million de fois notre entraînement, et la fabrication d'un seul portable pèse bien plus que des années de prédictions.
- **Les vrais leviers** sont ailleurs : ne pas acheter de matériel (tout tourne sur un portable existant, hors ligne), et **réduire les photos**. Garder le x200 en micro et 5 angles avec 3 expositions en macro divise par 4 le volume de données (28,6 Go à 6,9 Go) et par 5 le temps de prise de vue macro.
- Pendant le projet, nous avons calculé une seule fois les empreintes DINOv2 et les avons gardées en cache (≈ 1,5 Mo au lieu de 28,6 Go d'images) : chaque nouvelle analyse relit ce cache au lieu des images.

---

## 9. Limites

- **Peu d'exemples** : 28 coquillages, et quatre familles n'en ont qu'un. Les chiffres donnent une tendance ; un coquillage de plus ou de moins change un résultat de 4 à 5 points.
- **La certitude n'est pas une garantie** : en validation, l'erreur la plus grave est un *Calliostoma* du lot 20 (séance à part, images floues) classé Haliotidae avec 95 % de certitude.
- **L'espèce** n'est vraiment distinguée que pour *Pinctada maxima* et *P. margaritifera* ; chacune vient d'un seul lot du musée, le modèle reconnaît peut-être le lot autant que l'espèce.
- **Les images doivent être comparables** à celles du challenge : même microscope, mêmes grossissements, images nettes.
- **Pas de modèle macro** : 5 coquillages seulement ont des images macro.
- **Images hors sujet** : le modèle répond toujours parmi les catégories qu'il connaît. Une image qui n'est pas de la nacre (par exemple une photo de voiture nommée `…_200x200.tif`) peut recevoir une prédiction avec une forte certitude. Un garde-fou compare chaque image aux images d'entraînement (`scripts/reference_hors_domaine.py`, `models/reference_hors_domaine.npz`) et écarte celles qui en sont trop éloignées, mais son seuil n'a été calibré que sur de la nacre : il ne garantit pas de rejeter toute image hors sujet. La certitude affichée ne vaut que pour des images micro de nacre prises comme celles du challenge.

---

## 10. Organisation du dépôt

```
Les-codeurs-du-dimanche/
├── app/index.html              # l'interface Iris (page unique)
├── scripts/
│   ├── serveur_interface.py    # serveur local de l'interface (http://localhost:5000)
│   ├── pont_interface.py       # identifier() : le lien entre la page et le modèle
│   ├── predire_taxonomie.py    # entraîner / prédire en ligne de commande
│   ├── modele_taxonomie_dinov2.py, modele_taxonomie_schema.py, conditional_parent_descent.py
│   │                           # le modèle : empreintes DINOv2, classifieurs, arbre et abstention
│   ├── q2_grossissements.py, q3_reflectance.py, decouverte_*.py, test_robustesse.py, …
│   │                           # les analyses derrière chaque réponse
│   └── mesure_energie.py       # mesure de la consommation
├── models/                     # les deux modèles entraînés (.joblib)
├── reports/                    # nos rapports (réponses aux questions, données, images, énergie)
├── figures/                    # figures des rapports
├── Dockerfile                  # base / dev / final (l'image autonome)
├── docker-compose.yml          # lancement en une commande
└── INSTALL.md                  # installation pas à pas de l'environnement de développement
```

Les données du challenge ne sont pas dans le dépôt (règlement : usage réservé au challenge).

---

## 11. Pour l'équipe de développement

L'environnement de travail de l'équipe (VS Code et Dev Containers, JupyterLab, bucket SeaweedFS local, option GPU) est décrit pas à pas dans **[INSTALL.md](INSTALL.md)**. En bref : `cp .env.example .env`, puis « Dev Containers: Reopen in Container » dans VS Code, ou `docker compose up -d --build` en ligne de commande. Toutes les librairies sont figées dans `requirements*.txt` et sous licence OSI.

<details>
<summary>Notes de l'équipe : usage quotidien, bucket, GPU, partage de l'image, dépannage</summary>

### Au quotidien

- **Coder** : dans VS Code, ouvert « in Container ». Terminal, `Run`, debug et notebooks tournent dans le conteneur ; les fichiers restent sur le disque (le dossier est monté).
- **Vérifier l'environnement** : `docker compose exec dev python scripts/check_env.py`, et un shell avec `docker compose exec dev bash`.
- **Notebooks** : kernel *Python (Les codeurs du dimanche)*, ou JupyterLab dans le navigateur : `docker compose exec dev jupyter lab --ip=0.0.0.0 --no-browser --ServerApp.token=` puis http://localhost:8889 (port `JUPYTER_PORT` de `.env`).
- **Code réutilisable** : dans `src/iapau/`, importé avec `from iapau... import ...`.
- **Ajouter une librairie** : l'ajouter **avec sa version** dans `requirements.txt`, vérifier que sa licence est OSI, puis *Dev Containers: Rebuild Container* et prévenir l'équipe.

### Le bucket (SeaweedFS, compatible S3)

```python
from iapau.storage import upload, download, list_files, read_csv

upload("data/raw/fichier.csv")          # -> s3://iapau-data/raw/fichier.csv
list_files("raw/")
df = read_csv("raw/fichier.csv")
download("raw/fichier.csv")             # -> data/raw/fichier.csv
```

Le contenu est gardé dans le volume Docker `les-codeurs-du-dimanche_s3-data` (`docker compose down -v` l'efface). Pour partager le bucket d'un coéquipier sur le même Wi-Fi : `S3_ENDPOINT_URL=http://192.168.x.y:8333` dans `.env`, et changer le mot de passe dans `seaweedfs/s3.json` **et** `.env`. Les données du challenge ne doivent jamais aller sur un bucket public ni dans git.

### GPU NVIDIA (optionnel)

Par défaut tout est en CPU. Avec un GPU NVIDIA et le NVIDIA Container Toolkit :

```bash
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up -d --build
```

Pour VS Code, ajouter `"../docker-compose.gpu.yml"` dans `dockerComposeFile` de `.devcontainer/devcontainer.json` (sur cette machine seulement).

### Partager l'image

1. **Chacun build depuis le dépôt** (versions figées, même environnement pour tous).
2. **Registry GitHub (ghcr.io), privé** : `IMAGE_NAME=ghcr.io/<compte-github>/les-codeurs-du-dimanche-dev` dans `.env`, `docker login ghcr.io`, puis `docker compose build dev && docker compose push dev` ; les autres font `docker compose pull dev`.
3. **Fichier** : `docker save les-codeurs-du-dimanche/dev:latest | gzip > lcdd-dev.tar.gz`, puis `docker load < lcdd-dev.tar.gz`.

### Dépannage

| Problème | Solution |
|---|---|
| `Bucket S3 : ÉCHEC ... InvalidAccessKeyId` | Les identifiants de `.env` et `seaweedfs/s3.json` doivent être identiques, puis `docker compose up -d`. |
| `port is already allocated` | Changer `JUPYTER_PORT` ou `S3_PORT` dans `.env`, ou le port de gauche de `-p 5000:5000` pour Iris. |
| Tout recommencer de zéro | [INSTALL.md › Tout supprimer et recommencer](INSTALL.md#tout-supprimer-et-recommencer). |
| Fichiers créés appartenant à `root` (Linux) | L'image utilise l'UID 1000 ; sinon ajouter `USER_UID: <votre uid>` dans `build.args`. |
| Le DataLoader plante avec `num_workers > 0` | Augmenter `shm_size` dans `docker-compose.yml`. |

</details>
