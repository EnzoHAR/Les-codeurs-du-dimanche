# Réponses aux questions du sujet – Nacre

*Les codeurs du dimanche – Data Challenge IA Pau 2026 – samedi 5 décembre*

## Mise en contexte :

Le sujet pose six questions pour nous guider (diapositive 13), et la note dépend en partie de la façon dont nous y répondons. Depuis jeudi, nous avons surtout construit un modèle. Nous avons donc fait le point : pour chaque question, qu'avons-nous déjà montré, avec quelle preuve, et que reste-t-il à faire ?

## Où en sommes-nous sur les six questions ?

| Question | Ce que nous avons déjà | Preuve | Ce qui manque |
|---|---|---|---|
| **1. Micro ou réflectance ?** | La macro ne couvre que 5 individus du lot 20, un par famille : elle ne peut pas apprendre une famille. La micro couvre les 28 individus. Avec un masque du coquillage, seul l'ormeau (lot20_ind5) s'irise nettement (irisation médiane 3,3 et 39 % de pixels irisés, contre 0,4 à 0,8 pour les quatre autres). À environ 40 µm par pixel, la macro ne voit pas la nacre en général et ne corrige pas l'erreur de la micro sur le lot 20. Le modèle micro figé appliqué à des vignettes macro ne marche pas (classe 3/5, le niveau du hasard ; 2/5 à 4/5 selon la variante), avec un biais (gastéropodes vers Haliotidae, bivalves vers Margaritiferidae) et des erreurs sûres d'elles (Anomia donnée *Margaritifera margaritifera* à 0,95, alors qu'en micro le modèle s'abstient). Seul l'ormeau est reconnu dans les 12 variantes : les deux acquisitions ne sont pas interchangeables. | `rapport_decouverte_dataset_v3.md` (6e piste), `decouverte_macro.py`, `macro_vers_micro.py` | **Réponse ci-dessous.** Sur 5 individus, la complémentarité ne peut pas être mesurée. |
| **2. Grossissements** | **Réponse ci-dessous.** | `scripts/q2_grossissements.py` | – |
| **3. Sélection en réflectance** | Fusion HDR des séries d'expositions (on garde les pixels ni brûlés ni bouchés), courbes selon l'angle. Chez l'ormeau, la brillance est multipliée par 10 entre 0° et 40-50° : ce sont les angles qui portent l'irisation. 6 photos de lot20_ind3 sont corrompues (Session_studio-204 à 209) et doivent être écartées. | `decouverte_macro.py`, `q3_reflectance.py` | **Réponse ci-dessous** : 5 angles (20-60°) et 3 expositions par angle, soit 15 photos par individu au lieu de 83 en moyenne. Les 6 fichiers corrompus ont été remplacés par des versions réparées. |
| **4. Niveau taxonomique** | Classe 28/28, ordre 17 justes sur 19 réponses, famille 12/13, genre 9/9, espèce 5/5, avec abstention. Catégories difficiles : celles à un seul individu, et le lot 20. | `nacre-modele-taxonomie`, `taxonomie_seuil.png` | Un tableau **par catégorie** (laquelle est confondue avec laquelle) pour la présentation. |
| **5. Incohérences** | Dictionnaire faux (sous-dossiers, 6 ou 5 individus macro), *margaritifera* dans deux genres, famille « Inconnu » dans deux ordres, lot20_ind3 dans le train et le jury, lot confondu avec la famille, réglages macro propres à chaque individu, lot 20 photographié 8 mois plus tard. | `rapport_decouverte_dataset_v3.md`, `rapport_decouverte_images.md` | Vérifier les **noms de la taxonomie** dans une référence (WoRMS) : certains noms d'ordres semblent anciens. Lister les individus où le modèle contredit l'étiquette avec assurance. |
| **6. Peu de données** | Réseau pré-entraîné gelé + modèle simple, validation par individu, abstention, test « autre jour ». | `rapport_decouverte_images.md` | **Le non supervisé n'a pas été testé** (seulement une carte t-SNE) : regrouper les individus sans étiquette et comparer aux familles, puis s'en servir pour les « Inconnu ». |

⇒ On remarque que les questions 2, 4 et 5 sont bien couvertes ou le sont maintenant, que les questions 1 et 3 ont une réponse limitée par la macro (5 individus, un seul vraiment irisé), et que la question 6 n'a qu'une demi-réponse : nous avons montré qu'un modèle simple sur un réseau pré-entraîné suffit, mais pas ce que donne une approche non supervisée.

## Question 1 : microscopie ou réflectance ?

Le sujet fournit deux types d'images : des photos au microscope (micro, 3 grossissements) et des photos en réflectance (macro, 10 angles d'éclairage). Nous nous sommes demandé laquelle permet de reconnaître l'origine de la nacre, et si la macro peut compléter la micro.

### Première observation

La macro ne couvre que 5 individus, tous du lot 20, et chacun d'une famille différente (Ostreida, Anomiidae, *Monodonta*, *Calliostoma*, *Haliotis*). La micro couvre les 28 individus. Avec un seul individu par famille, aucun modèle ne peut apprendre une famille à partir de la macro : il apprendrait l'individu.

### Analyse (réalisée avec Python)

### 1ère piste importante : Ce que la macro voit à l'œil nu

Nous avons fusionné chaque série d'expositions en une image par angle, puis mesuré sur le coquillage seulement (fond noir écarté) combien la couleur de chaque pixel change avec l'angle : c'est l'irisation.

| Individu | Nacre attendue | Irisation (90e centile) | Part du coquillage irisée |
|---|---|---|---|
| lot20_ind5 *Haliotis* | oui | **17,7** | **39 %** |
| lot20_ind3 *Monodonta* | oui | 2,7 | 5 % |
| lot20_ind2 *Anomia* | non | 2,3 | 1 % |
| lot20_ind1 Ostreida | non | 1,4 | 2 % |
| lot20_ind4 *Calliostoma* | oui | 1,1 | 0 % |

⇒ Résultats : seul l'ormeau s'irise nettement. À environ 40 µm par pixel, la macro ne distingue pas la nacre des Trochida d'une coquille sans nacre.

### 2ème piste importante : Le modèle micro reconnaît-il les coquillages sur la macro ?

Une photo macro en pleine résolution ferait environ 1,2 µm par pixel (estimation non confirmée), proche de nos images x200. Nous avons découpé des vignettes sur le coquillage, à chaque angle (3 tailles, 2 réglages de contraste, classifieurs x200 et x500, soit 12 variantes) et les avons données au modèle micro, ré-entraîné à chaque fois sans les images micro de l'individu testé. La variante principale a été fixée avant de voir les résultats.

⇒ Résultats :
- La classe est juste pour 3 individus sur 5 avec la variante principale, de 2 à 4 sur 5 selon la variante : c'est le niveau du hasard.
- Le modèle a des biais systématiques : gastéropodes vers Haliotidae, bivalves vers Margaritiferidae.
- Il devient sûr de lui quand il se trompe : *Anomia*, une famille jamais vue, est classée *Margaritifera margaritifera* à 0,95, alors qu'en micro le modèle s'abstient.
- Seul l'ormeau est reconnu dans les 12 variantes, ce qui est cohérent avec son aspect très particulier.

### 3ème piste importante : lot20_ind6 du jury

La micro s'arrête pour lui à « Gasteropode » (0,55). Sur la macro, le modèle propose *Haliotis* (0,59), et ses vignettes ressemblent surtout à celles de l'ormeau lot20_ind5 (plus proche voisine dans 53 à 80 % des cas selon la taille). Mais le modèle envoie aussi d'autres gastéropodes vers Haliotidae, et la ressemblance entre vignettes ne suit pas toujours la biologie (l'Ostreida ressemble surtout au *Calliostoma*).

⇒ On remarque que c'est une **piste à vérifier**, pas une prédiction. Notre réponse officielle reste celle de la micro.

### Notre réponse à la question 1

**Pour reconnaître l'origine de la nacre, la microscopie est indispensable** : elle donne la classe pour 28 individus sur 28, avec abstention quand le modèle hésite. La réflectance ne la remplace pas, même en pleine résolution : le modèle y tombe au niveau du hasard et devient dangereusement sûr de lui. La réflectance décrit en revanche l'aspect de la nacre (son irisation), et le fait très bien quand la nacre est très irisée, comme chez l'ormeau. Pour savoir si elle peut compléter la micro, il faudrait plusieurs individus par famille, photographiés à la fois en macro et en micro.

## Question 3 : quelles images de réflectance garder ?

Chaque individu macro a été photographié à 10 angles d'éclairage (0° à 90°), et à chaque angle 5 à 13 fois avec des vitesses différentes : 413 photos pour 5 coquillages. Nous nous sommes demandé lesquelles portent vraiment l'information.

### Analyse (réalisée avec Python)

Nous partons des images fusionnées par angle (une image HDR par angle, comparable d'un angle à l'autre) et ne mesurons que le coquillage.

### 1ère piste importante : Ce que porte chaque angle

![Réflectance](../figures/questions/q3_reflectance.png)

| Angle | 0° | 10° | 20° | 30° | 40° | 50° | 60° | 70° | 80° | 90° |
|---|---|---|---|---|---|---|---|---|---|---|
| Part de l'irisation de l'ormeau (%) | 4 | 4 | 7 | 12 | **22** | **23** | 11 | 8 | 5 | 5 |
| Écart de couleur entre individus (ΔE) | 8 | 5 | 7 | 12 | **16** | **16** | 12 | 9 | 6 | 7 |

⇒ Résultats : les angles **30° à 60° portent environ 70 % de l'irisation** de l'ormeau, et c'est aussi là que les cinq coquillages se distinguent le plus (écart deux fois plus grand qu'à 0° ou 90°). Aux angles extrêmes, ils se ressemblent tous.

### 2ème piste importante : Avec moins d'angles, retrouve-t-on la même chose ?

| Angles gardés | Irisation de l'ormeau | Ormeau / plus irisé des autres |
|---|---|---|
| les 10 (0-90°) | 17,7 | 6,6 |
| **20-60° (5 angles)** | **18,1** | **12,7** |
| 0-20-40-60-80° (5) | 16,5 | 6,3 |
| 0-30-60-90° (4) | 13,6 | 4,4 |
| 0-10-90° (3) | 4,8 | 1,2 |

⇒ Résultats : **5 angles entre 20° et 60° suffisent**, et font même mieux ressortir l'ormeau que les 10 angles. À l'inverse, sans les angles centraux (0-10-90°), l'irisation disparaît presque. Avec 20-60°, l'ordre des quatre autres coquillages change, mais leurs valeurs sont toutes faibles (0,4 à 1,4) et ces écarts restent du bruit.

### 3ème piste importante : Combien d'expositions par angle ?

Chaque angle a été photographié 5 à 13 fois (médiane 8) avec des vitesses différentes. Nous prenons comme référence la fusion de toutes les photos d'un angle, puis nous refaisons la fusion avec seulement 1, 2, 3 ou 5 photos : la mieux exposée pour 1 photo, sinon des vitesses régulièrement espacées dans la série (la plus courte, la plus longue et celles du milieu).

| Photos gardées par angle | Pixels du coquillage utilisables | Écart de luminance | Écart de couleur (ΔE) | Irisation de l'ormeau (réf. 17,7) |
|---|---|---|---|---|
| 1 | 98,4 % | 28 % | 3,7 | 10,3 |
| 2 | 99,2 % | 14 % | 2,0 | 19,6 |
| **3** | **99,2 %** | **7 %** | **1,1** | **18,3** |
| 5 | 99,2 % | 3 % | 0,4 | 18,1 |

⇒ Résultats :
- **Une seule photo ne suffit pas**, même bien exposée : la luminance s'écarte de 28 % de la référence et l'irisation de l'ormeau tombe de 17,7 à 10,3. Elle gonfle au contraire celle des coquillages sans nacre (lot20_ind1 : 2,3 au lieu de 1,4). Presque tous les pixels sont pourtant utilisables (98 %) : le problème n'est pas la saturation, mais la précision d'une seule photo 8 bits sur une brillance qui varie fortement.
- **3 photos par angle suffisent** : l'écart de couleur (1,1) est sous le seuil où l'œil voit une différence (environ 2,3), et l'irisation reste proche de la référence pour les cinq individus (ormeau 18,3 contre 17,7, soit 3 % ; les quatre autres à 0,07 près).
- 5 photos n'apportent qu'un gain de précision (écart de couleur 0,4) qui ne change aucune conclusion.

### Notre réponse à la question 3

Pour décrire l'aspect de la nacre en réflectance, il faut garder **5 angles entre 20° et 60°, avec 3 expositions par angle** (la plus courte, une moyenne et la plus longue), fusionnées en une image par angle. Cela fait **15 photos par individu au lieu de 83 en moyenne** (413 photos pour 5 individus), soit environ 5 fois moins de prises de vue et de stockage (un TIFF pèse environ 40 Mo), sans perdre l'irisation. Les fichiers corrompus doivent être écartés ou remplacés avant toute fusion. Ces chiffres portent sur 5 individus, dont un seul vraiment irisé : ils décrivent ce jeu de données, pas une règle générale.

## Question 2 : quels grossissements sont les plus pertinents ?

Notre modèle utilise les trois grossissements (x200, x500, x1500) de chaque zone. Nous nous sommes demandé si un seul suffisait. C'est une vraie question pour le musée : chaque photo au microscope prend du temps.

### Analyse (réalisée avec Python)

Nous n'avons pas touché au modèle figé. Nous avons repris exactement sa recette (DINOv2 gelé, un classifieur par grossissement, vote de toutes les images de l'individu, abstention sous 0,5) et nous avons seulement changé les images utilisées. Chaque individu est mis de côté à tour de rôle (28 individus). Les embeddings sont relus dans le cache : le calcul prend 30 secondes.

### 1ère piste importante : Les sept combinaisons

![Grossissements](../figures/questions/q2_grossissements.png)

| Grossissements | Ordre : répond / juste | Famille : répond / juste | Genre : répond / juste | Espèce : répond / juste |
|---|---|---|---|---|
| **x200 seul** | **21/25, 20 justes** | **14/20, 14 justes** | **10/13, 10 justes** | **6/7, 6 justes** |
| x500 seul | 20/25, 19 justes | 13/20, 13 justes | 9/13, 9 justes | 4/7, 4 justes |
| x1500 seul | 17/25, 15 justes | 12/20, 11 justes | 8/13, 8 justes | 4/7, 2 justes |
| x200 + x500 | 22/25, 21 justes | 15/20, 15 justes | 11/13, 11 justes | 5/7, 5 justes |
| les 3 (modèle figé) | 19/25, 17 justes | 13/20, 12 justes | 9/13, 9 justes | 5/7, 5 justes |

⇒ Résultats :
- **Le x200 seul fait au moins aussi bien que les trois ensemble**, à tous les niveaux, et il est le plus sûr de lui quand il a raison (probabilité moyenne de la bonne famille : 0,69 contre 0,64).
- **Le x1500 est le moins utile** : seul, c'est le seul qui se trompe sur la classe (26/28) et sur l'espèce. L'ajouter à un autre grossissement fait toujours baisser le résultat.
- La meilleure combinaison est x200 + x500, mais l'écart avec le x200 seul est d'un individu.
- L'abstention sur les catégories jamais vues ne change presque pas.

### 2ème piste importante : À nombre de photos égal

Avec trois grossissements, un individu a trois fois plus de photos. Pour comparer honnêtement, nous avons tiré au hasard *n* photos par individu (200 tirages), dans un seul grossissement ou dans les trois mélangés.

| Ordre, part des individus bien classés | 1 photo | 3 photos | 8 photos |
|---|---|---|---|
| x200 | **0,76** | **0,83** | **0,91** |
| x500 | 0,70 | 0,82 | 0,88 |
| x1500 | 0,59 | 0,73 | 0,79 |
| 3 mélangés | 0,68 | 0,79 | 0,85 |

⇒ Résultats : à nombre de photos égal, **les photos x200 sont les plus informatives**. Pour la famille, l'avantage du x200 est net jusqu'à 5 photos, puis les quatre courbes se rejoignent vers 0,82. Environ 5 photos x200 par coquillage suffisent à atteindre le niveau du modèle complet.

### 3ème piste importante : Les grossissements se trompent-ils sur les mêmes coquillages ?

Sur les 20 individus dont la famille est connue et déjà vue, 16 sont bien classés par les trois grossissements, aucun n'est raté par un seul, 2 sont ratés par deux (lot04_ind4, lot11_ind1, avec des confiances sous 0,45) et 2 par les trois (lot12_ind1, lot20_ind3).

⇒ On remarque que les grossissements ne sont **pas complémentaires** : quand l'un se trompe, les autres se trompent aussi. Les erreurs viennent du coquillage ou de la séance (le lot 20, photographié 8 mois plus tard), pas du choix du grossissement. Les combiner ne corrige donc rien.

### 4ème piste importante : Le x200 gagne-t-il grâce à la séance ?

Un grossissement pourrait « gagner » en reconnaissant le jour de prise de vue plutôt que la coquille. Pour chaque image, nous avons cherché l'image la plus proche (selon DINOv2) chez un autre individu.

| | Voisine de même famille | Voisine du même jour | Au hasard | Même jour mais autre famille |
|---|---|---|---|---|
| x200 | **0,49** | 0,27 | 0,08 | 0,15 |
| x500 | 0,44 | 0,25 | 0,08 | 0,22 |
| x1500 | 0,38 | 0,21 | 0,08 | 0,13 |

⇒ Résultats : les trois grossissements voient la séance à peu près autant (environ 3 fois le hasard). Le x200 ne la voit pas plus, mais ses voisines sont plus souvent de la même famille. Son avantage vient donc de la coquille.

### 5ème piste importante : Si on ne donne au modèle que des images x200, prédit-il la même chose ?

Une recommandation d'acquisition n'a de sens que si le modèle, à qui l'on ne donne plus que des photos x200, répond comme avec les trois grossissements. Nous l'avons vérifié sur les 28 individus, en laissant chacun de côté à tour de rôle, avec la recette figée et le seuil de 0,5.

Point important : dans notre modèle figé, **chaque grossissement a déjà son propre classifieur**, et le classifieur x200 n'a été entraîné que sur des images x200. Le vote fait ensuite la moyenne des images disponibles, et le script de prédiction ignore un grossissement absent. Donner uniquement des images x200 au modèle figé revient donc exactement à utiliser un modèle entraîné uniquement en x200 : **il est déjà entièrement indépendant des deux autres grossissements**, sans réentraînement.

| Niveau | Même réponse avec x200 seul et avec les 3 grossissements |
|---|---|
| Classe | 28 / 28 |
| Ordre | 24 / 28 |
| Famille | 24 / 28 |
| Genre | 26 / 28 |
| Espèce | 27 / 28 |

Les réponses différentes :

| Individu | Niveau | Vraie valeur | Avec les 3 | Avec x200 seul |
|---|---|---|---|---|
| lot04_ind3 | ordre → espèce | Pteriida / Pinctada maxima | s'abstient (0,50) | **juste** jusqu'à l'espèce (0,70 à 0,50) |
| lot11_ind4 | ordre, famille | Veneroida / Veneridae | s'abstient (0,50) | **juste** (0,75) |
| lot20_ind5 | ordre | Lepetellida | s'abstient (0,48) | **juste** (0,54) |
| lot20_ind3 | ordre → genre | Trochida / Monodonta | **faux** : Lepetellida, Haliotis (0,54 à 0,63) | s'abstient (0,46) |
| lot19_ind1 | famille | Inconnu (musée) | s'abstient (0,35) | propose Trochidae (0,52), une piste |

⇒ Résultats :
- La classe ne change jamais. Aux autres niveaux, le x200 seul donne la même réponse dans 86 à 96 % des cas.
- **Quand les deux réponses diffèrent, le x200 seul n'est jamais moins bon** : soit il répond juste là où les trois grossissements hésitaient (3 individus), soit il s'abstient là où les trois se trompaient (lot20_ind3).
- Quand les deux répondent la même chose, le x200 seul est un peu plus confiant (+0,05 en moyenne).

⇒ On remarque que la réponse à la question 2 tient aussi en pratique : un musée qui ne photographierait plus qu'en x200 pourrait utiliser notre modèle tel quel. Seule limite : nous l'avons vérifié en validation sur les 28 individus du jeu d'entraînement, pas encore sur le jeu du jury en x200 seul.

### Notre réponse à la question 2

Pour reconnaître l'origine de la nacre, **le grossissement x200 suffit**. Le x500 apporte au mieux un individu de plus, et le x1500 n'apporte rien, voire dégrade le résultat. Notre explication, à confirmer : au x200, le champ couvre l'agencement des plaquettes sur une grande surface (lignes de croissance, motif d'ensemble), alors qu'au x1500 on ne voit que quelques plaquettes, et les détails très fins dépendent surtout de la mise au point et du capteur (nous l'avions déjà vu avec les filtres : les détails sous 2 µm changent avec le jour). Pour le musée, cela veut dire **trois fois moins de photos au microscope**, avec un résultat au moins aussi bon.

## Ce que rapporterait la réduction de l'acquisition

Les questions 2 et 3 conduisent à la même idée : on peut photographier beaucoup moins sans perdre l'information utile. En micro, le x200 seul fait aussi bien que les trois grossissements (question 2). En macro, 5 angles (20° à 60°) avec 3 expositions par angle suffisent (question 3). Nous avons chiffré ce que cela changerait, avec les tailles réelles des fichiers du jeu d'entraînement et les heures de prise de vue inscrites dans les photos macro.

### Stockage

| | Aujourd'hui | Après réduction | Gain |
|---|---|---|---|
| Micro (996 photos de 12 Mo) | 11,9 Go | 3,9 Go (x200 seul, 332 photos) | ÷ 3 |
| Macro (413 photos de 40 Mo en moyenne) | 16,7 Go | 3,0 Go (75 photos) | ÷ 5,5 |
| **Jeu d'entraînement** | **28,6 Go** | **6,9 Go** | **÷ 4 (- 76 %)** |

En appliquant le même rapport à l'archive complète du challenge (entraînement et jury), on passerait de **32 Go à environ 8 Go**. Ce gain se multiplie par le nombre de copies : l'archive téléchargée, les fichiers décompressés, la clé USB qui garde le jeu du jury, le stockage partagé de l'équipe, les sauvegardes du musée. Nous l'avons vécu : faute de place sur nos disques, nous n'avons pas pu garder de copies des images et avons travaillé à partir de petits fichiers de caractéristiques.

### Prise de vue

Les photos macro gardent leur heure de prise de vue. Pour 4 des 5 coquillages (le 5e n'a pas pu être relu), une séance de 76 à 90 photos a duré **13 à 23 minutes, 19 minutes en moyenne, soit environ 14 secondes par photo** (changer la vitesse à la main, déclencher, changer l'angle de l'éclairage). Avec 15 photos et 5 positions d'éclairage au lieu de 10, la séance tomberait à **environ 4 minutes par coquillage**, 5 fois moins.

En micro, ne garder que le x200 évite de changer d'objectif et de refaire la mise au point deux fois par zone : 3 fois moins de photos. Nous n'avons pas les heures de prise de vue des photos micro, nous ne chiffrons donc pas le temps gagné.

La consommation électrique de la prise de vue suit la durée de la séance (éclairage, appareil, ordinateur). La puissance du panneau LED ne nous a pas été communiquée. À titre d'ordre de grandeur, avec un panneau de 100 W (hypothèse), une séance macro passerait d'environ 32 Wh à 7 Wh par coquillage. Le gain d'énergie est faible ; le vrai gain est le **temps de l'opérateur**, qui permettrait de photographier 5 fois plus de coquillages dans une journée. Or c'est justement ce qui manque le plus à ce jeu de données (5 individus en macro, un par famille).

### Transfert

| Archive | 32 Go (aujourd'hui) | 8 Go (après réduction) |
|---|---|---|
| Fibre à 100 Mbit/s | 43 min | 11 min |
| Connexion à 20 Mbit/s | 3 h 33 | 54 min |
| Équipe de 3 qui télécharge chacun l'archive | 96 Go transférés | 24 Go |

L'énergie consommée par le réseau est mal connue : les estimations publiées vont d'environ 0,06 kWh par Go (mesure de 2015, Aslan et al., 2018) à quelques millièmes de kWh par Go aujourd'hui, car l'efficacité des réseaux s'améliore vite. Pour nos 96 Go, cela fait entre 0,2 et 6 kWh. Ce n'est pas énorme en valeur absolue, mais c'est 4 fois moins avec la réduction, pour chaque équipe et chaque nouvelle diffusion du jeu de données.

### Traitement

Moins d'images, c'est aussi moins de calcul à chaque passage. Relire les 413 TIFF macro pour la fusion HDR a pris 465 secondes ; avec 75 photos, il en faudrait environ 85. En micro, le modèle calculerait 3 fois moins d'embeddings DINOv2, à l'entraînement comme à chaque prédiction. La consommation du modèle elle-même est étudiée à part.

### En résumé

Garder le x200 en micro, et 5 angles avec 3 expositions en macro, divise par 4 le volume de données (28,6 Go à 6,9 Go), par 5 le temps de prise de vue macro (19 à 4 minutes par coquillage) et par 4 le temps et l'énergie de transfert, sans perte mesurée sur nos questions. Ces chiffres reposent sur 28 individus en micro et 5 en macro : ils sont à confirmer sur d'autres coquillages avant de changer le protocole du musée.

## Recommandations pour la suite :

- **Ne pas changer le modèle figé avant le jury** : l'écart en faveur du x200 seul est de 1 à 3 individus, sur 20 à 25. C'est une tendance nette mais pas une certitude, et nous l'avons trouvée après avoir figé le modèle. Nous la présentons comme une réponse à la question 2 et comme une piste pour réduire le coût d'acquisition.
- Combler la question 6 : tester un regroupement non supervisé des individus (à partir des mêmes embeddings) et le comparer aux familles.
- Question 3 : si les porteurs ont d'autres coquillages nacrés, vérifier sur eux que 5 angles et 3 expositions suffisent (ici, un seul individu est vraiment irisé).
- Question 1 : si les porteurs ont d'autres images macro, photographier en macro des individus déjà vus en micro, plusieurs par famille.
- Question 5 : vérifier les noms de la taxonomie dans une référence.

## Remarque sur notre analyse et nos choix :

Les chiffres portent sur peu d'individus : un individu de plus ou de moins change le résultat de 4 à 5 points. C'est pour cela que nous avons regardé quatre angles différents (combinaisons, nombre de photos égal, erreurs communes, séance), qui disent tous la même chose. Nous gardons un classifieur par grossissement, comme dans le modèle figé. Un seul classifieur entraîné sur les trois grossissements mélangés aurait pu donner un autre résultat. Enfin, avec les trois grossissements, nous retrouvons exactement les chiffres du modèle figé, ce qui confirme que le script reproduit bien notre modèle.
