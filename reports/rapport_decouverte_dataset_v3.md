# Analyse de découverte du dataset – Nacre

*Les codeurs du dimanche – Data Challenge IA Pau 2026 – samedi 5 décembre*

## Mise en contexte :

Ce fichier est un premier travail de découverte du jeu d'entraînement du sujet nacre (identifier l'origine d'un coquillage à partir d'images).
Il porte uniquement sur le fichier `dataset_nacre_train.csv` : aucune image n'a été ouverte à cette étape.

Le CSV contient :
- 1 394 lignes, une par photo
- Des photos de deux types : micro (981 photos, 3 grossissements) et macro (413 photos, 10 angles d'éclairage)

En colonnes, on en retrouve 15 :
- La taxonomie : classe, ordre, famille, genre, espèce
- L'identifiant : lot, individu, pièce
- Le fichier : dossier (micro ou macro), sous-dossier, nom de l'image
- La prise de vue : grossissement (micro), vitesse d'obturation, angle d'illumination et ouverture (macro)

Les chiffres et les graphiques viennent de deux scripts Python, que l'on peut relancer à tout moment :
- `python scripts/decouverte_dataset_Individu.py` (on compte des individus, figures dans `figures/individus/`)
- `python scripts/decouverte_dataset_Photo.py` (on compte des photos, figures dans `figures/photos/`)

## Première observation (en survolant le fichier) :

Je remarque que les données sont organisées selon une hiérarchie : lot > individu > pièce > zone. Une pièce est un fragment d'un individu, et une zone est un endroit précis d'une pièce, photographié en micro à 3 grossissements.

On remarque aussi que :
- Beaucoup d'étiquettes valent « Inconnu », surtout pour le genre et l'espèce
- Toutes les photos macro appartiennent au lot 20
- Le nombre de photos varie beaucoup d'un individu à l'autre
- Les colonnes de prise de vue macro (vitesse, ouverture) changent d'une photo à l'autre, alors que l'éclairage est le même pour tous (panneau LED D65, d'après les organisateurs)

⇒ Pistes d'analyse pour comprendre ce que le modèle pourra apprendre :
- Combien d'individus avons-nous réellement, et pas seulement combien de photos ?
- Jusqu'à quel niveau de la taxonomie les individus sont-ils connus ?
- Les photos sont-elles réparties de la même façon que les individus ?
- Le lot ou les réglages de l'appareil peuvent-ils « trahir » la catégorie ?

## Analyse (réalisée avec Python) :

Avant de compter, on vérifie la cohérence du fichier. Aucun doublon de photo, chaque individu a une seule taxonomie, et chacune des 327 zones micro a bien ses 3 grossissements. Le fichier est donc propre sur ces points.

### 1ère piste importante : Combien d'individus avons-nous ?

| | Photos | Individus | Pièces | Zones |
|---|---|---|---|---|
| Micro | 981 | 27 | 49 | 327 |
| Macro | 413 | 5 | 5 | — |
| **Total distinct** | **1 394** | **28** | **50** | **327** |

![Volumes par modalité](../figures/individus/01_volumes_par_modalite.png)

⇒ Résultats : 1 394 photos, mais seulement **28 individus**.
- 23 individus ont seulement des photos micro
- 4 individus (lot 20) ont des photos micro et macro
- 1 individu (lot20_ind3) a seulement des photos macro

C'est pour cela que l'on compte 27 individus en micro et 5 en macro, mais 28 au total, et non 32 : les 4 individus présents dans les deux modalités ne sont comptés qu'une fois.

⇒ On remarque que l'unité qui compte est l'individu, pas la photo. Toutes les photos d'un même coquillage se ressemblent, donc 100 photos d'un seul individu n'apprennent qu'un seul exemple au modèle. Si des photos d'un même individu se retrouvent à la fois dans l'entraînement et dans le test, le modèle reconnaît le coquillage au lieu d'apprendre la catégorie, et le score est trop optimiste.

### 2ème piste importante : Analyse par niveau taxonomique

L'arbre ci-dessous, réalisé par l'équipe, montre toute la hiérarchie avec le nombre de photos à chaque nœud.

![Arbre taxonomique (nombre de photos)](images/arbre_taxonomique_equipe.jpeg)

Les deux graphiques suivants comptent la même chose, une fois en individus, une fois en photos.

![Individus par niveau](../figures/individus/02_individus_par_niveau.png)

![Photos par niveau](../figures/photos/02_photos_par_niveau.png)

⇒ Résultats (sur 28 individus) :
- Classe : 15 Bivalves (54 %) et 13 Gastéropodes (46 %), toujours connue
- Ordre : 7 ordres, toujours connu. Chaque ordre appartient à une seule classe
- Famille : 7 familles, plus 5 individus « Inconnu ». 3 familles n'ont qu'un seul individu (Anomiidae, Calliostomatidae, Margaritiferidae)
- Genre : 7 genres, plus 10 individus « Inconnu »
- Espèce : 4 noms d'espèces, mais 5 espèces réelles, car *margaritifera* existe dans deux genres. L'espèce n'est connue que pour 10 individus, et 2 espèces n'ont qu'un seul individu

⇒ On remarque que l'ordre peut servir de garde-fou : un modèle qui prédit l'ordre donne aussi la classe.

### 3ème piste importante : Analyse des « Inconnu »

![Part d'Inconnu](../figures/individus/03_part_inconnu.png)

⇒ Résultats : la part d'« Inconnu » augmente quand on descend dans la taxonomie. Elle est de 0 % pour la classe et l'ordre, puis 18 % des individus pour la famille, 36 % pour le genre et 64 % pour l'espèce.

Pour chaque individu, on a aussi regardé jusqu'où la taxonomie est connue :
- 5 individus s'arrêtent à l'ordre (famille inconnue)
- 5 individus s'arrêtent à la famille (genre inconnu)
- 8 individus s'arrêtent au genre (espèce inconnue)
- 10 individus sont connus jusqu'à l'espèce

⇒ On remarque que « Inconnu » est toujours hiérarchique : quand un niveau est inconnu, tous les niveaux en dessous le sont aussi. « Inconnu » est donc une valeur manquante, et non une catégorie à part entière.

### 4ème piste importante : Photos contre individus

![Photos contre individus](../figures/photos/03_photos_contre_individus.png)

⇒ Résultats :
- Les Haliotidae représentent 30 % des photos, mais 21 % des individus
- Les Pteriidae représentent 25 % des individus, mais 13 % des photos
- Anomiidae, Calliostomatidae et Margaritiferidae représentent chacune entre 5 et 7 % des photos, avec un seul individu chacune

![Concentration des photos](../figures/photos/08_concentration_photos.png)

⇒ On remarque que le nombre de photos par individu va de 21 à 108 (médiane 27). Pour 3 familles, 100 % des photos viennent d'un seul coquillage. Un modèle entraîné photo par photo donnera donc plus de poids aux individus très photographiés.

### 5ème piste importante : Analyse par lot

![Taxon selon le lot](../figures/individus/05_taxon_selon_lot.png)

⇒ Résultats : tous les lots sauf le 20 ne contiennent qu'une seule famille. Par exemple, les 5 Veneridae sont toutes dans le lot 11.

⇒ On remarque que les organisateurs nous ont indiqué que le lot n'a pas de sens biologique (c'est un rangement de musée). Pourtant, il est fortement lié à la famille. Si les photos d'un même lot ont été prises dans des conditions proches, un modèle pourrait reconnaître le lot au lieu de la nacre.

### 6ème piste importante : Micro et macro

![Images par individu](../figures/individus/07_images_par_individu.png)

![Modalité selon la taxonomie](../figures/individus/06_modalite_selon_taxon.png)

⇒ Résultats :
- La micro couvre 27 individus et toutes les familles
- La macro ne couvre que 5 individus du lot 20, chacun d'une famille différente (dont un « Inconnu »), avec 10 angles d'éclairage de 0° à 90° et 5 à 13 photos par angle
- Pteriidae, Veneridae et Margaritiferidae n'ont aucune photo macro

⇒ On remarque qu'un classifieur entraîné sur la macro seule n'aurait que 5 exemples, un par famille, ce qui ne permet pas de le valider.

### 7ème piste importante : Réglages de l'appareil en macro

![Réglages macro](../figures/photos/09_reglages_macro.png)

⇒ Résultats :
- L'ouverture est presque propre à chaque individu : f/5.6 pour ind1 et ind2, f/7.1 pour ind3 et ind4, f/6.3 pour ind5
- La vitesse d'obturation va de 1/160 s à 1/2 s, avec un profil différent selon l'individu

Nous n'avons pas d'information sur la balance des blancs, et le CSV contient tout ce que l'on sait de la prise de vue. Comme l'éclairage est identique pour toutes les photos, la quantité de lumière reçue par le capteur ne dépend que du temps de pose *t* et de l'ouverture *N*. On peut donc calculer une exposition relative, proportionnelle à **t / N²**, ou l'indice de lumination **EV = log2(N² / t)** (un EV de plus correspond à deux fois moins de lumière).

⇒ Résultats (sur 413 photos macro) : EV va de 6,0 à 12,3 (médiane 9,6). La photo la plus exposée reçoit environ 80 fois plus de lumière que la moins exposée.

⇒ On remarque que, la lumière étant fixe, l'appareil a sans doute choisi des réglages plus courts quand la nacre renvoyait plus de lumière. L'EV porte donc en partie une information physique (la nacre brille plus ou moins selon l'angle), mélangée au choix du photographe. Deux limites : l'ISO n'est pas dans le CSV (à vérifier dans les métadonnées EXIF des TIFF), et la correction n'est juste que sur des valeurs de pixels linéaires (si les TIFF sont en sRGB, il faut d'abord retirer le gamma).

## Recommandations pour la suite :

Ces recommandations sont non exhaustives, car nous n'avons encore ouvert aucune image et nous ne connaissons pas la métrique finale.
Mais, pour l'instant, je pense que les pistes à suivre sont :
- Valider par individu : toutes les photos d'un individu doivent rester du même côté (entraînement ou test), et le score doit être calculé par individu, pas par photo. Comme on peut le voir dans la piste 1, nous n'avons que 28 exemples indépendants.
- Viser les niveaux classe et ordre, qui sont fiables (28 individus étiquetés), puis la famille avec prudence. Prédire l'espèce ne semble pas réaliste (pistes 2 et 3).
- Prédire de façon hiérarchique (classe, puis ordre, puis famille) et s'arrêter quand la confiance baisse, ce qui correspond à la façon dont les données sont étiquetées.
- Traiter « Inconnu » comme une valeur manquante, et non comme une catégorie.
- Pondérer chaque photo par son individu (ou rééchantillonner) pour que chaque coquillage compte autant, puis agréger les prédictions de toutes les photos d'un individu (vote ou moyenne des probabilités), comme le montre la piste 4.
- Ne jamais utiliser le lot, l'ouverture, la vitesse ou l'EV comme variables : ils identifient l'individu, pas la famille (pistes 5 et 7). On pourra aussi tester une validation groupée par lot.
- Faire de la micro la modalité principale pour classer, et utiliser la macro pour décrire la nacre (couleur et luminance selon l'angle, iridescence) et pour le prototype (piste 6). Les 4 individus qui ont les deux modalités permettent de comparer micro et macro sur le même coquillage.
- Avant de comparer des luminosités en macro, diviser les valeurs de pixels linéaires par t / N². Suivie selon l'angle d'éclairage, cette luminance corrigée devient une vraie mesure de la réflectance de la nacre (piste 7).

## Corrections de nos premières notes :

En comparant avec nos notes du tableau blanc, les scripts permettent de préciser quelques chiffres :
- Nous avions noté 27 individus : il y en a **28**, car lot20_ind3 n'a que des photos macro.
- Nous avions noté 56 % de Gastéropodes et 44 % de Bivalves : c'est vrai **en photos** (778 sur 1 394). **En individus**, c'est l'inverse : 13 Gastéropodes (46 %) et 15 Bivalves (54 %).
- Nous avions noté 4 espèces : il y a 4 noms d'espèces, mais **5 espèces** réelles (*margaritifera* existe chez *Pinctada* et chez *Margaritifera*).
- Nous avions noté 2 genres sans espèce : il y en a **3** (*Anomia*, *Calliostoma*, *Monodonta*). Pour *Haliotis*, l'espèce n'est connue que pour 1 individu sur 6.

Sur l'idée d'entraîner sur certains fragments et de tester sur d'autres fragments du même individu : c'est un bon test pour savoir si le modèle reconnaît un coquillage, mais pas pour mesurer s'il reconnaît une famille. Pour la note finale, il faudra tester sur des individus jamais vus.

## Erreurs et confusions relevées dans le dataset :

Incohérences entre le dictionnaire et les données :
- **6 ou 5 individus macro ?** Le dictionnaire indique que « les 6 individus macro forment le lot 20 », mais le jeu d'entraînement n'en contient que 5 (lot20_ind1 à ind5). Le 6e est peut-être dans le jeu jury.
- **lot20_ind3 n'a pas de photos micro.** Il n'a aucune ligne micro dans le CSV, et aucun dossier `micro/lot20_ind3` sur le disque, alors que les 4 autres individus macro en ont. S'agit-il d'un oubli, ou ses photos micro sont-elles dans le jeu jury ?
- **Le sous-dossier micro est mal décrit.** Le dictionnaire annonce un sous-dossier par zone (`lotXX_indY_pièce_zoneNN`). En réalité, le sous-dossier est celui de l'individu (`lot03_ind1`), et le numéro de zone se lit dans le nom du fichier (`P2g_3-1a_2_200x500.tif` correspond à la zone 2).
- **Les noms de fichiers micro suivent deux formats** : `P2g_3-1a_1_200x200.tif` pour la plupart des lots, et `Ech1_1_200x200.tif` pour le lot 20.

Pièges dans les étiquettes :
- ***margaritifera* désigne deux espèces différentes** : *Pinctada margaritifera* (3 individus) et *Margaritifera margaritifera* (1 individu). Il faut toujours lire l'espèce avec son genre.
- **La famille « Inconnu » existe dans deux ordres** : chez les Ostreida (1 individu) et chez les Trochida (4 individus). Ce ne sont ni les mêmes coquillages, ni la même famille.

Questions à poser aux organisateurs :
- Où sont le 6e individu macro et les photos micro de lot20_ind3 ?
- Le jeu jury contient-il de nouveaux individus, ou d'autres photos des mêmes individus ? La réponse change toute notre façon de valider.
- À quel niveau taxonomique doit-on prédire, et comment les « Inconnu » sont-ils traités dans la métrique ?

## Remarque sur notre analyse et nos choix :

Nous avons décidé de ne lire que le CSV à cette étape, sans ouvrir les images, pour comprendre la structure du jeu de données avant de penser au modèle. Les conclusions sur la macro (réglages, exposition) restent donc à vérifier sur les images elles-mêmes, et dans leurs métadonnées EXIF.
Nous avons compté chaque chiffre deux fois, en individus et en photos, car les deux points de vue ne racontent pas la même histoire : le modèle apprend sur des photos, mais il sera évalué sur des individus.
Nous n'avons pas fait d'analyse de corrélation classique : les colonnes disponibles sont surtout des catégories et des identifiants, et une corrélation aurait eu peu de sens. Les tableaux croisés (taxon selon le lot, selon la modalité) jouent ce rôle ici.
