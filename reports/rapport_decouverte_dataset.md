# Découverte du dataset nacre : premières conclusions

*Les codeurs du dimanche, Data Challenge IA Pau 2026, samedi 5 décembre.*

Ce rapport résume ce que nous avons appris du jeu d'entraînement en lisant seulement `dataset_nacre_train.csv` (aucune image ouverte). Les chiffres et les figures viennent de deux scripts, qu'on peut relancer à tout moment :

```
python scripts/decouverte_dataset_Individu.py   # compte des individus  -> figures/individus/
python scripts/decouverte_dataset_Photo.py      # compte des photos     -> figures/photos/
```

---

## En bref

1. **Nous avons 28 coquillages, pas 1 394 exemples.** Les 1 394 photos viennent de 28 individus. Un modèle évalué sur des coquillages nouveaux n'a donc que 28 exemples indépendants pour apprendre.
2. **Plus on descend dans la taxonomie, moins on sait.** La classe et l'ordre sont toujours connus. L'espèce est inconnue pour 18 individus sur 28, et certaines familles ne comptent qu'un seul individu.
3. **Le nombre de photos ne reflète pas le nombre d'individus.** Certaines familles ont beaucoup de photos, mais d'un seul coquillage.
4. **Le lot et les réglages de l'appareil « trahissent » l'individu.** Un modèle peut les apprendre à la place de la nacre. Il ne faut jamais les utiliser comme variables.
5. **La macro est très limitée :** 5 individus, tous dans le lot 20. La micro est la modalité principale.

---

## 1. Ce que contient le dataset

| | Photos | Individus | Pièces | Zones |
|---|---|---|---|---|
| Micro | 981 | 27 | 49 | 327 |
| Macro | 413 | 5 | 5 | — |
| **Total distinct** | **1 394** | **28** | **50** | **327** |

La hiérarchie est : **lot > individu > pièce > zone**. Une pièce est un fragment d'un individu. Une zone est un endroit précis d'une pièce, photographié en micro à 3 grossissements (200x200, 200x500, 200x1500). Les 327 zones ont toutes leurs 3 grossissements.

![Volumes par modalité](../figures/individus/01_volumes_par_modalite.png)

**Pourquoi 28 et pas 27 + 5 = 32 ?** 4 individus du lot 20 ont à la fois des photos micro et des photos macro. Ils sont comptés dans les deux colonnes, mais une seule fois dans le total. Il y a donc 23 individus en micro seul, 4 en micro et en macro, et 1 en macro seul (lot20_ind3).

**Impact sur la stratégie :** l'unité d'apprentissage et d'évaluation est l'**individu**. Toutes les photos d'un même coquillage doivent rester du même côté (entraînement ou test). Sinon le modèle reconnaît le coquillage au lieu d'apprendre la catégorie, et le score est trop optimiste.

---

## 2. La taxonomie : individus et photos par niveau

L'arbre ci-dessous, fait par l'équipe, montre toute la hiérarchie, avec le **nombre de photos** à chaque nœud.

![Arbre taxonomique (nombre de photos)](images/arbre_taxonomique_equipe.jpeg)

Les deux figures suivantes comptent la même chose, une fois en individus, une fois en photos.

![Individus par niveau](../figures/individus/02_individus_par_niveau.png)

![Photos par niveau](../figures/photos/02_photos_par_niveau.png)

Ce qu'on retient :

- **Classe :** 15 Bivalves et 13 Gastéropodes. C'est équilibré, et toujours connu.
- **Ordre :** 7 ordres, toujours connus. Chaque ordre appartient à une seule classe, ce qui fait un garde-fou naturel : un modèle qui prédit l'ordre donne aussi la classe.
- **Famille :** 7 familles connues, plus « Inconnu » (5 individus). 3 familles n'ont qu'**un seul individu** (Anomiidae, Calliostomatidae, Margaritiferidae).
- **Genre :** 7 genres connus, plus « Inconnu » (10 individus).
- **Espèce :** 4 noms d'espèces, mais 5 espèces réelles, car *margaritifera* existe dans deux genres (voir section 7). L'espèce est connue pour 10 individus seulement, et 2 espèces n'ont qu'un individu.

### Jusqu'où connaît-on chaque individu ?

![Part d'Inconnu](../figures/individus/03_part_inconnu.png)

« Inconnu » est toujours hiérarchique : quand un niveau est inconnu, tous les niveaux en dessous le sont aussi. Le graphique de droite montre où s'arrête la connaissance pour chaque individu : 5 s'arrêtent à l'ordre, 5 à la famille, 8 au genre, et 10 sont connus jusqu'à l'espèce.

**Impact sur la stratégie :**
- Prédire l'espèce n'est pas réaliste : trop peu d'individus, et des espèces à un seul exemple.
- Les niveaux **classe** et **ordre** sont fiables (28 individus étiquetés). La **famille** est possible, avec prudence.
- On peut prédire **de façon hiérarchique** : classe, puis ordre, puis famille, et s'arrêter quand la confiance baisse. Cela correspond à la façon dont les données sont étiquetées.
- « Inconnu » est une **valeur manquante**, pas une catégorie. Il ne faut pas l'apprendre comme une famille ou un genre à part.
- Une famille à un seul individu ne peut pas être évaluée honnêtement : quand on la met en test, le modèle ne l'a jamais vue.

---

## 3. Le poids des photos face au poids des individus

![Photos contre individus](../figures/photos/03_photos_contre_individus.png)

Les deux points de vue ne racontent pas la même histoire :
- Les **Haliotidae** font 30 % des photos, mais 21 % des individus.
- Les **Pteriidae** font 25 % des individus, mais 13 % des photos.
- Anomiidae, Calliostomatidae et Margaritiferidae font chacune entre 5 et 7 % des photos, avec un seul individu chacune.

![Concentration des photos](../figures/photos/08_concentration_photos.png)

Le nombre de photos par individu va de 21 à 108 (médiane 27). Pour 3 familles, 100 % des photos viennent d'un seul coquillage.

**Impact sur la stratégie :**
- Un modèle entraîné photo par photo donnera plus de poids aux individus très photographiés. Il faut **pondérer par individu** (ou rééchantillonner), pour que chaque coquillage compte autant.
- Pour décider de la catégorie d'un individu, on **agrège** les prédictions de toutes ses photos (vote ou moyenne des probabilités).
- Le score doit se calculer **par individu**, pas par photo.

---

## 4. Le lot est mélangé avec la taxonomie

![Taxon selon le lot](../figures/individus/05_taxon_selon_lot.png)

Les organisateurs nous ont dit que le lot n'a pas de sens biologique (c'est un rangement de musée). Pourtant, **tous les lots sauf le 20 ne contiennent qu'une seule famille**. Par exemple, les 5 Veneridae sont toutes dans le lot 11.

**Impact sur la stratégie :**
- Le lot ne doit jamais être une variable du modèle.
- Les photos d'un même lot ont pu être prises dans les mêmes conditions. Un modèle peut donc reconnaître le lot (lumière, préparation) au lieu de la nacre. Pour le vérifier, on pourra aussi tester une validation groupée par lot.

---

## 5. Micro et macro

![Images par individu](../figures/individus/07_images_par_individu.png)

![Modalité selon la taxonomie](../figures/individus/06_modalite_selon_taxon.png)

- La **micro** couvre 27 individus et toutes les familles.
- La **macro** ne couvre que 5 individus du lot 20, chacun d'une famille différente (dont un « Inconnu »). Elle a 10 angles d'éclairage, de 0° à 90°, avec 5 à 13 photos par angle.
- Pteriidae, Veneridae et Margaritiferidae n'ont **aucune photo macro**.

**Impact sur la stratégie :**
- Un classifieur macro seul n'aurait que 5 exemples, un par famille : impossible à valider.
- La **micro est la modalité principale** pour la classification.
- La macro sert plutôt à décrire la nacre (couleur selon l'angle, iridescence) et à illustrer le prototype. Les 4 individus qui ont les deux modalités permettent de comparer micro et macro sur le même coquillage.

---

## 6. Les réglages de l'appareil en macro

![Réglages macro](../figures/photos/09_reglages_macro.png)

L'éclairage est le même pour tous, mais l'appareil change de réglage :
- **L'ouverture est presque propre à chaque individu :** f/5.6 pour ind1 et ind2, f/7.1 pour ind3 et ind4, f/6.3 pour ind5.
- **La vitesse d'obturation** va de 1/160 s à 1/2 s, avec un profil différent selon l'individu.

**Impact sur la stratégie :**
- Ouverture et vitesse ne doivent jamais servir de variables : elles identifient l'individu, pas la famille.
- Avant de comparer des couleurs ou des luminosités entre individus, il faudra **corriger l'exposition**, sinon on compare des réglages d'appareil.

---

## 7. Corrections à nos notes du tableau blanc

Nos notes étaient presque toutes justes. Les scripts permettent de préciser quatre points :

| Sur le tableau | Ce que disent les données |
|---|---|
| 27 individus | **28 individus** : 27 ont des photos micro, et lot20_ind3 n'a que du macro. |
| Gastéropodes 56 %, Bivalves 44 % | C'est vrai **en photos** (778 / 1 394). **En individus**, c'est l'inverse : 13 Gastéropodes (46 %) et 15 Bivalves (54 %). |
| 4 espèces | 4 noms d'espèces, mais **5 espèces** réelles, car *margaritifera* existe chez *Pinctada* et chez *Margaritifera*. |
| 2 genres sans espèce | **3 genres** n'ont aucune espèce connue (*Anomia*, *Calliostoma*, *Monodonta*). *Haliotis* a une espèce connue pour 1 individu sur 6. |

Une remarque sur l'idée « entraîner sur certains fragments et tester sur d'autres fragments du même individu » : c'est un bon test pour voir si le modèle reconnaît un coquillage, mais pas pour mesurer s'il reconnaît une famille. Pour la note finale, il faut tester sur des individus jamais vus.

---

## 8. Erreurs, confusions et questions ouvertes

Ces points viennent des contrôles faits par les scripts.

**Incohérences entre le dictionnaire et les données**
1. **6 ou 5 individus macro ?** Le dictionnaire dit que « les 6 individus macro forment le lot 20 ». Le jeu d'entraînement n'en contient que 5 (lot20_ind1 à ind5). Le 6e est peut-être dans le jeu jury.
2. **lot20_ind3 n'a pas de photos micro.** Il n'a aucune ligne micro dans le CSV, et aucun dossier `micro/lot20_ind3` sur le disque. Les 4 autres individus macro en ont. Est-ce un oubli, ou ses photos micro sont-elles dans le jeu jury ?
3. **Le sous-dossier micro est mal décrit.** Le dictionnaire annonce un sous-dossier par zone (`lotXX_indY_pièce_zoneNN`). En réalité, le sous-dossier est celui de l'individu (`lot03_ind1`). Le numéro de zone se lit dans le nom du fichier (`P2g_3-1a_2_200x500.tif` = zone 2).
4. **Les noms de fichiers micro suivent deux formats :** `P2g_3-1a_1_200x200.tif` pour la plupart des lots, et `Ech1_1_200x200.tif` pour le lot 20.

**Pièges dans les étiquettes**
5. **Homonymie d'espèce :** *margaritifera* désigne deux espèces différentes, *Pinctada margaritifera* (3 individus) et *Margaritifera margaritifera* (1 individu). Il faut toujours lire l'espèce avec son genre.
6. **« Inconnu » à plusieurs niveaux :** une famille « Inconnu » existe chez les Ostreida (1 individu) et chez les Trochida (4 individus). Ce ne sont pas les mêmes coquillages, ni la même famille.

**Contrôles qui passent** : aucun doublon de photo, chaque individu a une seule taxonomie, et chaque zone micro a bien ses 3 grossissements.

**Questions à poser aux organisateurs**
- Où sont le 6e individu macro et les photos micro de lot20_ind3 ?
- Le jeu jury contient-il des individus nouveaux, ou d'autres photos des mêmes individus ? La réponse change toute notre façon de valider.
- À quel niveau taxonomique doit-on prédire, et comment les « Inconnu » sont-ils traités dans la métrique ?
- La balance des blancs et l'exposition étaient-elles fixées en macro ? (l'ouverture varie selon l'individu)
