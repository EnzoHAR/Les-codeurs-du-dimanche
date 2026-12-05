# Ce qu'on sait du dataset nacre

*Les codeurs du dimanche · Data Challenge IA Pau 2026 · sam. 5 déc.*

Source : `dataset_nacre_train.csv` seulement (aucune image ouverte).
→ `python scripts/decouverte_dataset_Individu.py` → `figures/individus/`
→ `python scripts/decouverte_dataset_Photo.py` → `figures/photos/`

---

## En bref

- **28 individus**, pas 1 394 exemples → 1 394 photos de 28 coquillages
- Classe + ordre toujours connus → ⚠ espèce inconnue pour 18 / 28
- Nb de photos ≠ nb d'individus → certaines familles = 1 seul coquillage
- ⚠ Lot + réglages appareil = « triche » possible → jamais en variable
- Macro = 5 individus (lot 20) → **micro = modalité principale**

---

## Combien de données ?

| | Photos | Individus | Pièces | Zones |
|---|---|---|---|---|
| Micro | 981 | 27 | 49 | 327 |
| Macro | 413 | 5 | 5 | — |
| **Total distinct** | **1 394** | **28** | **50** | **327** |

![Volumes par modalité](../figures/individus/01_volumes_par_modalite.png)

- Hiérarchie : lot > individu > pièce > zone
  - pièce = fragment d'un individu
  - zone = zoom sur une pièce, 3 grossissements (200x200, 200x500, 200x1500)
- 327 zones → toutes avec leurs 3 grossissements ✓
- 28 ≠ 27 + 5 → 4 individus (lot 20) en micro **et** macro
  - 23 micro seul · 4 les deux · 1 macro seul (lot20_ind3)

**→ Stratégie**
- Unité = **l'individu**
- Toutes les photos d'un individu du même côté (train **ou** test)
- ⚠ Sinon le modèle reconnaît le coquillage, pas la catégorie → score trop optimiste

---

## Quelle taxonomie ?

Arbre de l'équipe (nb de **photos** par nœud) :

![Arbre taxonomique (nombre de photos)](images/arbre_taxonomique_equipe.jpeg)

![Individus par niveau](../figures/individus/02_individus_par_niveau.png)

![Photos par niveau](../figures/photos/02_photos_par_niveau.png)

- **Classe** : 15 Bivalves · 13 Gastéropodes → équilibré, jamais inconnu
- **Ordre** : 7 ordres, jamais inconnu
  - 1 ordre → 1 seule classe → garde-fou (ordre prédit ⇒ classe)
- **Famille** : 7 familles (+ Inconnu : 5 individus)
  - ⚠ 3 familles = 1 seul individu (Anomiidae, Calliostomatidae, Margaritiferidae)
- **Genre** : 7 genres (+ Inconnu : 10 individus)
- **Espèce** : 4 noms mais **5 espèces** (⚠ *margaritifera* dans 2 genres)
  - connue pour 10 individus seulement · 2 espèces = 1 individu

### Jusqu'où connaît-on chaque individu ?

![Part d'Inconnu](../figures/individus/03_part_inconnu.png)

- Inconnu toujours hiérarchique → niveau inconnu ⇒ tous les niveaux dessous inconnus
- S'arrête à l'ordre : 5 · à la famille : 5 · au genre : 8 · connu jusqu'à l'espèce : 10

**→ Stratégie**
- Espèce → pas réaliste (trop peu d'individus)
- Classe + ordre → fiables (28 individus étiquetés) · famille → possible, avec prudence
- Prédiction **hiérarchique** : classe → ordre → famille, on s'arrête quand la confiance baisse
- Inconnu = **valeur manquante**, pas une catégorie
- ⚠ Famille à 1 individu → impossible à évaluer honnêtement (jamais vue quand elle est en test)

---

## Photos vs individus : même histoire ?

![Photos contre individus](../figures/photos/03_photos_contre_individus.png)

- Haliotidae : 30 % des photos · 21 % des individus
- Pteriidae : 13 % des photos · 25 % des individus
- Anomiidae, Calliostomatidae, Margaritiferidae : 5 à 7 % des photos chacune → 1 individu chacune

![Concentration des photos](../figures/photos/08_concentration_photos.png)

- Photos par individu : 21 → 108 (médiane 27)
- ⚠ 3 familles : 100 % des photos = 1 seul coquillage

**→ Stratégie**
- **Pondérer par individu** (ou rééchantillonner) → chaque coquillage compte autant
- **Agréger** les photos d'un individu (vote / moyenne des probas) → 1 prédiction par individu
- Score calculé **par individu**, pas par photo

---

## Le lot apprend-il quelque chose ?

![Taxon selon le lot](../figures/individus/05_taxon_selon_lot.png)

- Lot = rangement de musée, pas de sens biologique (organisateurs)
- ⚠ Mais **1 famille par lot** (sauf lot 20) → ex. les 5 Veneridae = lot 11

**→ Stratégie**
- Lot jamais en variable
- ⚠ Même lot = mêmes conditions de prise de vue ? → le modèle peut reconnaître le lot
- Test complémentaire : validation groupée par lot

---

## Micro ou macro ?

![Images par individu](../figures/individus/07_images_par_individu.png)

![Modalité selon la taxonomie](../figures/individus/06_modalite_selon_taxon.png)

- Micro → 27 individus, toutes les familles
- Macro → 5 individus (lot 20), 1 famille chacun (dont 1 Inconnu)
  - 10 angles d'éclairage (0° → 90°), 5 à 13 photos par angle
- ⚠ Pteriidae, Veneridae, Margaritiferidae → 0 photo macro

**→ Stratégie**
- Classifieur macro seul → 5 exemples, 1 par famille → impossible à valider
- **Micro = modalité principale** pour classer
- Macro → décrire la nacre (couleur selon l'angle, iridescence) + prototype
- 4 individus micro + macro → comparer les 2 modalités sur le même coquillage

---

## Quels réglages en macro ?

![Réglages macro](../figures/photos/09_reglages_macro.png)

- Éclairage identique pour tous (LED D65) · pas de balance des blancs connue · CSV = toute l'info disponible
- ⚠ **Ouverture ≈ 1 valeur par individu** : f/5.6 (ind1, ind2) · f/7.1 (ind3, ind4) · f/6.3 (ind5)
- Vitesse : 1/160 s → 1/2 s, profil différent selon l'individu

### Peut-on calculer l'exposition ? → Oui, en relatif

- Lumière fixe → lumière reçue ne dépend que de *t* (temps de pose, s) et *N* (ouverture f/)
- Exposition relative ∝ **t / N²**
- Indice de lumination : **EV = log2(N² / t)** → +1 EV = 2× moins de lumière
- Nos 413 photos : EV 6,0 → 12,3 (médiane 9,6) → rapport ≈ **80** entre la plus et la moins exposée
- ⚠ ISO absent du CSV → à vérifier dans les EXIF (si variable : exposition ∝ ISO × t / N²)
- ⚠ Correction juste sur pixels **linéaires** → TIFF en sRGB ? → retirer le gamma d'abord
- Lumière fixe → réglages courts quand la nacre renvoie plus de lumière → l'EV porte en partie une **info physique**

**→ Stratégie**
- Ouverture, vitesse, EV → jamais en variables brutes (identifient l'individu)
- Pixels linéaires ÷ t / N² → luminance relative comparable entre photos et individus
- Luminance corrigée selon l'angle (0° → 90°) → vraie mesure de la réflectance de la nacre

---

## Corrections du tableau blanc

| Tableau | Données |
|---|---|
| 27 individus | **28** → 27 en micro + lot20_ind3 macro seul |
| Gast. 56 % · Biv. 44 % | Vrai **en photos** (778 / 1 394) → **en individus** : 13 Gast. (46 %) · 15 Biv. (54 %) |
| 4 espèces | 4 noms → **5 espèces** (*margaritifera* chez *Pinctada* et *Margaritifera*) |
| 2 genres sans espèce | **3** (*Anomia*, *Calliostoma*, *Monodonta*) · *Haliotis* : espèce connue pour 1 / 6 |

- Idée « train sur certains fragments, test sur d'autres du même individu »
  → bon test pour « reconnaît-il un coquillage ? »
  → ⚠ pas pour « reconnaît-il une famille ? » → note finale = individus jamais vus

---

## Erreurs, confusions, questions

**Dictionnaire ≠ données**
- ⚠ **6 ou 5 individus macro ?** Dictionnaire → 6 (lot 20) · train → 5 (ind1 → ind5) → 6e dans le jeu jury ?
- ⚠ **lot20_ind3 sans micro** → 0 ligne micro dans le CSV, pas de dossier `micro/lot20_ind3` · les 4 autres macro en ont → oubli ou jeu jury ?
- ⚠ **Sous-dossier micro mal décrit** → dictionnaire : 1 dossier par zone · réalité : 1 dossier par individu (`lot03_ind1`) → zone lue dans le nom (`P2g_3-1a_2_200x500.tif` = zone 2)
- 2 formats de noms micro → `P2g_3-1a_1_200x200.tif` (la plupart) · `Ech1_1_200x200.tif` (lot 20)

**Pièges dans les étiquettes**
- ⚠ *margaritifera* = 2 espèces → *Pinctada margaritifera* (3 ind.) · *Margaritifera margaritifera* (1 ind.) → toujours lire genre + espèce
- ⚠ Famille « Inconnu » chez Ostreida (1 ind.) **et** Trochida (4 ind.) → pas la même famille

**Contrôles OK** ✓
- 0 doublon de photo · 1 seule taxonomie par individu · 3 grossissements par zone

**Questions aux organisateurs**
- Où sont le 6e individu macro et les photos micro de lot20_ind3 ?
- Jeu jury = nouveaux individus ou mêmes individus ? → change toute la validation
- Niveau taxonomique à prédire ? Traitement des « Inconnu » dans la métrique ?
