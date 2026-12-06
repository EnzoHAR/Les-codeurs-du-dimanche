# Consommation énergétique de notre modèle et cycle de vie de la solution

*Les codeurs du dimanche, Data Challenge IA Pau 2026, thème 3 (nacre)*

> **État du document.** Les chiffres ci-dessous viennent de `scripts/mesure_energie.py`, lancé le 5 décembre sur notre portable (voir la partie 2). Les **durées sont mesurées** ; l'**énergie est estimée par CodeCarbon** (puissance du processeur déduite de sa fiche et de sa charge), car le compteur d'énergie du processeur (RAPL) n'était pas lisible. Ce sont donc des ordres de grandeur fiables, pas des mesures au wattmètre.

---

## Mise en contexte

Notre solution identifie l'origine taxonomique d'un coquillage (classe, ordre, famille, genre, espèce) à partir de photos au microscope de sa nacre. Elle est destinée à un musée : un agent photographie un coquillage, lance la prédiction, et obtient une réponse avec une confiance, ou un « je ne sais pas » quand le modèle n'est pas sûr.

Le modèle retenu est volontairement simple :

- **DINOv2 ViT-S/14 (version « avec registres »)**, un réseau pré-entraîné par Meta (≈ 22 millions de paramètres, images en 448 x 448 pixels). Nous l'utilisons **gelé** : il n'est jamais ré-entraîné, il transforme seulement chaque image en un vecteur de 768 nombres (un « embedding ») ;
- **15 régressions logistiques** (5 niveaux taxonomiques x 3 grossissements), entraînées sur ces vecteurs ;
- un **vote** par coquillage (moyenne des probabilités de toutes ses images), puis une descente classe → ordre → famille → genre → espèce qui s'arrête dès que la confiance passe sous 0,5.

Le fichier du modèle (`models/taxonomie_dinov2.joblib`) pèse **2,7 Mo**. Les poids de DINOv2 (≈ 90 Mo) sont intégrés à l'image Docker. Tout tourne sur le processeur d'un ordinateur portable, sans carte graphique et sans connexion internet.

Dans cette partie, nous cherchons à répondre à deux questions :

1. Combien d'énergie consomme notre modèle, pour l'**entraîner** et pour l'**utiliser** ?
2. Sur l'ensemble du **cycle de vie** de la solution (des photos jusqu'à la fin d'utilisation), où se trouve réellement l'impact, et donc où faut-il agir ?

La réduction du nombre de photos (x200 seule) et ses gains sur le stockage, la prise de vue et le transfert sont détaillés dans `reports/reponses_questions_sujet.md`. Ici, nous nous concentrons sur le modèle et sur le cycle de vie complet.

---

## Première observation

Avant toute mesure, deux faits structurent l'analyse :

- **La partie lourde du modèle n'a pas été entraînée par nous.** Le pré-entraînement de DINOv2 a été fait une fois par Meta et sert à des milliers d'utilisateurs. Pour information, l'article de DINOv2 chiffre le pré-entraînement du plus gros modèle de la famille (ViT-g, dont notre ViT-S est une version « distillée ») à **22 016 heures de GPU A100, 9,7 MWh et 3,7 tonnes de CO2e**. Nous ne repayons pas ce coût : nous réutilisons le modèle tel quel.
- **Notre « entraînement » ne touche que les régressions logistiques.** Le calcul coûteux (passer chaque image dans DINOv2) n'est fait qu'une fois, puis les vecteurs sont gardés en cache (`data/processed/dinov2_*_448.npz`). Réentraîner les classifieurs prend ensuite quelques secondes.

Nous nous attendons donc à une consommation très faible, et dominée par le passage des images dans DINOv2, que ce soit à l'entraînement ou à l'utilisation.

---

## Analyse (réalisée avec Python)

### 1ère piste importante : ce que coûte une image

Nous avons mesuré le temps et l'énergie de chaque étape du modèle figé, séparément :

| Phase | Durée | Énergie processeur | Puissance moyenne |
|---|---|---|---|
| repos (machine inactive, 15 s) | 15,0 s | 0,6 J | ≈ 0 W (attribuée à notre programme) |
| chargement de DINOv2 | 1,6 s | 53 J | 33 W |
| 15 régressions logistiques | 6,0 s | 291 J | 49 W |
| prédiction d'un coquillage, 3 grossissements (27 images) | 27,4 s | 1 178 J | 43 W |
| prédiction du même coquillage, x200 seule (9 images) | 10,1 s | 474 J | 47 W |

*CodeCarbon estime en plus la mémoire vive à ≈ 10 W (149 J sur les 15 s de repos), soit ≈ 25 % d'énergie en plus, que nous ajoutons dans les totaux ci-dessous quand elle compte.*

⇒ **Résultat :** une image coûte **≈ 1,0 s et ≈ 44 J (0,012 Wh)** de processeur. Tout le reste du calcul découle de ce chiffre, car le coût de notre solution est presque entièrement proportionnel au nombre d'images passées dans DINOv2. Notre hypothèse de départ (25 W) était trop basse : le processeur travaille autour de **45 W** pendant le calcul.

### 2ème piste importante : l'entraînement

| Étape | Ce qui est calculé | Durée | Énergie processeur | CO2e (France) |
|---|---|---|---|---|
| Embeddings DINOv2 du jeu d'entraînement (une seule fois) | 981 images micro | ≈ 17 min | ≈ 11,9 Wh | ≈ 0,35 g |
| 15 régressions logistiques | à partir du cache | 6 s | 0,08 Wh | 0,002 g |
| Validation complète (chaque individu mis de côté, 27 fois) | à partir du cache | ≈ 3 min | ≈ 2,2 Wh | ≈ 0,06 g |

*CO2e calculé avec l'intensité carbone de l'électricité française en 2025 : 29 g CO2e/kWh en cycle de vie (RTE, bilan électrique 2025 ; 19,6 g pour la seule production).*

*Les régressions et la validation sont mesurées ; les embeddings sont extrapolés à partir du coût mesuré par image (44 J x 981).*

⇒ **Résultats :** entraîner notre modèle final coûte **≈ 12 Wh** (≈ 15 Wh avec la mémoire), soit à peu près une recharge de smartphone, et **0,35 g de CO2e**. Le pré-entraînement de DINOv2 (9,7 MWh) représente **près d'un million de fois** cette énergie : c'est en réutilisant un modèle existant plutôt qu'en entraînant le nôtre que nous avons fait l'économie la plus importante.

⇒ **On remarque** que l'énergie dépensée pendant le **développement** dépasse largement celle de l'entraînement final. Pendant ces trois jours, nous avons recalculé des embeddings de nombreuses fois (versions en gris, images perturbées pour la robustesse, ResNet50 du collègue, plusieurs tailles d'image), et surtout nos trois ordinateurs sont restés allumés des dizaines d'heures. En ordre de grandeur : 3 portables x 30 h x 20 W ≈ **1,8 kWh**, soit **environ 150 fois** l'entraînement final. Le cache d'embeddings a été notre meilleur levier de sobriété en développement : chaque nouvelle analyse relit les vecteurs au lieu de repasser les 28 Go d'images dans le réseau.

### 3ème piste importante : l'utilisation au musée

Un coquillage du jeu d'entraînement a en moyenne **≈ 36 images micro** (≈ 12 zones x 3 grossissements) ; celui que nous avons mesuré (lot03_ind1) en a 27 (9 zones). Notre étude des grossissements a montré que **le x200 seul donne des réponses au moins aussi bonnes que les trois grossissements**, avec 3 fois moins d'images.

| Scénario | Images | Durée | Énergie processeur | CO2e |
|---|---|---|---|---|
| 1 coquillage, 3 grossissements (mesuré) | 27 | 27 s | 0,33 Wh (+ 0,08 Wh mémoire) | 0,009 g |
| 1 coquillage, x200 seule (mesuré) | 9 | 10 s | 0,13 Wh (+ 0,03 Wh mémoire) | 0,004 g |
| 500 coquillages par an, 3 grossissements | ≈ 13 500 | ≈ 3,8 h | ≈ 164 Wh | ≈ 4,7 g |
| 500 coquillages par an, x200 seule | ≈ 4 500 | ≈ 1,4 h | ≈ 66 Wh | ≈ 1,9 g |

*Le chiffre de 500 coquillages par an est une hypothèse de travail (un musée qui identifie une dizaine de pièces par semaine) ; il se change avec l'option `--coquillages-par-an` du script.*

Pour ce coquillage, les réponses avec le x200 seul sont **identiques** à celles avec les trois grossissements, à tous les niveaux.

⇒ **Résultats :** même sur une année d'utilisation, le modèle consomme **≈ 0,16 kWh** avec les trois grossissements et **≈ 0,07 kWh** avec le x200 seul. À titre de comparaison, le simple fait de laisser allumé le poste de l'agent (écran compris, ≈ 30 W) pendant une journée de 8 h consomme ≈ 240 Wh, soit plus qu'une année et demie de prédictions (plus de trois ans et demi en x200 seule).

⇒ **On remarque** que passer au x200 seul divise l'énergie du modèle par **2,5** (et non 3 : une partie du coût ne dépend pas du nombre d'images, comme la mise en route du calcul), mais que l'enjeu principal de cette réduction n'est pas là : il est dans le temps de prise de vue au microscope et dans le volume de photos à stocker et transférer (voir `reports/reponses_questions_sujet.md`).

### 4ème piste importante : le cycle de vie complet

Nous avons repris chaque étape de la vie de la solution, de la prise de vue jusqu'à la fin d'utilisation, et estimé où se situe l'impact.

| Étape | Ce qui consomme | Ordre de grandeur | Ce que nous avons fait / proposons |
|---|---|---|---|
| **1. Acquisition** | microscope, appareil photo, éclairage, temps de l'opérateur | dominant côté terrain (non mesuré) | x200 seule : 3 fois moins de photos par coquillage |
| **2. Stockage et transfert** | 28,6 Go d'images TIFF (train) + 7,8 Go (jury), copies multiples (clés USB, portables, bucket) | plusieurs dizaines de Go dupliqués | le modèle n'a besoin que du centre de l'image (1024 px réduit à 448 px) : voir recommandations |
| **3. Pré-entraînement de DINOv2** | fait une fois par Meta | 9,7 MWh, 3,7 t CO2e (ViT-g) | réutilisé gelé, coût amorti sur tous ses utilisateurs |
| **4. Développement** | 3 portables pendant 3 jours, nombreux recalculs | ≈ 1,8 kWh | cache d'embeddings, petits modèles, CPU |
| **5. Entraînement final** | embeddings (une fois) + 15 régressions | ≈ 12 Wh (0,35 g CO2e) | aucune carte graphique |
| **6. Déploiement** | image Docker (PyTorch CPU + DINOv2) téléchargée une fois | 2,1 Go (image de développement mesurée ; l'image du jury, sans Jupyter ni git, est un peu plus légère) | version CPU de PyTorch (pas la version GPU de plusieurs Go), fonctionne hors ligne |
| **7. Utilisation** | prédictions au musée | ≈ 0,07 à 0,16 kWh par an (2 à 5 g CO2e) | x200 seule, pas de serveur ni de cloud |
| **8. Mise à jour** | ajout de nouvelles espèces | 6 s et 0,08 Wh par réentraînement des régressions | seules les nouvelles images passent dans DINOv2, le reste est relu dans le cache |
| **9. Matériel** | fabrication du portable ou du poste du musée | ≈ 114 kg CO2e de fabrication pour un portable (ADEME, sur 156 kg sur toute sa vie) | aucun matériel neuf : la solution tourne sur un ordinateur existant |
| **10. Fin de vie** | données et matériel | | garder une seule copie d'archive des images brutes, supprimer les doublons ; le modèle (2,7 Mo) et le cache (1,8 Mo) se conservent sans coût |

⇒ **Résultats :** à l'échelle de notre solution, **l'électricité consommée par le modèle est négligeable**. Un seul ordinateur portable représente ≈ 114 kg CO2e rien que pour sa fabrication, c'est-à-dire autant que **des dizaines de milliers d'années** de prédictions au musée selon notre scénario. Les vrais leviers sont donc :

- **ne pas acheter de matériel** (pas de GPU, pas de serveur) : notre modèle tourne en quelques secondes sur un portable ordinaire, c'est une conséquence directe du choix d'un modèle gelé + régression logistique ;
- **réduire le nombre de photos** (x200 seule), qui allège à la fois la prise de vue, le stockage et le transfert ;
- **limiter les copies des données** pendant le projet.

⇒ **On remarque** un écart frappant entre la taille des données et ce dont le modèle a besoin : le jeu d'entraînement pèse **≈ 28,6 Go**, alors que les 981 vecteurs DINOv2 (768 nombres en demi-précision) pèsent **1,8 Mo** dans nos caches, soit environ **15 000 fois moins** (même en ne comptant que les images micro, l'écart reste de plusieurs milliers). Une fois les embeddings calculés, le modèle peut être réentraîné, validé et amélioré sans jamais relire les images.

---

## 2. Comment nous mesurons (script `scripts/mesure_energie.py`)

Pour remplacer nos estimations par de vraies mesures, nous avons écrit un script qui rejoue chaque étape du modèle figé, **sans le modifier**, et mesure l'énergie de chacune :

| Phase | Ce qui est exécuté |
|---|---|
| repos | 15 s sans rien faire : la consommation « de fond » de la machine, retirée des autres phases |
| chargement | chargement de DINOv2 en mémoire |
| classifieurs | réentraînement des 15 régressions logistiques à partir du cache (le modèle figé n'est pas réécrit) |
| prediction_3gross | prédiction complète d'un coquillage avec toutes ses images |
| prediction_x200 | prédiction du même coquillage avec ses seules images x200 |

Le script compare trois façons de compter l'énergie et garde la meilleure disponible :

- **RAPL** : le compteur d'énergie intégré au processeur (Intel et AMD récents). C'est une **vraie mesure**, mais Linux réserve souvent ce compteur à l'administrateur ;
- **CodeCarbon** (déjà dans notre environnement) : lit RAPL quand il est accessible, sinon **estime** la puissance à partir de la puissance maximale (TDP) du processeur et de sa charge ;
- **durée x TDP** : la puissance maximale du processeur pendant toute la durée, une estimation « pire cas ».

La mémoire vive n'est mesurée par aucune méthode : CodeCarbon l'estime (≈ 5 W par barrette).

Il extrapole ensuite les résultats à l'entraînement complet, à la validation et à une année d'utilisation, et écrit un petit tableau dans `data/processed/mesure_energie.csv` (aucune image n'est copiée).

**Lancement** (racine du projet, dans le conteneur, ≈ 2 minutes) :

```bash
python scripts/mesure_energie.py
```

Options utiles : `--tdp` (puissance maximale du processeur en watts, à lire sur sa fiche ; 28 W par défaut), `--individu` (coquillage utilisé, `lot03_ind1` par défaut), `--coquillages-par-an` (500 par défaut).

**Pour une vraie mesure** (facultatif) : rendre le compteur RAPL lisible, **sur la machine hôte** (hors conteneur) ; la modification est annulée au prochain redémarrage :

```bash
sudo chmod -R a+r /sys/class/powercap/intel-rapl
```

Sans cette commande, le script fonctionne quand même et indique clairement que les chiffres sont des estimations.

---

## Recommandations pour la suite

- **Si possible, relancer `mesure_energie.py` avec RAPL lisible** pour passer d'une estimation CodeCarbon à une vraie mesure du processeur (commande dans la partie 2).
- **Présenter au jury le cycle de vie plutôt que le seul chiffre du modèle** : le message important est que notre choix (modèle gelé, petit, sur CPU) évite tout achat de matériel, et que l'impact restant est dans les photos et les données.
- **Pour le musée** : recommander le x200 seul, une exécution locale (pas de cloud) et un réentraînement uniquement quand de nouvelles espèces arrivent, à partir du cache.
- **Pour les données** : après le challenge, ne garder qu'une copie d'archive des images brutes et supprimer les copies de travail (clés USB, portables, bucket).
- **Pistes non testées** pour aller plus loin : passer les images en 224 px au lieu de 448 px (≈ 4 fois moins de calcul par image, à valider sur la précision), ou quantifier DINOv2 en 8 bits. Nous ne les avons pas faites, car le modèle est figé et que le gain absolu serait de quelques dizaines de wattheures par an.

---

## Remarque sur notre analyse et nos choix

- Les **durées** de ce rapport sont mesurées, mais l'**énergie** est une estimation de CodeCarbon (≈ 45 W de processeur pendant le calcul, ≈ 10 W de mémoire), car le compteur RAPL de notre portable n'était pas lisible. Les chiffres sont donc des ordres de grandeur ; ils ne changent pas les conclusions, puisque l'écart avec le matériel ou le pré-entraînement se compte en milliers ou en millions.
- Les extrapolations (entraînement complet, une année au musée) supposent que toutes les images coûtent comme celles mesurées, et que le musée identifie 500 coquillages par an, hypothèse que nous avons choisie.
- Le chiffre du développement (≈ 1,8 kWh) est une estimation grossière (nombre d'heures et puissance moyenne supposés), donnée pour montrer qu'il dominait l'entraînement final, pas pour être précis.
- Le coût du pré-entraînement de DINOv2 concerne le plus gros modèle de la famille (ViT-g). Notre ViT-S en est dérivé ; nous ne pouvons pas lui attribuer une part précise de ce coût, ce que nous signalons plutôt que de l'inventer.
- L'impact de l'acquisition (microscope, éclairage, opérateur) n'est pas mesuré ici : nous n'avons pas accès au matériel. C'est pourtant probablement l'étape la plus coûteuse, ce qui renforce l'intérêt de réduire le nombre de photos.
- Nous avons gardé ce choix en tête depuis le début du projet : un modèle plus gros (fine-tuning de DINOv2, GPU) aurait coûté beaucoup plus à entraîner et à déployer, pour un gain incertain avec seulement 28 individus.

---

### Sources

- Oquab et al., *DINOv2: Learning Robust Visual Features without Supervision*, 2023, section 9 et tableau 14 : https://arxiv.org/abs/2304.07193
- RTE, bilan électrique 2025 (intensité carbone 19,6 g CO2/kWh, 29 g en cycle de vie) : https://analysesetdonnees.rte-france.com/en/annual-review-2025/ghg-emissions
- ADEME, *En route vers la sobriété numérique* (fabrication d'un portable : 114 kg CO2e sur 156 kg) : https://librairie.ademe.fr/ged/6555/guide-en-route-vers-sobriete-numerique-202209.pdf
- CodeCarbon, méthodologie (RAPL, estimation par TDP, RAM) : https://docs.codecarbon.io/latest/explanation/methodology/
