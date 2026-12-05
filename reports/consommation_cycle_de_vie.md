# Consommation énergétique de notre modèle et cycle de vie de la solution

*Les codeurs du dimanche, Data Challenge IA Pau 2026, thème 3 (nacre)*

> **État du document.** Les chiffres d'énergie ci-dessous sont des **estimations** (durée mesurée x puissance typique d'un processeur de portable). Ils seront remplacés par les valeurs mesurées avec `scripts/mesure_energie.py` (voir la partie 2). Les lignes à mettre à jour sont marquées **[à mesurer]**.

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

Nous avons mesuré lors de nos essais qu'une image prend **≈ 0,9 seconde** sur le processeur du portable (lecture du fichier TIFF, recadrage, passage dans DINOv2). Les régressions logistiques sont négligeables à côté (quelques millisecondes par image).

Un processeur de portable consomme typiquement entre 15 et 35 W quand tous ses cœurs travaillent. En prenant **25 W** comme ordre de grandeur :

- énergie par image ≈ 0,9 s x 25 W ≈ **22 J ≈ 0,006 Wh** **[à mesurer]**

⇒ **Résultat :** tout le reste du calcul découle de ce chiffre, car le coût de notre solution est presque entièrement proportionnel au nombre d'images passées dans DINOv2.

### 2ème piste importante : l'entraînement

| Étape | Ce qui est calculé | Durée | Énergie (estimation) | CO2e (France) |
|---|---|---|---|---|
| Embeddings DINOv2 du jeu d'entraînement (une seule fois) | 981 images micro | ≈ 15 min | ≈ 6 Wh **[à mesurer]** | ≈ 0,2 g |
| 15 régressions logistiques | à partir du cache | quelques secondes | < 0,1 Wh **[à mesurer]** | < 0,01 g |
| Validation complète (chaque individu mis de côté, 27 fois) | à partir du cache | ≈ 1 à 2 min | ≈ 0,5 Wh **[à mesurer]** | ≈ 0,01 g |

*CO2e calculé avec l'intensité carbone de l'électricité française en 2025 : 29 g CO2e/kWh en cycle de vie (RTE, bilan électrique 2025 ; 19,6 g pour la seule production).*

⇒ **Résultats :** entraîner notre modèle final coûte **de l'ordre de 6 Wh**, soit à peu près la moitié de la recharge d'un smartphone. Le pré-entraînement de DINOv2 (9,7 MWh) représente **plus d'un million de fois** cette énergie : c'est en réutilisant un modèle existant plutôt qu'en entraînant le nôtre que nous avons fait l'économie la plus importante.

⇒ **On remarque** que l'énergie dépensée pendant le **développement** dépasse largement celle de l'entraînement final. Pendant ces trois jours, nous avons recalculé des embeddings de nombreuses fois (versions en gris, images perturbées pour la robustesse, ResNet50 du collègue, plusieurs tailles d'image), et surtout nos trois ordinateurs sont restés allumés des dizaines d'heures. En ordre de grandeur : 3 portables x 30 h x 20 W ≈ **1,8 kWh**, soit **300 fois** l'entraînement final. Le cache d'embeddings a été notre meilleur levier de sobriété en développement : chaque nouvelle analyse relit les vecteurs au lieu de repasser les 28 Go d'images dans le réseau.

### 3ème piste importante : l'utilisation au musée

Un coquillage du jeu d'entraînement a en moyenne **≈ 36 images micro** (≈ 12 zones x 3 grossissements). Notre étude des grossissements a montré que **le x200 seul donne des réponses au moins aussi bonnes que les trois grossissements**, avec 3 fois moins d'images.

| Scénario | Images | Durée | Énergie (estimation) | CO2e |
|---|---|---|---|---|
| 1 coquillage, 3 grossissements | ≈ 36 | ≈ 33 s | ≈ 0,22 Wh **[à mesurer]** | ≈ 0,006 g |
| 1 coquillage, x200 seule | ≈ 12 | ≈ 11 s | ≈ 0,07 Wh **[à mesurer]** | ≈ 0,002 g |
| 500 coquillages par an, 3 grossissements | ≈ 18 000 | ≈ 4,5 h | ≈ 110 Wh | ≈ 3 g |
| 500 coquillages par an, x200 seule | ≈ 6 000 | ≈ 1,5 h | ≈ 37 Wh | ≈ 1 g |

*Le chiffre de 500 coquillages par an est une hypothèse de travail (un musée qui identifie une dizaine de pièces par semaine) ; il se change avec l'option `--coquillages-par-an` du script.*

⇒ **Résultats :** même sur une année d'utilisation, le modèle consomme **moins de 0,1 kWh**. À titre de comparaison, le simple fait de laisser allumé le poste de l'agent (écran compris, ≈ 30 W) pendant une journée de 8 h consomme ≈ 240 Wh, soit plus que deux ans de prédictions.

⇒ **On remarque** que passer au x200 seul divise par 3 l'énergie du modèle, mais que l'enjeu principal de cette réduction n'est pas là : il est dans le temps de prise de vue au microscope et dans le volume de photos à stocker et transférer (voir `reports/reponses_questions_sujet.md`).

### 4ème piste importante : le cycle de vie complet

Nous avons repris chaque étape de la vie de la solution, de la prise de vue jusqu'à la fin d'utilisation, et estimé où se situe l'impact.

| Étape | Ce qui consomme | Ordre de grandeur | Ce que nous avons fait / proposons |
|---|---|---|---|
| **1. Acquisition** | microscope, appareil photo, éclairage, temps de l'opérateur | dominant côté terrain (non mesuré) | x200 seule : 3 fois moins de photos par coquillage |
| **2. Stockage et transfert** | 28,6 Go d'images TIFF (train) + 7,8 Go (jury), copies multiples (clés USB, portables, bucket) | plusieurs dizaines de Go dupliqués | le modèle n'a besoin que du centre de l'image (1024 px réduit à 448 px) : voir recommandations |
| **3. Pré-entraînement de DINOv2** | fait une fois par Meta | 9,7 MWh, 3,7 t CO2e (ViT-g) | réutilisé gelé, coût amorti sur tous ses utilisateurs |
| **4. Développement** | 3 portables pendant 3 jours, nombreux recalculs | ≈ 1,8 kWh | cache d'embeddings, petits modèles, CPU |
| **5. Entraînement final** | embeddings (une fois) + 15 régressions | ≈ 6 Wh | aucune carte graphique |
| **6. Déploiement** | image Docker (PyTorch CPU + DINOv2) téléchargée une fois | ≈ 1 à 2 Go **[à mesurer : `docker image ls`]** | version CPU de PyTorch (pas la version GPU de plusieurs Go), fonctionne hors ligne |
| **7. Utilisation** | prédictions au musée | < 0,1 kWh par an | x200 seule, pas de serveur ni de cloud |
| **8. Mise à jour** | ajout de nouvelles espèces | quelques secondes de calcul par réentraînement | seules les nouvelles images passent dans DINOv2, le reste est relu dans le cache |
| **9. Matériel** | fabrication du portable ou du poste du musée | ≈ 114 kg CO2e de fabrication pour un portable (ADEME, sur 156 kg sur toute sa vie) | aucun matériel neuf : la solution tourne sur un ordinateur existant |
| **10. Fin de vie** | données et matériel | | garder une seule copie d'archive des images brutes, supprimer les doublons ; le modèle (2,7 Mo) et le cache (≈ 1,5 Mo) se conservent sans coût |

⇒ **Résultats :** à l'échelle de notre solution, **l'électricité consommée par le modèle est négligeable**. Un seul ordinateur portable représente ≈ 114 kg CO2e rien que pour sa fabrication, c'est-à-dire autant que **des dizaines de milliers d'années** de prédictions au musée selon notre scénario. Les vrais leviers sont donc :

- **ne pas acheter de matériel** (pas de GPU, pas de serveur) : notre modèle tourne en quelques secondes sur un portable ordinaire, c'est une conséquence directe du choix d'un modèle gelé + régression logistique ;
- **réduire le nombre de photos** (x200 seule), qui allège à la fois la prise de vue, le stockage et le transfert ;
- **limiter les copies des données** pendant le projet.

⇒ **On remarque** un écart frappant entre la taille des données et ce dont le modèle a besoin : le jeu d'entraînement pèse **≈ 28,6 Go**, alors que les 981 vecteurs DINOv2 (768 nombres en demi-précision) pèsent **≈ 1,5 Mo**, soit environ **20 000 fois moins** (même en ne comptant que les images micro, l'écart reste de plusieurs milliers). Une fois les embeddings calculés, le modèle peut être réentraîné, validé et amélioré sans jamais relire les images.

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

- **Lancer `mesure_energie.py`** une fois (si possible avec RAPL lisible) et remplacer les valeurs **[à mesurer]** de ce rapport. Noter aussi la taille de l'image Docker du jury (`docker image ls`).
- **Présenter au jury le cycle de vie plutôt que le seul chiffre du modèle** : le message important est que notre choix (modèle gelé, petit, sur CPU) évite tout achat de matériel, et que l'impact restant est dans les photos et les données.
- **Pour le musée** : recommander le x200 seul, une exécution locale (pas de cloud) et un réentraînement uniquement quand de nouvelles espèces arrivent, à partir du cache.
- **Pour les données** : après le challenge, ne garder qu'une copie d'archive des images brutes et supprimer les copies de travail (clés USB, portables, bucket).
- **Pistes non testées** pour aller plus loin : passer les images en 224 px au lieu de 448 px (≈ 4 fois moins de calcul par image, à valider sur la précision), ou quantifier DINOv2 en 8 bits. Nous ne les avons pas faites, car le modèle est figé et que le gain absolu serait de quelques wattheures par an.

---

## Remarque sur notre analyse et nos choix

- Les chiffres de ce rapport sont pour l'instant des **ordres de grandeur**. La durée par image (0,9 s) est mesurée, la puissance (25 W) est une hypothèse typique d'un portable. Le script permet de les vérifier.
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
