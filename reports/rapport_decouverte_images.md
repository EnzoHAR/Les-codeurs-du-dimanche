# Analyse de découverte des images – Nacre

*Les codeurs du dimanche – Data Challenge IA Pau 2026 – samedi 5 décembre*

## Mise en contexte :

Après la découverte du CSV, nous avons regardé les images elles-mêmes, avant de construire un modèle. Lors de la découverte du CSV, nous avions vu que le lot est confondu avec la famille (par exemple, les 5 Veneridae sont tous dans le lot 11). Nous nous sommes donc posé une question simple : **les conditions de prise de vue trahissent-elles le lot, et donc la famille ?** Si c'est le cas, un modèle peut reconnaître la séance photo au lieu de la coquille.

Nous avons travaillé sur les 981 images micro, sans copier d'image, avec des scripts que nous pouvons relancer :
- `scripts/decouverte_images.py` : les métadonnées des fichiers et les coins des images
- `scripts/decouverte_images_pixels.py` : les mesures simples (lumière, couleur, netteté) et la date de chaque image
- `scripts/decouverte_images_filtres.py` : les filtres (FFT, LBP, gradients)
- `scripts/test_robustesse.py` et `scripts/dinov2_explorer.py` : le test de robustesse et DINOv2

Pour toute prédiction, nous laissons un individu de côté à chaque fois. Les 18 individus testés appartiennent aux 3 familles qui en ont au moins 2 (Haliotidae, Pteriidae, Veneridae). Si on répond toujours la famille la plus fréquente, on trouve 7 individus sur 18.

## 1ère piste importante : Que disent les fichiers ?

⇒ Résultats : les fichiers micro ne trahissent rien. Ils ont tous la même taille (2048 x 1536), sont en RGB 8 bits, et ne contiennent ni date ni réglage. En revanche, le microscope **incruste dans l'image** la date (en haut à gauche), l'objectif et une barre d'échelle (en bas). Nous gardons donc toujours le centre de l'image (1024 x 1024 px).

## 2ème piste importante : Un lot correspond-il à une séance de prise de vue ?

Nous avons lu automatiquement la date incrustée sur chaque image (979 lisibles sur 981).

⇒ Résultats : **non**, un lot n'est pas une séance.
- Il y a 13 jours de prise de vue. 18 individus sur 27 ont été photographiés sur 2 ou 3 jours, et 6 jours mélangent plusieurs lots.
- Les 3 grossissements d'une même zone sont toujours pris le même jour : l'unité de prise de vue est la zone.
- Le lot 20 est à part : il a été photographié en une seule fois, 8 mois plus tard (le 18/11), et ses images sont les moins nettes.

## 3ème piste importante : Le jour change-t-il les images ?

Pour chaque image, nous avons mesuré au centre la luminosité, le contraste, la teinte, la saturation et la netteté.

![Mesures par individu](../figures/images/mesures_par_individu.png)

⇒ Résultats : **oui, un peu.** À l'intérieur d'un même individu, le jour explique 21 % des variations de luminosité (7 % avec des jours tirés au hasard) et environ 15 % des variations de teinte (5 % au hasard). D'un jour à l'autre, l'écart typique est de 4 % de luminosité et la netteté est divisée par 1,35.

⇒ Nous remarquons que ces 6 mesures « techniques » suffisent pourtant à retrouver la famille de 16 individus sur 18. Il faut donc vérifier si un modèle apprend la coquille ou la séance.

## 4ème piste importante : Ce que voient les filtres classiques

![Spectre par famille](../figures/images/spectre_par_famille.png)

⇒ Résultats : la FFT fait ressortir de vraies tailles de motifs, par exemple un pic vers 4 à 5 µm chez les Haliotidae (les plaquettes de nacre). Les motifs de 3 à 12 µm dépendent de la famille et presque pas du jour. En revanche, les détails de moins de 2 µm (le LBP fin) mesurent surtout le bruit du capteur et la mise au point. Avec la texture seule, en niveaux de gris, nous retrouvons aussi 16 individus sur 18.

## 5ème piste importante : Test de robustesse (« un autre jour »)

Nous avons modifié les images avec des écarts de la **taille mesurée entre deux vrais jours** (lumière, teinte, flou, bruit), puis nous avons regardé si le modèle donnait toujours la bonne famille.

![Robustesse des modèles simples](../figures/images/robustesse.png)

![Robustesse de DINOv2](../figures/images/dinov2_robustesse.png)

| Modèle | Images originales | « Autre jour » (écart réel) | « Autre jour » (écart doublé) |
|---|---|---|---|
| Couleur (6 mesures) | 16 / 18 | 11 / 18 | 9 / 18 |
| Texture (filtres) | 16 / 18 | 11 / 18 | 9 / 18 |
| DINOv2 en couleur | 17 / 18 | 16 / 18 | 15 / 18 |

⇒ Résultats :
- Les modèles simples sont fragiles et **poussés vers une famille**. Une image plus claire devient « Pteriidae », une image plus bleue ou plus sombre devient « Veneridae », et une image floue devient « Haliotidae ».
- DINOv2 (réseau pré-entraîné, utilisé tel quel avec une simple régression logistique) ne bouge presque pas.

![Carte t-SNE DINOv2](../figures/images/dinov2_tsne.png)

⇒ Nous remarquons que DINOv2 regroupe surtout les images par famille. Il voit tout de même un peu la séance : l'image la plus proche, chez un autre individu, est du même jour dans 22 % des cas (8 % au hasard). Mais une partie de cet écart vient du fait que le même jour réunit souvent la même famille.

## Recommandations pour la suite :

- Toujours valider en laissant un individu de côté, et tester la robustesse avec ces modifications calibrées : c'est notre banc d'essai commun.
- Partir de DINOv2 en couleur, gelé, avec un classifieur simple. C'est sobre (CPU, environ 0,4 s par image), robuste et suffisant.
- Ne jamais utiliser les mesures de lumière, de couleur ou de netteté comme seules variables. Si nous entraînons un modèle, ajouter à l'entraînement des copies avec ces variations (augmentation de données).
- Rester prudents sur le lot 20, qui forme une séance à part, et sur le jeu du jury, qui aura peut-être ses propres séances.

## Remarque sur notre analyse et nos choix :

Nous n'avons que 18 individus dans 3 familles pour ces tests : les chiffres donnent une tendance, pas une précision. Notre flou artificiel enlève aussi le bruit du capteur, il est donc un peu plus sévère qu'une vraie mise au point ratée. Enfin, une de nos hypothèses était fausse : nous pensions qu'un lot correspondait à une séance. C'est en vérifiant date par date que nous l'avons corrigée.
