# Les-codeurs-du-dimanche

Projet pour le data challenge de l'association **IA Pau**.

## Structure du projet

```text
.
├── data/
│   ├── raw/            # Données brutes du challenge (ignorées par Git)
│   └── processed/      # Données nettoyées / transformées (ignorées par Git)
├── notebooks/          # Notebooks d'exploration, prototypage et analyse
├── src/                # Code source réutilisable (prétraitement, modèles, évaluation)
│   └── __init__.py
├── .gitignore          # Exclusion des données brutes, poids de modèles et fichiers temporaires
└── README.md
```

## Démarrage rapide

1. Créer et activer un environnement Python :
   ```bash
   python -m venv .venv
   source .venv/bin/activate
   ```
2. Placer les fichiers de données du challenge dans `data/raw/`.
3. Explorer les données dans `notebooks/` et factoriser le code réutilisable dans `src/`.

> **Note Git :** Les dossiers `data/raw/`, `data/processed/`, ainsi que les formats de données et poids de modèles (`.csv`, `.parquet`, `.pt`, `.pth`, `.safetensors`, `.pkl`, `.h5`, etc.) sont exclus par le `.gitignore` afin de ne pas surcharger le dépôt.
