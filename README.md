# Les codeurs du dimanche : Data Challenge IA Pau 2026

Un seul environnement pour toute l'équipe : on code dans **VS Code** sur sa machine, et tout s'exécute **dans le conteneur Docker** (mêmes versions de Python et des librairies pour tout le monde). Le même Dockerfile sert à produire **l'image à rendre au jury** (le règlement demande « un container docker ou un repo github permettant de tester la solution »).

```
Les-codeurs-du-dimanche/
├── Dockerfile               # 3 étapes : base (librairies) / dev (Jupyter, outils) / final (rendu jury)
├── docker-compose.yml       # dev (Python) + s3 (le bucket)
├── docker-compose.gpu.yml   # option GPU NVIDIA
├── requirements*.txt        # versions figées
├── .devcontainer/           # config VS Code « Reopen in Container »
├── .env.example             # identifiants du bucket, nom de l'image -> copier en .env
├── seaweedfs/s3.json        # comptes du bucket
├── src/iapau/               # code partagé (importable partout : from iapau.storage import ...)
├── scripts/check_env.py     # vérifie librairies, CPU/GPU, bucket
├── notebooks/               # exploration
├── data/raw, data/processed # données locales (jamais dans git)
├── models/                  # modèles entraînés
└── reports/                 # figures, mesures d'énergie (codecarbon)
```

> 🆕 **Première fois ? Suivez d'abord [INSTALL.md](INSTALL.md)**, le tutoriel pas à pas avec un parcours Windows et un parcours Linux séparés. Le reste de ce README sert une fois que tout est installé.

## 1. Installation

Voir **[INSTALL.md](INSTALL.md)**. En résumé : Docker (Docker Desktop + WSL2 sous Windows, Docker Engine sous Linux), VS Code + l'extension Dev Containers, puis `cp .env.example .env` et **Dev Containers: Reopen in Container**.

Sans VS Code, la même chose en ligne de commande :

```bash
docker compose up -d --build
docker compose exec dev python scripts/check_env.py
docker compose exec dev bash          # un shell dans le conteneur
```

### GPU NVIDIA (optionnel)

Par défaut tout est en **CPU** (image plus légère, marche partout, et cohérent avec les critères de sobriété). Sur une machine avec GPU NVIDIA + NVIDIA Container Toolkit :

```bash
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up -d --build
```

Pour VS Code, ajouter `"../docker-compose.gpu.yml"` dans `dockerComposeFile` de `.devcontainer/devcontainer.json` (sur cette machine seulement).

## 2. Au quotidien

- **Coder** : dans VS Code, ouvert « in Container ». Terminal, `Run`, debug et notebooks tournent dans le conteneur. Les fichiers restent sur votre disque (le dossier est monté), donc rien n'est perdu si le conteneur s'arrête.
- **Notebooks** : dans VS Code, choisir le kernel *Python 3.12* (`/usr/local/bin/python`) ou *Python (Les codeurs du dimanche)*. Ou JupyterLab dans le navigateur :
  `docker compose exec dev jupyter lab --ip=0.0.0.0 --no-browser --ServerApp.token=` puis http://localhost:8889 (le port `JUPYTER_PORT` de `.env`)
- **Code réutilisable** : le mettre dans `src/iapau/` (pas dans les notebooks), on l'importe avec `from iapau... import ...`.
- **Ajouter une librairie** : l'ajouter **avec sa version** dans `requirements.txt`, vérifier que sa licence est OSI (règlement), puis *Dev Containers: Rebuild Container* et prévenir l'équipe. Pas de `pip install` « à la main » qui ne serait que chez vous.

### Le bucket (données)

Le service `s3` est un **SeaweedFS** : un stockage objet compatible S3, comme un bucket AWS mais local. Interface Python :

```python
from iapau.storage import upload, download, list_files, read_csv

upload("data/raw/batteries.csv")          # -> s3://iapau-data/raw/batteries.csv
list_files("raw/")
df = read_csv("raw/batteries.csv")        # lecture directe en DataFrame
download("raw/batteries.csv")             # -> data/raw/batteries.csv
```

Le contenu du bucket est conservé dans un volume Docker (`les-codeurs-du-dimanche_s3-data`), il survit aux redémarrages. `docker compose down -v` l'efface.

**Partager un bucket entre vous** : chaque machine a son propre bucket local. Pendant le challenge, une personne peut servir de « bucket de l'équipe » : les autres mettent son IP locale dans leur `.env` (`S3_ENDPOINT_URL=http://192.168.x.y:8333`), même Wi-Fi requis. Changez alors le mot de passe dans `seaweedfs/s3.json` **et** `.env`.

> Règlement : les données du challenge ne doivent pas sortir du challenge. Ne pas les mettre sur un bucket cloud public ni dans git (`data/` est ignoré par git et par le build Docker).

### Mesurer l'énergie (3 critères sur 9 sont environnementaux)

```python
from codecarbon import EmissionsTracker

with EmissionsTracker(project_name="entrainement-v1"):   # écrit dans reports/emissions.csv
    model.fit(X_train, y_train)
```

Garder une ligne par expérience : c'est ce qui permettra de montrer au jury le compromis précision / énergie.

## 3. Partager l'image avec l'équipe

Trois façons, de la plus recommandée à la plus dépannage :

1. **Partager le dossier (repo Git), chacun build.** Les versions étant figées, tout le monde obtient le même environnement. C'est aussi la forme la plus simple pour le rendu final.
2. **Registry GitHub (ghcr.io), privé.** Une personne build et pousse, les autres tirent l'image sans la reconstruire :
   ```bash
   # dans .env : IMAGE_NAME=ghcr.io/<compte-github>/les-codeurs-du-dimanche-dev
   echo <TOKEN_GITHUB> | docker login ghcr.io -u <compte-github> --password-stdin   # token avec write:packages
   docker compose build dev && docker compose push dev
   # les autres :
   docker compose pull dev && docker compose up -d
   ```
3. **Fichier (clé USB, sans internet sur place)** :
   ```bash
   docker save les-codeurs-du-dimanche/dev:latest | gzip > lcdd-dev.tar.gz
   docker load < lcdd-dev.tar.gz
   ```

## 4. Le rendu final

L'étape `final` du Dockerfile copie `src/`, `scripts/` et `models/` dans l'image, sans Jupyter ni données.

```bash
docker build --target final -t les-codeurs-du-dimanche/solution:1.0 .
docker run --rm les-codeurs-du-dimanche/solution:1.0
```

À faire avant le rendu : remplacer le `CMD` de l'étape `final` par le vrai point d'entrée (script de prédiction ou appli du prototype), et tester l'image sur une machine qui n'a jamais servi au dev.

## Dépannage

| Problème | Solution |
|---|---|
| `Bucket S3 : ÉCHEC ... InvalidAccessKeyId` | Les identifiants de `.env` et `seaweedfs/s3.json` doivent être identiques, puis `docker compose up -d`. |
| `port is already allocated` | Changer `JUPYTER_PORT` ou `S3_PORT` dans `.env` (ex. `JUPYTER_PORT=8890`). |
| Tout recommencer de zéro | Voir [INSTALL.md › Tout supprimer et recommencer](INSTALL.md#tout-supprimer-et-recommencer). |
| Fichiers créés appartenant à `root` (Linux) | L'image utilise l'UID 1000 ; si votre UID est différent (`id -u`), ajouter `USER_UID: <votre uid>` dans `build.args`. |
| Le DataLoader plante avec `num_workers > 0` | Augmenter `shm_size` dans `docker-compose.yml`. |
