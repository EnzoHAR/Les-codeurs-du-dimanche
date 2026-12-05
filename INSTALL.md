# Installation pas à pas (débutant)

Ce tutoriel part de zéro : aucune connaissance de Docker n'est nécessaire.
Compter **30 à 45 minutes** la première fois, dont 10 à 20 minutes de téléchargements.

👉 **Suivez seulement la partie de votre système** : [Windows](#partie-a--windows) ou [Linux](#partie-b--linux).
Puis tout le monde fait la [partie C](#partie-c--ouvrir-le-projet-dans-vs-code-tout-le-monde), qui est la même pour tous.

---

## Avant de commencer : 4 mots à connaître

| Mot | En clair |
|---|---|
| **Dockerfile** | La *recette* : « prends Python 3.12, installe pandas, torch… ». Elle est dans le projet. |
| **Image** | Le *plat préparé* à partir de la recette : un environnement complet, figé, identique chez tout le monde. |
| **Conteneur** | Une image *en train de tourner*. C'est là que votre code s'exécute. |
| **Docker Compose** | Lance plusieurs conteneurs ensemble d'une seule commande. Chez nous : Python + le bucket. |

**Pourquoi Docker Desktop sous Windows, et seulement Docker Engine sous Linux ?**
Les conteneurs ont besoin d'un noyau Linux. Linux en a un, il suffit donc d'installer le moteur Docker (*Docker Engine*), qui tourne en tâche de fond. Windows n'en a pas : *Docker Desktop* crée un petit Linux caché grâce à **WSL2** (le « Linux intégré » de Windows) et y fait tourner Docker. Il ajoute aussi une fenêtre de contrôle.
Docker Desktop est gratuit pour un usage étudiant ou personnel.

---

## Partie A : Windows

Prérequis : Windows 10 (version 22H2) ou Windows 11, au moins 8 Go de RAM (16 Go conseillés) et **30 Go libres** sur le disque.

### A1. Installer WSL2 (le Linux intégré à Windows)

1. Clic droit sur le menu Démarrer → **Terminal (administrateur)** (ou *Windows PowerShell (administrateur)*). Acceptez la fenêtre « Voulez-vous autoriser… ».
2. Tapez :
   ```powershell
   wsl --install
   ```
   ✅ *Attendu* : téléchargement puis installation d'**Ubuntu**, et le message « L'opération demandée a réussi. Les modifications ne seront effectives qu'après le redémarrage du système ».
3. **Redémarrez le PC.**
4. Au redémarrage, une fenêtre **Ubuntu** s'ouvre toute seule (sinon, cherchez « Ubuntu » dans le menu Démarrer). Elle demande :
   - un *nom d'utilisateur* : en minuscules, sans espace, par ex. `mariam` ;
   - un *mot de passe* : **rien ne s'affiche pendant la frappe, c'est normal.** Notez-le, il servira pour les commandes `sudo`.

**Vérifier** : dans PowerShell (pas besoin d'être administrateur cette fois) :
```powershell
wsl -l -v
```
✅ *Attendu* : une ligne `Ubuntu   Running   2` (ou `Stopped   2`). Le **2** est ce qui compte.

> ❌ Erreur « la virtualisation n'est pas activée » ou `0x80370102` : il faut activer la virtualisation dans le BIOS (option *Intel VT-x*, *Intel Virtualization Technology* ou *AMD SVM*, selon le PC). Cherchez « activer virtualisation BIOS » suivi du modèle de votre PC.
> ❌ Message demandant de mettre à jour le noyau WSL : lancez `wsl --update`.

### A2. Installer Docker Desktop

1. Téléchargez **Docker Desktop for Windows** sur https://www.docker.com/products/docker-desktop/ (bouton *Download for Windows – AMD64*, ou *ARM64* sur un PC Snapdragon).
2. Lancez l'installateur. Laissez cochée l'option **« Use WSL 2 instead of Hyper-V »**. Cliquez *OK*, puis attendez.
3. À la fin, cliquez sur **Close and log out** (ou redémarrez).
4. Ouvrez **Docker Desktop** (menu Démarrer). Acceptez les conditions. Vous pouvez passer la création de compte (*Skip*) : aucun compte n'est nécessaire.
5. Dans Docker Desktop : ⚙️ **Settings** → **Resources** → **WSL integration** → activez le bouton à côté de **Ubuntu** → **Apply & restart**.

**Vérifier** : ouvrez **Ubuntu** (menu Démarrer) et tapez :
```bash
docker --version
docker compose version
docker run hello-world
```
✅ *Attendu* : deux numéros de version, puis un texte qui contient **`Hello from Docker!`**.

> ❌ `docker: command not found` dans Ubuntu : l'étape 5 (WSL integration) n'a pas été faite, ou Docker Desktop n'est pas lancé.
> ⚠️ **Docker Desktop doit être ouvert** (icône de baleine dans la barre des tâches) chaque fois que vous travaillez sur le projet.

### A3. Installer VS Code et ses extensions

1. Téléchargez et installez **VS Code** depuis https://code.visualstudio.com/. Pendant l'installation, laissez cochée l'option **« Ajouter à PATH »**.
2. Ouvrez VS Code → icône **Extensions** à gauche (4 petits carrés) → cherchez et installez :
   - **WSL** (éditeur : Microsoft)
   - **Dev Containers** (éditeur : Microsoft)

### A4. Mettre le projet dans Ubuntu

⚠️ **Important** : le projet doit être dans Ubuntu, pas dans `C:\`. Sinon tout sera très lent.

Téléchargez `Les-codeurs-du-dimanche.zip` (par défaut, il arrive dans votre dossier *Téléchargements*). Puis, dans le terminal **Ubuntu** :

```bash
sudo apt update && sudo apt install -y unzip       # demande votre mot de passe Ubuntu
cd ~
cp /mnt/c/Users/<VotreNomWindows>/Downloads/Les-codeurs-du-dimanche.zip .
unzip Les-codeurs-du-dimanche.zip
cd Les-codeurs-du-dimanche
cp .env.example .env
code .
```

`<VotreNomWindows>` est le nom de votre dossier dans `C:\Users\`. En cas de doute, tapez `ls /mnt/c/Users/` pour le voir.

✅ *Attendu* : VS Code s'ouvre (la première fois, il installe un petit composant, ce qui prend environ 1 minute). En bas à gauche, il affiche **`WSL: Ubuntu`**.

➡️ Passez à la [partie C](#partie-c--ouvrir-le-projet-dans-vs-code-tout-le-monde).

---

## Partie B : Linux

Les commandes ci-dessous sont prévues pour **Ubuntu ou Debian** (elles marchent aussi sur Fedora). Prévoir **30 Go libres** sur le disque.

### B1. Installer Docker Engine

Ouvrez un terminal (`Ctrl+Alt+T`) et lancez :

```bash
curl -fsSL https://get.docker.com -o get-docker.sh
sudo sh get-docker.sh
```
C'est le script d'installation officiel de Docker. Il installe le moteur Docker, Docker Compose et Buildx.
✅ *Attendu* : quelques minutes de défilement, qui se terminent par un résumé `Client: Docker Engine…` / `Server: Docker Engine…`.

Activez le démarrage automatique (souvent déjà fait par le script) :
```bash
sudo systemctl enable --now docker
```

### B2. Utiliser Docker sans `sudo`

```bash
sudo usermod -aG docker $USER
```
Puis **déconnectez-vous de votre session et reconnectez-vous** (ou redémarrez). Sans ça, l'étape suivante échoue.

**Vérifier** :
```bash
docker --version
docker compose version
docker run hello-world
id -u
```
✅ *Attendu* : deux numéros de version, un texte avec **`Hello from Docker!`**, puis `1000`.

> ❌ `permission denied while trying to connect to the Docker daemon socket` : vous ne vous êtes pas reconnecté·e après B2.
> ℹ️ Si `id -u` n'affiche pas `1000`, notez le nombre affiché : il faudra l'indiquer dans `docker-compose.yml` (voir le dépannage du README).

### B3. Installer VS Code et l'extension

```bash
sudo snap install code --classic
code --install-extension ms-vscode-remote.remote-containers
```
(Sans snap : téléchargez le `.deb` sur https://code.visualstudio.com/ puis lancez `sudo apt install ./code_*.deb`.)

### B4. Récupérer le projet

Téléchargez `Les-codeurs-du-dimanche.zip` dans `~/Téléchargements` (ou `~/Downloads`), puis :
```bash
cd ~
unzip ~/Téléchargements/Les-codeurs-du-dimanche.zip
cd Les-codeurs-du-dimanche
cp .env.example .env
code .
```

➡️ Passez à la partie C.

---

## Partie C : Ouvrir le projet dans VS Code (tout le monde)

1. Dans VS Code (ouvert sur le dossier `Les-codeurs-du-dimanche`), appuyez sur **`F1`** (ou `Ctrl+Shift+P`). Tapez **`Reopen in Container`**, puis choisissez **Dev Containers: Reopen in Container**.
2. **La première fois, c'est long (5 à 15 minutes)** : Docker télécharge Python et PyTorch, puis construit l'image. Cliquez sur *show log* en bas à droite pour suivre la progression. Les fois suivantes, l'ouverture prend quelques secondes.
3. ✅ **C'est réussi quand** :
   - en bas à gauche, VS Code affiche **`Dev Container: Les codeurs du dimanche`** ;
   - le terminal du bas affiche une liste de librairies avec `ok`, puis `Bucket S3 : ok  s3://iapau-data`.

Vous pouvez relancer cette vérification à tout moment. Ouvrez un terminal (*Terminal → Nouveau terminal*) et tapez :
```bash
python scripts/check_env.py
```

### Tester avec un notebook

1. Créez `notebooks/test.ipynb` (clic droit sur `notebooks` → *Nouveau fichier*).
2. En haut à droite, cliquez sur **Select Kernel** → *Python Environments* → **Python 3.12** (`/usr/local/bin/python`).
3. Tapez `import pandas as pd, torch; print(torch.__version__)` puis `Shift+Entrée`.
   ✅ *Attendu* : `2.15.0+cpu`.

### Les jours suivants

- **Windows** : lancez Docker Desktop, ouvrez Ubuntu, puis `cd ~/Les-codeurs-du-dimanche && code .`. VS Code propose « Reopen in Container » : acceptez.
- **Linux** : `cd ~/Les-codeurs-du-dimanche && code .`, puis « Reopen in Container ».
- Pour quitter : fermez simplement VS Code. Les conteneurs s'arrêtent, et vos fichiers restent sur votre disque.

---

## Ça ne marche pas ?

| Symptôme | Solution |
|---|---|
| `Cannot connect to the Docker daemon` | Windows : ouvrez Docker Desktop et attendez que la baleine ne bouge plus. Linux : `sudo systemctl start docker`. |
| Le build s'arrête avec `no space left on device` | Libérez de l'espace disque (l'image pèse ~3 Go), puis relancez **Dev Containers: Rebuild Container**. |
| `Bucket S3 : ÉCHEC` | Vérifiez que le fichier `.env` existe bien (`ls -a` doit le montrer). Sinon : `cp .env.example .env`, puis **Dev Containers: Rebuild Container**. |
| `Bind for 0.0.0.0:8889 failed: port is already allocated` (ou 8333) | Ce port est déjà pris sur votre machine (souvent un autre Jupyter, ou une ancienne installation). Ouvrez `.env`, changez `JUPYTER_PORT=8889` en `JUPYTER_PORT=8890` (ou `S3_PORT`), puis relancez. Voir aussi [Tout supprimer et recommencer](#tout-supprimer-et-recommencer). |
| Tout est très lent (Windows) | Le projet est sans doute dans `C:\`. Refaites l'étape A4 pour le mettre dans Ubuntu. |

## Tout supprimer et recommencer

À faire dans un terminal (Ubuntu sous Windows, terminal normal sous Linux). Cela efface les conteneurs, le bucket et les images du projet. **Votre code n'est pas touché** tant que vous ne supprimez pas le dossier.

**1. Fermer VS Code**, puis aller dans le dossier du projet et tout arrêter et effacer :
```bash
cd ~/Les-codeurs-du-dimanche
docker compose down -v --rmi all --remove-orphans
```
✅ *Attendu* : des lignes `Removed` pour les conteneurs, le réseau, le volume et les images.

**2. Si vous aviez installé l'ancienne version** (dossier `docker-setup`, projet `iapau`), effacez aussi ses restes. Si vous n'avez que cette ancienne version, sautez l'étape 1 et commencez ici :
```bash
docker rm -f iapau-dev-1 iapau-s3-1
docker volume rm iapau_s3-data
docker network rm iapau_default
docker rmi iapau2026/dev:latest
```
Les messages `No such container`, `No such volume`, etc. sont normaux : cela veut dire que c'était déjà supprimé.

**3. Vider le cache de construction** (libère plusieurs Go) :
```bash
docker builder prune -af
```

**4. Supprimer le dossier** (⚠️ cela efface aussi le code et les données qu'il contient, sauvegardez d'abord ce que vous voulez garder) :
```bash
cd ~
rm -rf ~/docker-setup ~/Les-codeurs-du-dimanche
```
Puis reprenez à l'étape A4 (Windows) ou B4 (Linux).

**Vérifier qu'il ne reste rien** : `docker ps -a` et `docker volume ls` ne doivent plus rien afficher qui contienne `iapau` ou `les-codeurs`.

### Qui utilise déjà le port ?

- Linux : `sudo ss -ltnp | grep 8889`
- Windows (PowerShell) : `netstat -ano | findstr :8889`, puis le dernier nombre est l'identifiant du programme, à retrouver dans le Gestionnaire des tâches (onglet *Détails*).

Si c'est un Jupyter lancé à la main (par exemple depuis un `.venv`), fermez-le avec `Ctrl+C` dans son terminal. Sinon, changez simplement `JUPYTER_PORT` dans `.env`.

Si le problème persiste, envoyez une capture de l'erreur à l'équipe.
