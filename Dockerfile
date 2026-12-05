# syntax=docker/dockerfile:1.7
# =============================================================================
# Data Challenge IA Pau 2026 — Les codeurs du dimanche
#
#   base  : Python + toutes les librairies (commune à tout le monde)
#   dev   : base + outils de dev (Jupyter, ruff, pytest)  -> pour coder au quotidien
#   final : base + le code du projet                      -> l'image à rendre au jury
#
# CPU par défaut. Pour une machine avec GPU NVIDIA :
#   docker build --build-arg TORCH_INDEX_URL=https://download.pytorch.org/whl/cu128 ...
# =============================================================================

ARG PYTHON_IMAGE=python:3.12.16-slim-bookworm

# -----------------------------------------------------------------------------
FROM ${PYTHON_IMAGE} AS base

# Index PyTorch : "cpu" (léger, ~800 Mo) ou "cu128" (GPU NVIDIA, plusieurs Go)
ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONPATH=/workspace/src \
    NO_ALBUMENTATIONS_UPDATE=1

# Pas de paquets système : albumentations utilise opencv-python-headless,
# autonome (si quelqu'un installe "opencv-python", il faudra ajouter libgl1).

WORKDIR /workspace

# PyTorch d'abord (couche la plus lourde, rarement modifiée -> bien mise en cache)
COPY requirements-torch.txt .
RUN pip install --index-url ${TORCH_INDEX_URL} --extra-index-url https://pypi.org/simple \
        -r requirements-torch.txt

COPY requirements.txt .
RUN pip install -r requirements.txt

# Utilisateur non-root (UID 1000 = l'utilisateur par défaut sous Linux/WSL,
# évite les fichiers appartenant à root dans le dossier du projet)
ARG USERNAME=dev
ARG USER_UID=1000
RUN useradd --create-home --uid ${USER_UID} --shell /bin/bash ${USERNAME} \
 && chown ${USERNAME}:${USERNAME} /workspace

# -----------------------------------------------------------------------------
FROM base AS dev

COPY requirements-dev.txt .
RUN pip install -r requirements-dev.txt \
 && apt-get update \
 && apt-get install -y --no-install-recommends git \
 && rm -rf /var/lib/apt/lists/*

USER dev
# Kernel Jupyter nommé comme dans le setup de l'équipe
RUN python -m ipykernel install --user --name=ia-pau-2026 --display-name="Python (Les codeurs du dimanche)"

EXPOSE 8888
CMD ["jupyter", "lab", "--ip=0.0.0.0", "--port=8888", "--no-browser", \
     "--ServerApp.token=", "--ServerApp.root_dir=/workspace"]

# -----------------------------------------------------------------------------
FROM base AS final

COPY --chown=dev:dev src/ ./src/
COPY --chown=dev:dev scripts/ ./scripts/
COPY --chown=dev:dev models/ ./models/
USER dev

# À remplacer par le point d'entrée réel de la solution (prédiction, appli, ...)
CMD ["python", "scripts/check_env.py"]
