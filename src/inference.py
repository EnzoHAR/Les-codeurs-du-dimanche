import os
import time
import joblib
import numpy as np
from pathlib import Path
from PIL import Image

# Optionnel : suivi CO2 réel si codecarbon est installé, sinon estimation matérielle
try:
    from codecarbon import EmissionsTracker
    HAS_CODECARBON = True
except ImportError:
    HAS_CODECARBON = False

# Estimation moyenne CPU/GPU léger (~50W) et mix électrique français (~50 gCO2/kWh)
DEFAULT_POWER_WATTS = 50.0
FR_CARBON_INTENSITY_G_PER_KWH = 52.0


def load_artifacts(model_dir: str = "models"):
    """
    Charge le modèle entraîné (ex. joblib/pickle ou torch) et la liste des classes.
    Adaptez cette fonction à votre sauvegarde exacte dans models/.
    """
    model_path = Path(model_dir) / "model.joblib"
    if model_path.exists():
        bundle = joblib.load(model_path)
        return bundle["model"], bundle["classes"], bundle.get("extractor", None)
    raise FileNotFoundError(
        f"Modèle introuvable dans {model_path}. "
        "Sauvegardez votre modèle avec joblib.dump({'model': clf, 'classes': classes}, 'models/model.joblib')."
    )


def extract_image_features(image: Image.Image, extractor=None) -> np.ndarray:
    """
    Transforme une image PIL en vecteur de features.
    Si vous utilisez ResNet50d (timm) ou des stats couleur/texture, branchez-les ici.
    """
    img = image.convert("RGB").resize((224, 224))
    if extractor is not None:
        return extractor(img)
    # Fallback générique (histogramme RGB normalisé) si extractor n'est pas fourni
    arr = np.asarray(img, dtype=np.float32) / 255.0
    hist = np.concatenate([np.histogram(arr[:, :, c], bins=32, range=(0, 1))[0] for c in range(3)])
    return hist / (hist.sum() + 1e-8)


def predict_individual(
    image_paths: list[str],
    threshold: float = 0.60,
    model_dir: str = "models",
) -> dict:
    """
    Fonction unique appelée par le CLI/CMD Docker et par l'interface Gradio.
    - image_paths : liste de chemins vers 1 ou plusieurs images d'une même nacre
    - threshold : seuil de confiance en dessous duquel on renvoie 'Incertain'
    """
    if not image_paths:
        raise ValueError("Aucune image fournie pour la prédiction.")

    t0 = time.perf_counter()
    tracker = None
    if HAS_CODECARBON:
        tracker = EmissionsTracker(save_to_file=False, logging_logger=None)
        tracker.start()

    model, classes, extractor = load_artifacts(model_dir)

    per_image_probs = []
    per_image_details = []

    for path in image_paths:
        img = Image.open(path)
        feats = extract_image_features(img, extractor=extractor).reshape(1, -1)
        probs = model.predict_proba(feats)[0]
        per_image_probs.append(probs)

        top_idx = int(np.argmax(probs))
        per_image_details.append({
            "image": os.path.basename(path),
            "pred": str(classes[top_idx]),
            "confiance": round(float(probs[top_idx]), 4),
        })

    # Agrégation par individu : moyenne des probabilités sur toutes les images fournies
    agg_probs = np.mean(np.vstack(per_image_probs), axis=0)
    best_idx = int(np.argmax(agg_probs))
    best_prob = float(agg_probs[best_idx])
    best_class = str(classes[best_idx])

    final_label = best_class if best_prob >= threshold else "Incertain (confiance insuffisante)"

    elapsed_s = time.perf_counter() - t0
    if tracker is not None:
        emissions_kg = tracker.stop() or 0.0
        co2_grams = emissions_kg * 1000.0
    else:
        kwh = (DEFAULT_POWER_WATTS * elapsed_s) / 3_600_000.0
        co2_grams = kwh * FR_CARBON_INTENSITY_G_PER_KWH

    probs_dict = {str(cls): round(float(p), 4) for cls, p in zip(classes, agg_probs)}

    return {
        "prediction_individu": final_label,
        "classe_brute": best_class,
        "confiance": round(best_prob, 4),
        "seuil_applique": threshold,
        "nb_images": len(image_paths),
        "probabilites": probs_dict,
        "detail_par_image": per_image_details,
        "temps_s": round(elapsed_s, 3),
        "co2_mg": round(co2_grams * 1000.0, 4),
    }


if __name__ == "__main__":
    import argparse
    import json

    parser = argparse.ArgumentParser(description="Inférence nacre par individu")
    parser.add_argument("images", nargs="+", help="Chemin(s) des images d'un même individu")
    parser.add_argument("--threshold", type=float, default=0.60, help="Seuil