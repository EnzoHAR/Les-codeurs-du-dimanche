"""Vérifie que l'environnement est prêt : librairies, CPU/GPU, bucket S3.

    python scripts/check_env.py
"""

import importlib
import os
import platform

LIBS = [
    "numpy", "pandas", "sklearn", "matplotlib", "seaborn",
    "torch", "torchvision", "timm", "albumentations", "PIL",
    "boto3", "codecarbon",
]


def main() -> None:
    print(f"Python {platform.python_version()} ({platform.machine()})")
    for name in LIBS:
        mod = importlib.import_module(name)
        print(f"  ok  {name:<15} {getattr(mod, '__version__', '')}")

    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    detail = f" ({torch.cuda.get_device_name(0)})" if device == "cuda" else ""
    print(f"PyTorch device : {device}{detail}")

    if not os.getenv("S3_ENDPOINT_URL"):
        print("Bucket S3     : non configuré (lancé hors docker compose)")
        return
    try:
        from iapau.storage import BUCKET, ensure_bucket, list_files

        ensure_bucket()
        print(f"Bucket S3     : ok  s3://{BUCKET} ({len(list_files())} fichier(s))"
              f" via {os.environ['S3_ENDPOINT_URL']}")
    except Exception as exc:  # noqa: BLE001 - message clair pour l'équipe
        print(f"Bucket S3     : ÉCHEC -> {exc}")


if __name__ == "__main__":
    main()
