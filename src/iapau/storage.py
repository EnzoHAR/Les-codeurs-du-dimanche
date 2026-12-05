"""Accès au bucket S3 de l'équipe (SeaweedFS) depuis Python.

Exemples :
    from iapau.storage import upload, download, list_files, read_csv

    upload("data/raw/batteries.csv")                  # -> s3://iapau-data/raw/batteries.csv
    list_files("raw/")
    df = read_csv("raw/batteries.csv")                # directement en DataFrame
    download("raw/batteries.csv", "data/raw/batteries.csv")
"""

from __future__ import annotations

import io
import os
from pathlib import Path

import boto3
import pandas as pd
from botocore.exceptions import ClientError

BUCKET = os.getenv("S3_BUCKET", "iapau-data")
DATA_DIR = Path("/workspace/data")


def client():
    """Client S3 configuré par les variables d'environnement (voir .env)."""
    return boto3.client("s3", endpoint_url=os.getenv("S3_ENDPOINT_URL", "http://s3:8333"))


def ensure_bucket(bucket: str = BUCKET) -> None:
    """Crée le bucket s'il n'existe pas encore."""
    s3 = client()
    try:
        s3.head_bucket(Bucket=bucket)
    except ClientError:
        s3.create_bucket(Bucket=bucket)


def _default_key(local_path: Path) -> str:
    """data/raw/x.csv -> raw/x.csv ; autre chemin -> nom du fichier."""
    p = local_path.resolve()
    try:
        return p.relative_to(DATA_DIR).as_posix()
    except ValueError:
        return p.name


def upload(local_path: str | Path, key: str | None = None, bucket: str = BUCKET) -> str:
    local_path = Path(local_path)
    key = key or _default_key(local_path)
    ensure_bucket(bucket)
    client().upload_file(str(local_path), bucket, key)
    return f"s3://{bucket}/{key}"


def download(key: str, local_path: str | Path | None = None, bucket: str = BUCKET) -> Path:
    local_path = Path(local_path) if local_path else DATA_DIR / key
    local_path.parent.mkdir(parents=True, exist_ok=True)
    client().download_file(bucket, key, str(local_path))
    return local_path


def list_files(prefix: str = "", bucket: str = BUCKET) -> list[str]:
    keys: list[str] = []
    for page in client().get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=prefix):
        keys += [obj["Key"] for obj in page.get("Contents", [])]
    return keys


def read_csv(key: str, bucket: str = BUCKET, **kwargs) -> pd.DataFrame:
    body = client().get_object(Bucket=bucket, Key=key)["Body"].read()
    return pd.read_csv(io.BytesIO(body), **kwargs)
