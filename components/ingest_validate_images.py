from kfp import dsl

BASE_IMAGE = (
    "image-registry.openshift-image-registry.svc:5000/"
    "redhat-ods-applications/jupyter-datascience-cpu-py312-ubi9:2025.1"
)


@dsl.component(base_image=BASE_IMAGE)
def ingest_validate_images(
    s3_endpoint: str,
    bucket: str = "dataset",
    prefix: str = "pets",
    max_check_per_class: int = 10,
) -> str:
    """
    Validates that an ImageFolder-style dataset exists in MinIO:

      {bucket}/{prefix}/train/cat/*
      {bucket}/{prefix}/train/dog/*
      {bucket}/{prefix}/val/cat/*
      {bucket}/{prefix}/val/dog/*

    It also downloads a small sample and tries to open images to confirm validity.
    Returns a short summary string.
    """
    import os
    import io
    import subprocess

    # boto3
    try:
        import boto3  # noqa
    except Exception:
        subprocess.check_call(["python", "-m", "pip", "install", "--no-cache-dir", "boto3"])
        import boto3  # noqa

    # Pillow
    try:
        from PIL import Image  # noqa
    except Exception:
        subprocess.check_call(["python", "-m", "pip", "install", "--no-cache-dir", "Pillow"])
        from PIL import Image  # noqa

    s3 = boto3.client(
        "s3",
        endpoint_url=s3_endpoint,
        aws_access_key_id=os.environ.get("AWS_ACCESS_KEY_ID"),
        aws_secret_access_key=os.environ.get("AWS_SECRET_ACCESS_KEY"),
        region_name="us-east-1",
    )

    required = [
        f"{prefix}/train/cat/",
        f"{prefix}/train/dog/",
        f"{prefix}/val/cat/",
        f"{prefix}/val/dog/",
    ]

    def list_keys(pfx: str, limit: int | None = None) -> list[str]:
        keys: list[str] = []
        token = None
        while True:
            kwargs = dict(Bucket=bucket, Prefix=pfx, MaxKeys=1000)
            if token:
                kwargs["ContinuationToken"] = token
            resp = s3.list_objects_v2(**kwargs)
            for obj in resp.get("Contents", []):
                k = obj["Key"]
                if k.endswith("/"):
                    continue
                keys.append(k)
                if limit is not None and len(keys) >= limit:
                    return keys
            if not resp.get("IsTruncated"):
                break
            token = resp.get("NextContinuationToken")
        return keys

    counts = {}
    for pfx in required:
        keys = list_keys(pfx)
        counts[pfx] = len(keys)

    # Basic checks
    for pfx in required:
        if counts[pfx] == 0:
            raise RuntimeError(f"Validation failed. No files found under: s3://{bucket}/{pfx}")

    # Sample check: download a few images and open them
    checked = 0
    for pfx in required:
        keys = list_keys(pfx, limit=max_check_per_class)
        for key in keys:
            obj = s3.get_object(Bucket=bucket, Key=key)
            data = obj["Body"].read()
            try:
                img = Image.open(io.BytesIO(data)).convert("RGB")
                _ = img.size
            except Exception as e:
                raise RuntimeError(f"Invalid image file: s3://{bucket}/{key} error={e}") from e
            checked += 1

    summary = (
        "Dataset validation OK. "
        f"Counts: train/cat={counts[f'{prefix}/train/cat/']}, "
        f"train/dog={counts[f'{prefix}/train/dog/']}, "
        f"val/cat={counts[f'{prefix}/val/cat/']}, "
        f"val/dog={counts[f'{prefix}/val/dog/']}. "
        f"Sampled and opened {checked} images."
    )
    print(summary)
    return summary
