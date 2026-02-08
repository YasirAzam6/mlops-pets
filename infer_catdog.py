import os
import json
import boto3
import numpy as np
import requests
from PIL import Image
import warnings

warnings.filterwarnings("ignore")

# ============================
# CONFIGURATION (EDIT HERE)
# ============================

# KServe external endpoint version 4 (accurate)
# ENDPOINT = "https://classification-model-versions-v4-ml-demo.apps.corp1ai.elm.sa"
# MODEL_NAME = "classification-model-versions-v4"
# LABELS_KEY = "pets/resnet18/ovms/classification-model-v4/1/labels.json"

# KServe external endpoint version 3 (accurate)
# ENDPOINT = "https://classification-model-versions-v3-fixed-ml-demo.apps.corp1ai.elm.sa"
# MODEL_NAME = "classification-model-versions-v3-fixed"
# LABELS_KEY = "pets/resnet18/ovms/classification-model-v3/1/labels.json"

# KServe external endpoint version 2 (NOT - accurate)
ENDPOINT = "https://classification-model-versions-v2-fixedd-ml-demo.apps.corp1ai.elm.sa"
MODEL_NAME = "classification-model-versions-v2-fixedd"
LABELS_KEY = "pets/resnet18/ovms/classification-model-v2/1/labels.json"


# MinIO config (labels)
S3_ENDPOINT = "http://minio.minio.svc.cluster.local:9000"
LABELS_BUCKET = "models"
# LABELS_KEY = "pets/resnet18/ovms/classification-model-v4/1/labels.json"



# Image to test (HARDCODED PATH)
IMAGE_PATH = "/opt/app-root/src/mlops-pets/test_images/cat.jpg"

# ImageNet normalization (must match training)
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)

# ============================
# LOAD LABELS FROM MINIO
# ============================

def load_labels_from_minio() -> list:
    s3 = boto3.client(
        "s3",
        endpoint_url=S3_ENDPOINT,
        aws_access_key_id=os.environ["AWS_ACCESS_KEY_ID"],
        aws_secret_access_key=os.environ["AWS_SECRET_ACCESS_KEY"],
        region_name="us-east-1",
    )

    obj = s3.get_object(Bucket=LABELS_BUCKET, Key=LABELS_KEY)
    data = json.loads(obj["Body"].read().decode("utf-8"))

    # Expected format: {"classes": ["cat", "dog"]}
    if isinstance(data, dict) and "classes" in data:
        return data["classes"]

    raise ValueError(f"Unsupported labels.json format: {data}")

# ============================
# IMAGE PREPROCESSING
# ============================

def preprocess(image_path: str) -> np.ndarray:
    img = Image.open(image_path).convert("RGB")
    img = img.resize((224, 224))

    x = np.asarray(img, dtype=np.float32) / 255.0
    x = np.transpose(x, (2, 0, 1))
    x = (x - MEAN) / STD
    x = np.expand_dims(x, axis=0).astype(np.float32)

    return x

# ============================
# SOFTMAX
# ============================

def softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - np.max(x))
    return e / e.sum()

# ============================
# MAIN
# ============================

def main():
    print("Using image:", IMAGE_PATH)

    labels = load_labels_from_minio()
    print("Loaded labels:", labels)

    x = preprocess(IMAGE_PATH)
    print("Preprocess -> tensor shape:", x.shape, "dtype:", x.dtype)

    payload = {
        "inputs": [
            {
                "name": "input",
                "shape": list(x.shape),
                "datatype": "FP32",
                "data": x.flatten().tolist(),
            }
        ]
    }

    url = f"{ENDPOINT}/v2/models/{MODEL_NAME}/infer"
    r = requests.post(url, json=payload, timeout=120, verify=False)

    print("HTTP:", r.status_code)
    r.raise_for_status()

    resp = r.json()

    logits = None
    for out in resp.get("outputs", []):
        if out.get("name") == "logits":
            logits = np.array(out["data"], dtype=np.float32)
            break

    if logits is None:
        raise RuntimeError("No logits found in response")

    probs = softmax(logits)

    pred_idx = int(np.argmax(probs))
    pred_label = labels[pred_idx]
    confidence = float(probs[pred_idx])

    print("logits:", logits.tolist())
    print("probs :", probs.tolist())
    print(f"PREDICTION: {pred_label} (confidence={confidence:.4f})")

if __name__ == "__main__":
    main()
