import os
import json
import argparse
import boto3
import numpy as np
import requests
from PIL import Image

DEFAULT_ENDPOINT = "https://catdogclassificationdeployment-ml-demo.apps.corp1ai.elm.sa"
DEFAULT_MODEL_NAME = "catdogclassificationdeployment"

S3_ENDPOINT = "http://minio.minio.svc.cluster.local:9000"
LABELS_BUCKET = "models"
LABELS_KEY = "pets/resnet18/v3/1/labels.json"

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)


def load_labels_from_minio() -> list:
    s3 = boto3.client(
        "s3",
        endpoint_url=S3_ENDPOINT,
        aws_access_key_id=os.environ["AWS_ACCESS_KEY_ID"],
        aws_secret_access_key=os.environ["AWS_SECRET_ACCESS_KEY"],
        region_name="us-east-1",
    )

    obj = s3.get_object(Bucket=LABELS_BUCKET, Key=LABELS_KEY)
    payload = obj["Body"].read().decode("utf-8")
    data = json.loads(payload)

    if isinstance(data, dict):
        for k in ["classes", "labels", "class_names"]:
            if k in data and isinstance(data[k], list):
                return data[k]
        raise ValueError(f"Unsupported labels.json dict format: {data}")

    if isinstance(data, list):
        return data

    raise ValueError(f"Unsupported labels.json format: {type(data)}")


def preprocess(image_path: str) -> np.ndarray:
    img = Image.open(image_path).convert("RGB")
    img = img.resize((224, 224))

    x = np.asarray(img, dtype=np.float32) / 255.0
    x = np.transpose(x, (2, 0, 1))
    x = (x - MEAN) / STD
    x = np.expand_dims(x, axis=0).astype(np.float32)
    return x


def softmax(logits: np.ndarray) -> np.ndarray:
    exps = np.exp(logits - np.max(logits))
    return exps / np.sum(exps)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True, help="Path to local image file")
    ap.add_argument("--endpoint", default=DEFAULT_ENDPOINT, help="External route base URL")
    ap.add_argument("--model", default=DEFAULT_MODEL_NAME, help="Model name in /v2/models/<name>")
    args = ap.parse_args()

    labels = load_labels_from_minio()
    print("Loaded labels:", labels)

    x = preprocess(args.image)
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

    url = f"{args.endpoint}/v2/models/{args.model}/infer"
    r = requests.post(url, json=payload, timeout=120, verify=False)

    print("HTTP:", r.status_code)
    r.raise_for_status()
    resp = r.json()

    out = None
    for o in resp.get("outputs", []):
        if o.get("name") == "logits":
            out = o
            break
    if out is None:
        out = resp["outputs"][0]

    logits = np.array(out["data"], dtype=np.float32).reshape(1, -1)[0]
    probs = softmax(logits)

    pred_idx = int(np.argmax(probs))
    pred_label = labels[pred_idx] if pred_idx < len(labels) else str(pred_idx)
    confidence = float(probs[pred_idx])

    print("logits:", logits.tolist())
    print("probs :", probs.tolist())
    print(f"PREDICTION: {pred_label} (confidence={confidence:.4f})")


if __name__ == "__main__":
    main()
