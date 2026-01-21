from kfp import dsl
from kfp.dsl import Output, Model, Metrics

BASE_IMAGE = (
    "image-registry.openshift-image-registry.svc:5000/"
    "redhat-ods-applications/jupyter-datascience-cpu-py312-ubi9:2025.1"
)


@dsl.component(base_image=BASE_IMAGE)
def train_cats_dogs(
    s3_endpoint: str,
    dataset_bucket: str = "dataset",
    dataset_prefix: str = "pets",
    epochs: int = 10,
    batch_size: int = 32,
    lr: float = 0.0003,
    model: Output[Model] = None,
    metrics: Output[Metrics] = None,
):
    """
    Downloads dataset from MinIO, trains a simple ResNet18 classifier (2 classes),
    and saves a torch payload with:
      - model_state_dict
      - classes (ImageFolder order)
    """
    import os
    import subprocess
    from pathlib import Path

    # boto3
    try:
        import boto3  # noqa
    except Exception:
        subprocess.check_call(["python", "-m", "pip", "install", "--no-cache-dir", "boto3"])
        import boto3  # noqa

    # torch/torchvision CPU wheels
    def ensure_torch_cpu():
        try:
            import torch  # noqa
            import torchvision  # noqa
            return
        except Exception:
            pass

        subprocess.check_call([
            "python", "-m", "pip", "install", "--no-cache-dir",
            "--index-url", "https://download.pytorch.org/whl/cpu",
            "torch==2.4.1", "torchvision==0.19.1"
        ])

    ensure_torch_cpu()

    import boto3
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import DataLoader
    from torchvision import datasets, transforms, models as tv_models

    s3 = boto3.client(
        "s3",
        endpoint_url=s3_endpoint,
        aws_access_key_id=os.environ["AWS_ACCESS_KEY_ID"],
        aws_secret_access_key=os.environ["AWS_SECRET_ACCESS_KEY"],
        region_name="us-east-1",
    )

    # Download dataset locally into /tmp
    local_root = Path("/tmp/pets_data")
    train_dir = local_root / "train"
    val_dir = local_root / "val"
    train_dir.mkdir(parents=True, exist_ok=True)
    val_dir.mkdir(parents=True, exist_ok=True)

    def download_prefix(prefix: str, dest: Path) -> int:
        paginator = s3.get_paginator("list_objects_v2")
        pages = paginator.paginate(Bucket=dataset_bucket, Prefix=prefix)
        downloaded = 0
        for page in pages:
            for obj in page.get("Contents", []):
                key = obj["Key"]
                if key.endswith("/"):
                    continue
                rel = key[len(prefix):]
                out_path = dest / rel
                out_path.parent.mkdir(parents=True, exist_ok=True)
                s3.download_file(dataset_bucket, key, str(out_path))
                downloaded += 1
        return downloaded

    train_prefix = f"{dataset_prefix}/train/"
    val_prefix = f"{dataset_prefix}/val/"

    n_train = download_prefix(train_prefix, train_dir)
    n_val = download_prefix(val_prefix, val_dir)

    if n_train == 0 or n_val == 0:
        raise ValueError("Downloaded zero files. Check dataset bucket/prefix.")

    print("Downloaded train files:", n_train)
    print("Downloaded val files:", n_val)

    # Important: normalize like ImageNet because we will deploy preprocessing using same mean/std
    transform_train = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    transform_val = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    train_ds = datasets.ImageFolder(str(train_dir), transform=transform_train)
    val_ds = datasets.ImageFolder(str(val_dir), transform=transform_val)

    print("Classes:", train_ds.classes)
    print("class_to_idx:", train_ds.class_to_idx)
    print("Train samples:", len(train_ds))
    print("Val samples:", len(val_ds))

    # num_workers=0 to avoid multiprocessing issues in pipelines
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    # Use ImageNet pretrained weights for a better demo-quality classifier
    net = tv_models.resnet18(weights=tv_models.ResNet18_Weights.IMAGENET1K_V1)
    net.fc = nn.Linear(net.fc.in_features, 2)
    net = net.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(net.parameters(), lr=lr)

    def evaluate() -> float:
        net.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                logits = net(x)
                preds = torch.argmax(logits, dim=1)
                correct += (preds == y).sum().item()
                total += y.size(0)
        return correct / max(total, 1)

    for ep in range(1, epochs + 1):
        net.train()
        running_loss = 0.0

        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits = net(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item())

        val_acc = evaluate()
        print(f"Epoch {ep}/{epochs} loss={running_loss:.4f} val_acc={val_acc:.4f}")

    final_acc = evaluate()

    payload = {
        "model_state_dict": net.state_dict(),
        "classes": train_ds.classes,
    }
    torch.save(payload, model.path)

    metrics.log_metric("val_accuracy", float(final_acc))
    metrics.log_metric("epochs", float(epochs))
    metrics.log_metric("batch_size", float(batch_size))
    metrics.log_metric("lr", float(lr))

    print("Training complete")
    print({"val_accuracy": float(final_acc)})
