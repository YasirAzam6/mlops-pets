from kfp import dsl
from kfp.dsl import Input, Output, Model, Artifact

BASE_IMAGE = (
    "image-registry.openshift-image-registry.svc:5000/"
    "redhat-ods-applications/jupyter-datascience-cpu-py312-ubi9:2025.1"
)


@dsl.component(base_image=BASE_IMAGE)
def export_to_onnx(
    trained_model: Input[Model],
    onnx_model: Output[Model],
    labels: Output[Artifact],
):
    """
    Reads torch payload (state_dict + classes), rebuilds ResNet18, exports ONNX.
    Writes labels.json: {"classes": ["cat","dog"]} (ordered)
    """
    import json
    import subprocess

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

    import torch
    import torch.nn as nn
    from torchvision import models

    payload = torch.load(trained_model.path, map_location="cpu")
    classes = payload.get("classes", ["cat", "dog"])

    net = models.resnet18(weights=None)
    net.fc = nn.Linear(net.fc.in_features, 2)
    net.load_state_dict(payload["model_state_dict"])
    net.eval()

    dummy = torch.randn(1, 3, 224, 224)
    torch.onnx.export(
        net,
        dummy,
        onnx_model.path,
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=13,
    )

    with open(labels.path, "w", encoding="utf-8") as f:
        json.dump({"classes": classes}, f, indent=2)

    print("Export complete")
    print("classes:", classes)
    print("onnx_model:", onnx_model.path)
    print("labels:", labels.path)
