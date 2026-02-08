import os
import sys

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, REPO_ROOT)

from kfp import dsl
from kfp.compiler import Compiler
from kfp import kubernetes

from components.train_cats_dogs import train_cats_dogs
from components.export_to_onnx import export_to_onnx
from components.save_onnx_to_minio import save_onnx_to_minio


@dsl.pipeline(name="mlops-cats-dogs-train-export-upload-v3")
def train_export_upload_pipeline():
    train = train_cats_dogs(
        s3_endpoint="http://minio.minio.svc.cluster.local:9000",
        dataset_bucket="dataset",
        dataset_prefix="pets",
        epochs=10,
        batch_size=32,
        lr=0.0003,
    )

    export = export_to_onnx(
        trained_model=train.outputs["model"],
    )

    upload = save_onnx_to_minio(
        s3_endpoint="http://minio.minio.svc.cluster.local:9000",
        models_bucket="models",
        model_prefix="pets/resnet18/ovms/classification-model-v4",
        onnx_model=export.outputs["onnx_model"],
        labels=export.outputs["labels"],
    )

    for t in [train, upload]:
        kubernetes.use_secret_as_env(
            task=t,
            secret_name="minio-connection",
            secret_key_to_env={
                "AWS_ACCESS_KEY_ID": "AWS_ACCESS_KEY_ID",
                "AWS_SECRET_ACCESS_KEY": "AWS_SECRET_ACCESS_KEY",
            },
        )


if __name__ == "__main__":
    Compiler().compile(
        pipeline_func=train_export_upload_pipeline,
        package_path="mlops_cats_dogs_train_export_upload_v3.yaml",
    )
    print("Compiled: mlops_cats_dogs_train_export_upload_v3.yaml")
