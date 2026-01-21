import os
import sys

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, REPO_ROOT)

from kfp import dsl
from kfp.compiler import Compiler
from kfp import kubernetes

from components.train_cats_dogs import train_cats_dogs


@dsl.pipeline(name="mlops-cats-dogs-train")
def train_pipeline():
    task = train_cats_dogs(
        s3_endpoint="http://minio.minio.svc.cluster.local:9000",
        dataset_bucket="dataset",
        dataset_prefix="pets",
        epochs=10,
        batch_size=32,
        lr=0.0003,
    )

    kubernetes.use_secret_as_env(
        task=task,
        secret_name="minio-connection",
        secret_key_to_env={
            "AWS_ACCESS_KEY_ID": "AWS_ACCESS_KEY_ID",
            "AWS_SECRET_ACCESS_KEY": "AWS_SECRET_ACCESS_KEY",
        },
    )


if __name__ == "__main__":
    Compiler().compile(
        pipeline_func=train_pipeline,
        package_path="mlops_cats_dogs_train.yaml",
    )
    print("Compiled: mlops_cats_dogs_train.yaml")
