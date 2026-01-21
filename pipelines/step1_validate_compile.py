import os
import sys

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, REPO_ROOT)

from kfp import dsl
from kfp.compiler import Compiler
from kfp import kubernetes

from components.ingest_validate_images import ingest_validate_images


@dsl.pipeline(name="mlops-cats-dogs-validate")
def validate_pipeline():
    task = ingest_validate_images(
        s3_endpoint="http://minio.minio.svc.cluster.local:9000",
        bucket="dataset",
        prefix="pets",
        max_check_per_class=10,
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
        pipeline_func=validate_pipeline,
        package_path="mlops_cats_dogs_validate.yaml",
    )
    print("Compiled: mlops_cats_dogs_validate.yaml")
