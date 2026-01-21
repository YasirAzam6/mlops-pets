from kfp import dsl
from kfp.dsl import Input, Model, Artifact

BASE_IMAGE = (
    "image-registry.openshift-image-registry.svc:5000/"
    "redhat-ods-applications/s2i-generic-data-science-notebook:2025.2"
)


@dsl.component(base_image=BASE_IMAGE)
def save_onnx_to_minio(
    s3_endpoint: str,
    models_bucket: str,
    model_prefix: str,   # example: pets/resnet18/v3/1
    onnx_model: Input[Model],
    labels: Input[Artifact],
):
    """
    Uploads:
      s3://{models_bucket}/{model_prefix}/model.onnx
      s3://{models_bucket}/{model_prefix}/labels.json
    """
    import os
    import subprocess

    try:
        import boto3  # noqa
    except Exception:
        subprocess.check_call(["python", "-m", "pip", "install", "--no-cache-dir", "boto3"])
        import boto3  # noqa

    s3 = boto3.client(
        "s3",
        endpoint_url=s3_endpoint,
        aws_access_key_id=os.environ["AWS_ACCESS_KEY_ID"],
        aws_secret_access_key=os.environ["AWS_SECRET_ACCESS_KEY"],
        region_name="us-east-1",
    )

    def upload(local_path: str, key: str):
        with open(local_path, "rb") as f:
            s3.put_object(Bucket=models_bucket, Key=key, Body=f)

    upload(onnx_model.path, f"{model_prefix}/model.onnx")
    upload(labels.path, f"{model_prefix}/labels.json")

    print("Upload complete")
    print("Uploaded model.onnx to:", f"s3://{models_bucket}/{model_prefix}/model.onnx")
    print("Uploaded labels.json to:", f"s3://{models_bucket}/{model_prefix}/labels.json")
