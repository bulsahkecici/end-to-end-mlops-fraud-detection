"""Create the MLflow artifact bucket and prove that credentials are enforced."""

import os

import boto3
from botocore import UNSIGNED
from botocore.config import Config
from botocore.exceptions import ClientError


def main() -> None:
    bucket = os.environ["MLFLOW_ARTIFACT_BUCKET"]
    endpoint = os.environ["MLFLOW_S3_ENDPOINT_URL"]
    client = boto3.client("s3", endpoint_url=endpoint)
    try:
        client.head_bucket(Bucket=bucket)
    except ClientError as exc:
        if exc.response["ResponseMetadata"]["HTTPStatusCode"] != 404:
            raise
        client.create_bucket(Bucket=bucket)

    anonymous = boto3.client("s3", endpoint_url=endpoint, config=Config(signature_version=UNSIGNED))
    try:
        anonymous.list_objects_v2(Bucket=bucket)
    except ClientError as exc:
        if exc.response["ResponseMetadata"]["HTTPStatusCode"] != 403:
            raise
    else:
        raise SystemExit("object store accepted an unauthenticated request")
    print(f"bucket {bucket} is ready; anonymous access is denied")


if __name__ == "__main__":
    main()
