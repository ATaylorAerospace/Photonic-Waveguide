"""Upload prepared knowledge-base documents to S3 for Bedrock ingestion."""
import mimetypes
import os

from src.config.agent_config import KB_OUTPUT_DIR, KB_S3_BUCKET, KB_S3_PREFIX


def upload_directory(
    directory: str = KB_OUTPUT_DIR,
    bucket: str = KB_S3_BUCKET,
    prefix: str = KB_S3_PREFIX,
    client=None,
) -> list[str]:
    """Upload every file under directory to s3://bucket/prefix; return the keys.

    `client` may be any object with boto3's upload_file(filename, bucket, key,
    ExtraArgs=...) signature; by default a boto3 S3 client is created.
    """
    if not bucket:
        raise ValueError("No bucket given. Set KB_S3_BUCKET or pass bucket=...")
    if not os.path.isdir(directory):
        raise FileNotFoundError(
            f"{directory} does not exist. Run 'python -m src.knowledge_base.prepare_kb' first."
        )
    if client is None:
        import boto3
        client = boto3.client("s3")

    prefix = prefix.strip("/")
    keys = []
    for root, _, files in os.walk(directory):
        for name in sorted(files):
            path = os.path.join(root, name)
            relative = os.path.relpath(path, directory).replace(os.sep, "/")
            key = f"{prefix}/{relative}" if prefix else relative
            content_type = mimetypes.guess_type(name)[0] or "text/plain"
            client.upload_file(path, bucket, key, ExtraArgs={"ContentType": content_type})
            keys.append(key)
    return keys


if __name__ == "__main__":
    uploaded = upload_directory()
    print(f"Uploaded {len(uploaded)} documents to s3://{KB_S3_BUCKET}/{KB_S3_PREFIX}")
