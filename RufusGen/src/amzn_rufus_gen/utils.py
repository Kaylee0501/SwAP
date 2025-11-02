import boto3
from pathlib import Path
from boto3.s3.transfer import TransferConfig
import io
import os
import json


TRANSFER_CONFIG = TransferConfig(
    multipart_chunksize=128 * 1024 * 1024,  # 128 MiB
    max_concurrency=8
)

def is_s3_path(path):
    return path.startswith("s3://")

def get_s3_bucket_key(path):
    ele = path.replace("s3://", "").split('/')
    bucket = ele[0]
    key = '/'.join(ele[1:])
    return bucket, key

def check_data(path):
    if not is_s3_path(path):
        return os.path.exists(path)
    else:
        bucket, key = get_s3_bucket_key(path)
        s3 = boto3.client('s3')
        response = s3.list_objects_v2(Bucket=bucket, Prefix=key, MaxKeys=1)
        return 'Contents' in response

def read_data(path):
    if not is_s3_path(path):
        with open(path) as fin:
            return [line for line in fin]
    else:
        bucket, key = get_s3_bucket_key(path)
        s3_client = boto3.client('s3')
        file_buffer = io.BytesIO()
        s3_client.download_fileobj(bucket, key, file_buffer, Config=TRANSFER_CONFIG)
        file_buffer.seek(0)
        return file_buffer

def write_data(obj, path):
    if not is_s3_path(path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, 'w') as fout:
            fout.write(obj)
    else:
        bucket, key = get_s3_bucket_key(path)
        s3_client = boto3.client('s3')
        byte_obj = io.BytesIO(obj.encode())
        try:
            s3_client.upload_fileobj(byte_obj, Bucket=bucket, Key=key, Config=TRANSFER_CONFIG)
        finally:
            byte_obj.close()

def load_data(input_path):
    data = []
    for line in read_data(input_path):
        json_obj = json.loads(line)
        data.append(json_obj)
    return data

def download_s3_folder(s3_path, local_dir=None):
    s3 = boto3.resource("s3")
    bucket_name, s3_prefix = get_s3_bucket_key(s3_path)
    bucket = s3.Bucket(bucket_name)
    transfer_config = TransferConfig(
            multipart_chunksize=128 * 1024 * 1024,
            max_concurrency=20)
    for obj in bucket.objects.filter(Prefix=s3_prefix):
        target = (
            obj.key
            if local_dir is None
            else os.path.join(local_dir, os.path.relpath(obj.key, s3_prefix))
        )
        if not os.path.exists(os.path.dirname(target)):
            os.makedirs(os.path.dirname(target))
        if obj.key[-1] == "/":
            continue
        print("try to download {} to {}".format(str(obj.key), str(target)))
        bucket.download_file(obj.key, target, Config=transfer_config)
        print("try to download {} to {}. done".format(str(obj.key), str(target)))