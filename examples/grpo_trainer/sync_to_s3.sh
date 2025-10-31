#!/bin/bash

# Simple S3 upload script for verl code using s5cmd
# Usage: bash sync_to_s3.sh

set -e

# Set AWS profile for Greenland
export AWS_DEFAULT_PROFILE=greenland
export AWS_PROFILE=greenland
export AWS_DEFAULT_REGION=us-east-1

# S3 destination
S3_BUCKET="s3://shopqa-users/kayleexl/final_verl_code/"
SOURCE_DIR="/root/code/verl/"

echo "=== Starting S3 upload ==="
echo "Source: ${SOURCE_DIR}"
echo "Destination: ${S3_BUCKET}"
echo "AWS Profile: ${AWS_PROFILE}"

# Check if s5cmd is available
if ! command -v s5cmd &> /dev/null; then
    echo "Error: s5cmd not found. Please install s5cmd first."
    exit 1
fi

# Check AWS credentials
echo "Checking AWS credentials..."
aws sts get-caller-identity --profile greenland

# Upload all files to S3
echo "Uploading code to S3..."
s5cmd --endpoint-url https://s3.us-east-1.amazonaws.com sync "${SOURCE_DIR}" "${S3_BUCKET}"

echo "=== S3 upload completed successfully ==="
echo "Location: ${S3_BUCKET}"

# List uploaded files
echo "=== Uploaded files ==="
s5cmd ls "${S3_BUCKET}" --recursive | head -10