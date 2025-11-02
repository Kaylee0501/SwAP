#!/bin/bash

### Build and Push to Docker Hub

# Docker Hub configuration
DOCKER_HUB_USERNAME="tree00reasoning"
DOCKER_HUB_REPO="tree-reasoning"
DOCKER_IMAGE_TAG="vllm-0.8.4"  # You can change this version tag
Dockerfile=Dockerfile.vllm

# Login to Docker Hub (you'll be prompted for password)
echo "Logging in to Docker Hub..."
docker login --username $DOCKER_HUB_USERNAME

# Generate a unique build tag for local use
random_tag=$(uuidgen)
LOCAL_TAG=nile-eval

# Build the Docker image
echo "Building Docker image..."
export DOCKER_BUILDKIT=1
docker build --tag=$LOCAL_TAG:${random_tag} -f ${Dockerfile} .
unset DOCKER_BUILDKIT

# Tag for Docker Hub
DOCKER_HUB_IMAGE=$DOCKER_HUB_USERNAME/$DOCKER_HUB_REPO:$DOCKER_IMAGE_TAG
DOCKER_HUB_IMAGE_LATEST=$DOCKER_HUB_USERNAME/$DOCKER_HUB_REPO:latest

echo "Tagging image for Docker Hub..."
docker tag $LOCAL_TAG:${random_tag} $DOCKER_HUB_IMAGE
docker tag $LOCAL_TAG:${random_tag} $DOCKER_HUB_IMAGE_LATEST

# Push to Docker Hub
echo "Pushing to Docker Hub..."
docker push $DOCKER_HUB_IMAGE
docker push $DOCKER_HUB_IMAGE_LATEST

echo "Successfully pushed to Docker Hub!"
echo "Image available as:"
echo "  - $DOCKER_HUB_IMAGE"
echo "  - $DOCKER_HUB_IMAGE_LATEST"

# Optional: Clean up local images to save space
# docker rmi $LOCAL_TAG:${random_tag} $DOCKER_HUB_IMAGE $DOCKER_HUB_IMAGE_LATEST

echo "Build and push completed!"