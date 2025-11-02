
### Build docker image

# Login to us-west & us-east
aws ecr get-login-password --region us-east-1 | docker login --username AWS --password-stdin 763104351884.dkr.ecr.us-east-1.amazonaws.com
aws ecr get-login-password --region us-west-2 | docker login --username AWS --password-stdin 763104351884.dkr.ecr.us-west-2.amazonaws.com
aws ecr get-login-password --region us-east-1 | docker login --username AWS --password-stdin 684288478426.dkr.ecr.us-east-1.amazonaws.com
aws ecr get-login-password --region us-west-2 | docker login --username AWS --password-stdin 684288478426.dkr.ecr.us-west-2.amazonaws.com

random_tag=$(uuidgen)
DOCKER_IMAGE_TAG=nile-eval

export DOCKER_BUILDKIT=1
docker build --tag=$DOCKER_IMAGE_TAG:${random_tag} -f ${Dockerfile} .
unset DOCKER_BUILDKIT
echo "Built docker image nemo-eval:${random_tag}"
echo "Running docker image nemo-eval:${random_tag}"

docker run --gpus all \
  --ipc=host --ulimit memlock=-1 --ulimit stack=67108864 -it --rm \
  --name=$DOCKER_IMAGE_TAG-${random_tag} \
  -v /fsx-Training:/fsx-Training \
  --mount type=tmpfs,destination=/tmpfs \
  --mount=type=bind,source="$(pwd)",target=/home/RufusGen \
  $DOCKER_IMAGE_TAG:${random_tag} \
  bash -c "${RUNCMD}"