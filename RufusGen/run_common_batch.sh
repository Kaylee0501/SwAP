############# DO NOT CHANGE ANYTHING BELOW UNLESS YOU KNOW WHAT YOU ARE DOING
### Build docker image for nile-eval ###
aws ecr get-login-password --region us-east-1 | docker login --username AWS --password-stdin 763104351884.dkr.ecr.us-east-1.amazonaws.com
aws ecr get-login-password --region us-west-2 | docker login --username AWS --password-stdin 763104351884.dkr.ecr.us-west-2.amazonaws.com
aws ecr get-login-password --region $REGION | docker login --username AWS --password-stdin 684288478426.dkr.ecr.${REGION}.amazonaws.com

DOCKER_IMAGE_TAG=nile-eval
random_tag=$(uuidgen)
echo "Start building docker image for $DOCKER_IMAGE_TAG:${random_tag}"
docker build --tag=$DOCKER_IMAGE_TAG:${random_tag} -f ${Dockerfile} .

if docker image inspect $DOCKER_IMAGE_TAG:${random_tag} >/dev/null 2>&1; then
    echo "Successfully built docker image $DOCKER_IMAGE_TAG:${random_tag}"
else
    echo "Docker image $DOCKER_IMAGE_TAG:${random_tag} failed to build"
    exit 1
fi

### Push docker image to ECR ###
echo "Pushing docker image $DOCKER_IMAGE_TAG:${random_tag} to ECR"

ECR_DOCKER_IMAGE=684288478426.dkr.ecr.${REGION}.amazonaws.com/${DOCKER_IMAGE_TAG}:${random_tag}
docker tag ${DOCKER_IMAGE_TAG}:${random_tag} $ECR_DOCKER_IMAGE
docker push $ECR_DOCKER_IMAGE
PUSHED_IMAGE_TAG="$( aws ecr batch-get-image --region $REGION --repository-name=$DOCKER_IMAGE_TAG --image-ids=imageTag=${random_tag} --query 'images[].imageId.imageTag' --output text )"
if [[ $PUSHED_IMAGE_TAG == ${random_tag} ]]; then
  echo "$DOCKER_IMAGE_TAG:$PUSHED_IMAGE_TAG image was successfully pushed to ECR"
else
  echo "$DOCKER_IMAGE_TAG:$PUSHED_IMAGE_TAG did not push successfully to ECR, retry batch job submission"
  exit 1
fi


### Run docker image on AWS Batch ###
echo "Registering job definition"
random_job_suffix=$(printf '%s' $(echo "$RANDOM" | md5sum) | cut -c 1-10)
JOB_NAME=${JOB_NAME}-BaseModelingTeam-${random_job_suffix}
JOB_DEFINITION_NAME=${DOCKER_IMAGE_TAG}-${random_tag}-${JOB_NAME}
# Job definition name must be less than or equal to 128 characters
JOB_DEFINITION_NAME=${JOB_DEFINITION_NAME:0:128}

JOB_TYPE=multinode

# if NUM_NODES > 1, then create Ray cluster and use vllm server for evaluation
if [ $NUM_NODES -gt 1 ]; then
    RAY_CMD="./start_ray_cluster.sh && "
else
    RAY_CMD=""
fi

RUNCMD_LIST=("sh" "-c" "${RAY_CMD}${RUNCMD}")
#RUNCMD_LIST=("sh" "-c" "sleep infinity")

RUNCMD_LIST_STR=$(printf '%s\n' "${RUNCMD_LIST[@]}" | jq -R . | jq -s .)
echo "DOCKER RUN CMD: $RUNCMD_LIST_STR"


if echo "$JOB_QUEUE" | grep -q "FS-P5EN"; then
  ### P5D.48XLARGE specs ###
  NUM_GPUS_PER_NODE=8
  NUM_CPUS_PER_NODE=192
  MEMORY_PER_NODE=2013184
  NETWORK_DEVICE_NUM=16
elif echo "$JOB_QUEUE" | grep -q "FS-P5"; then
  ### P5D.48XLARGE specs ###
  NUM_GPUS_PER_NODE=8
  NUM_CPUS_PER_NODE=192
  MEMORY_PER_NODE=2013184
  NETWORK_DEVICE_NUM=32
elif echo "$JOB_QUEUE" | grep -q "FS-P4"; then
  ### P4D.24XLARGE and P4DE.24XLARGE specs ###
  NUM_GPUS_PER_NODE=8
  NUM_CPUS_PER_NODE=96
  MEMORY_PER_NODE=1143265
  NETWORK_DEVICE_NUM=4
else
  echo "Cannot parse instance type from Batch queue name"
  exit
fi

DEVICE_PROP_STR=""
for ((i=0; i<$NETWORK_DEVICE_NUM; i++)); do
    DEVICE_PROP_STR+='{"hostPath":"/dev/infiniband/uverbs'$i'","containerPath":"/dev/infiniband/uverbs'$i'","permissions":["READ","WRITE","MKNOD"]}'
    if [ $i -lt $(($NETWORK_DEVICE_NUM-1)) ]; then
        DEVICE_PROP_STR+=','
    fi
done

CONTAINER_PROPERTIES='{
    "image": "'$ECR_DOCKER_IMAGE'",
    "command": '$RUNCMD_LIST_STR',
    "privileged": true,
    "resourceRequirements": [
        {
            "value": "'${NUM_GPUS_PER_NODE}'",
            "type": "GPU"
        },
        {
            "value": "'${NUM_CPUS_PER_NODE}'",
            "type": "VCPU"
        },
        {
            "value": "'${MEMORY_PER_NODE}'",
            "type": "MEMORY"
        }
    ],
    "ulimits": [
        {
            "name": "memlock",
            "softLimit": -1,
            "hardLimit": -1
        },
        {
            "name": "stack",
            "softLimit": 67108864,
            "hardLimit": 67108864
        }
    ],
    "volumes": [
      {
        "host": {
          "sourcePath": "/fsx-Training"
        },
        "name": "local-fsx-volume"
      }
    ],
    "environment": [
        {
          "name": "ML_FLOW_EXPERIMENT_NAME",
          "value": "'${USER}'-nemo-aws-batch"
        },
        {
          "name": "ML_FLOW_RUN_NAME",
          "value": "aws-batch-'${JOB_NAME}'"
        }
    ],
    "mountPoints": [
        {
            "sourceVolume": "local-fsx-volume",
            "containerPath": "/fsx-Training",
            "readOnly": false
        }
    ],
    "linuxParameters": {
        "devices": [
            '${DEVICE_PROP_STR}'
        ],
        "sharedMemorySize": '${MEMORY_PER_NODE}',
        "tmpfs": [{
            "containerPath": "/tmpfs",
            "size": 150000
        }]
    },
    "logConfiguration": {
        "logDriver": "awslogs",
        "options": {},
        "secretOptions": []
    }
}'
NODE_PROP_STR='{
        "numNodes":'${NUM_NODES}',
        "mainNode":0,
        "nodeRangeProperties": [{
            "targetNodes": "0:",
            "container": '$CONTAINER_PROPERTIES'
        }]
    }'

NODE_TAG='{"torchx.pytorch.org/user":"'${USER}'"}'

echo $NODE_TAG

NODE_PROP_STR=$(echo "$NODE_PROP_STR" | tr -d '\n')
response_reg_job_def=$(aws batch register-job-definition \
    --job-definition-name $JOB_DEFINITION_NAME \
    --type $JOB_TYPE \
    --scheduling-priority $JOB_PRIORITY \
    --node-properties "$NODE_PROP_STR" \
    --region $REGION \
    --output table \
    --tags "$NODE_TAG")

echo "response_reg_job_def: $response_reg_job_def"
echo "Registered job definition $JOB_DEFINITION_NAME"

# waiting job definition register become active.
sleep 10

echo "Submitting job"
aws batch submit-job --job-name $JOB_NAME --job-queue $JOB_QUEUE  --job-definition $JOB_DEFINITION_NAME --share-identifier $SHARE_IDENTIFIER --region $REGION #--tags $NODE_TAG
echo "Submitted job $JOB_NAME"
