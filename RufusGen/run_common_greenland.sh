############# DO NOT CHANGE ANYTHING BELOW UNLESS YOU KNOW WHAT YOU ARE DOING

### P4D.24XLARGE and P4DE.24XLARGE specs ###
NUM_GPUS_PER_NODE=8
NUM_CPUS_PER_NODE=96
MEMORY_PER_NODE=1143265


### Build docker image for nile-eval ###
aws ecr get-login-password --region us-east-1 | docker login --username AWS --password-stdin 763104351884.dkr.ecr.us-east-1.amazonaws.com
aws ecr get-login-password --region us-west-2 | docker login --username AWS --password-stdin 763104351884.dkr.ecr.us-west-2.amazonaws.com
aws ecr get-login-password --region $REGION | docker login --username AWS --password-stdin 684288478426.dkr.ecr.${REGION}.amazonaws.com

DOCKER_IMAGE_TAG=nile-eval
random_tag=$(uuidgen)
echo "Start building docker image for $DOCKER_IMAGE_TAG:${random_tag}"
docker build --tag=$DOCKER_IMAGE_TAG:${random_tag} -f ${Dockerfile} . --build-arg AWS_CONFIG_FILE=src/aws/greenland_aws_config.txt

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
#random_tag=e0bd0fcb-e354-4642-bee9-54287904c90f
#ECR_DOCKER_IMAGE=684288478426.dkr.ecr.us-east-1.amazonaws.com/nile-eval:e0bd0fcb-e354-4642-bee9-54287904c90f

docker push $ECR_DOCKER_IMAGE
PUSHED_IMAGE_TAG="$( aws ecr batch-get-image --region $REGION --repository-name=$DOCKER_IMAGE_TAG --image-ids=imageTag=${random_tag} --query 'images[].imageId.imageTag' --output text )"
if [[ $PUSHED_IMAGE_TAG == ${random_tag} ]]; then
  echo "$DOCKER_IMAGE_TAG:$PUSHED_IMAGE_TAG image was successfully pushed to ECR"
else
  echo "$DOCKER_IMAGE_TAG:$PUSHED_IMAGE_TAG did not push successfully to ECR, retry batch job submission"
  exit 1
fi



### Submit job to Greenland ###
random_job_suffix=$(printf '%s' $(echo "$RANDOM" | md5sum) | cut -c 1-10)
JOB_NAME=${JOB_NAME}-${random_job_suffix}

GREENLAND_PAYLOAD='
{
    "JobName": "'${JOB_NAME}'",
    "InitiativeId": "'${INITIATIVE_ID}'",
    "InstanceCount": '$INSTANCE_COUNT',
    "InstanceType": "'${INSTANCE_TYPE}'",
    "IsProduction": '${IS_PRODUCTION}',
    "JobType": "OBX",
    "region": "'${GREENLAND_REGION}'",
    "Role": "'${ROLE}'",
    "BatchJobDefinitionParameters": {
        "jobDefinitionName": "'${JOB_NAME}-definition'",
        "type": "multinode",
        "nodeProperties": {
            "numNodes": '$INSTANCE_COUNT',
            "mainNode": 0,
            "nodeRangeProperties": [
                {
                    "targetNodes": "0:",
                    "container": {
                        "image": "'${ECR_DOCKER_IMAGE}'",
                        "command": [
                            "sh",
                            "-c",
                            "'${RUNCMD}'"
                        ],
                        "resourceRequirements": [
                            {
                                "type": "VCPU",
                                "value": "'${NUM_CPUS_PER_NODE}'"
                            },
                            {
                                "type": "MEMORY",
                                "value": "'${MEMORY_PER_NODE}'"
                            },
                            {
                                "type": "GPU",
                                "value": "'${NUM_GPUS_PER_NODE}'"
                            }
                        ],
                        "linuxParameters": {
                            "sharedMemorySize": '${MEMORY_PER_NODE}',
                            "devices": []
                        },
                        "mountPoints": [],
                        "volumes": []
                    }
                }
            ]
        },
        "retryStrategy": {
            "attempts": 1,
            "evaluateOnExit": [
                {
                    "onExitCode": "0",
                    "action": "EXIT"
                }
            ]
        },
        "tags": {}
    }
}
'


export $(printf "AWS_ACCESS_KEY_ID=%s AWS_SECRET_ACCESS_KEY=%s AWS_SESSION_TOKEN=%s" $(aws sts assume-role \
    --role-arn $ROLE \
    --role-session-name GreenlandAPISession \
    --query "Credentials.[AccessKeyId,SecretAccessKey,SessionToken]" \
    --region $REGION \
    --output text))
echo $AWS_ACCESS_KEY_ID
echo $AWS_SECRET_ACCESS_KEY
echo $AWS_SESSION_TOKEN
echo $ROLE
echo $REGION
awscurl --service execute-api -X POST -d "$(jq -c '.' <<< $GREENLAND_PAYLOAD)" https://prod.$REGION.greenland.alloy.amazon.dev/cs/v2/submitjob --region $REGION

unset AWS_ACCESS_KEY_ID AWS_SECRET_ACCESS_KEY AWS_SESSION_TOKEN