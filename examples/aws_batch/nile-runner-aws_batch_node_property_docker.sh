#!/usr/bin/env bash
# shellcheck disable=SC1090

set -eu

SCHEDULER=$1

# Credit: Mingyu Zhao (SFAI-Verl/commit: c2e0c3ff)
############# DO NOT CHANGE ANYTHING BELOW UNLESS YOU KNOW WHAT YOU ARE DOING

### MLFLOW_TRACKING_URI ###
MLFLOW_TRACKING_URI=https://prod.$REGION.internal.mlflow.nile.amazon.dev

### P4D.24XLARGE and P4DE.24XLARGE specs ###
NUM_GPUS_PER_NODE=8
NUM_CPUS_PER_NODE=96
MEMORY_PER_NODE=1143265

### P5E.48XLARGE specs ###
# NUM_GPUS_PER_NODE=8
# NUM_CPUS_PER_NODE=192
# MEMORY_PER_NODE=2013184

random_job_suffix=$(printf '%s' $(echo "$RANDOM" | md5sum) | cut -c 1-10)
DOCKER_IMAGE_TAG=nemo-nile-runner
RANDOM_TAG="${JOB_NAME}-${random_job_suffix}"

# Build docker image for nemo-nile-runner
echo "Start building docker image for $DOCKER_IMAGE_TAG:${RANDOM_TAG}"
aws ecr get-login-password --region us-east-1 | docker login --username AWS --password-stdin 684288478426.dkr.ecr.us-east-1.amazonaws.com
aws ecr get-login-password --region us-east-1 | docker login --username AWS --password-stdin 684288478426.dkr.ecr.us-east-1.amazonaws.com

docker build --tag="$DOCKER_IMAGE_TAG:${RANDOM_TAG}" -f ./examples/aws_batch/Dockerfile.verl-runner .
echo "Built docker image $DOCKER_IMAGE_TAG:${RANDOM_TAG}"

if [[ "${SCHEDULER}" != "local" ]]; then
  # # Push docker image to ECR
  echo "Pushing docker image $DOCKER_IMAGE_TAG:${RANDOM_TAG} to ECR"
  aws ecr get-login-password --region $REGION | docker login --username AWS --password-stdin 684288478426.dkr.ecr.${REGION}.amazonaws.com
  ECR_DOCKER_IMAGE=684288478426.dkr.ecr.${REGION}.amazonaws.com/${DOCKER_IMAGE_TAG}:${RANDOM_TAG}
  docker tag ${DOCKER_IMAGE_TAG}:${RANDOM_TAG} $ECR_DOCKER_IMAGE
  docker push $ECR_DOCKER_IMAGE

  echo "Registering job definition"
  JOB_DEFINITION_NAME=${DOCKER_IMAGE_TAG}-${RANDOM_TAG}
  JOB_TYPE=multinode

  RUNCMD_LIST=("bash" "-c" "${RUNCMD}")
  RUNCMD_LIST_STR=$(printf '%s\n' "${RUNCMD_LIST[@]}" | jq -R . | jq -s .)
  echo "DOCKER RUN CMD: $RUNCMD_LIST_STR"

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
            "sourcePath": "/fsx-alignment"
          },
          "name": "local-fsx-alignment-volume"
        },
        {
          "host": {
            "sourcePath": "/tmp"
          },
          "name": "local-tmp-volume"
        },
        {
          "host": {
            "sourcePath": "/home"
          },
          "name": "local-home-volume"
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
          },
          {
            "name": "NVTE_UB_SOCKET_IFNAME",
            "value": "eth0"
          },
          {
            "name": "FI_PROVIDER",
            "value": "efa"
          }
      ],
      "mountPoints": [
          {
              "sourceVolume": "local-fsx-alignment-volume",
              "containerPath": "/fsx-alignment",
              "readOnly": false
          },
          {
              "sourceVolume": "local-tmp-volume",
              "containerPath": "/tmp",
              "readOnly": false
          },
          {
              "sourceVolume": "local-home-volume",
              "containerPath": "/home",
              "readOnly": false
          }
      ],
      "linuxParameters": {
          "devices": [
              {
              "hostPath": "/dev/infiniband/uverbs0",
              "containerPath": "/dev/infiniband/uverbs0",
              "permissions": [
                  "READ",
                  "WRITE",
                  "MKNOD"
              ]
              },
              {
              "hostPath": "/dev/infiniband/uverbs1",
              "containerPath": "/dev/infiniband/uverbs1",
              "permissions": [
                  "READ",
                  "WRITE",
                  "MKNOD"
              ]
              },
              {
              "hostPath": "/dev/infiniband/uverbs2",
              "containerPath": "/dev/infiniband/uverbs2",
              "permissions": [
                  "READ",
                  "WRITE",
                  "MKNOD"
              ]
              },
              {
              "hostPath": "/dev/infiniband/uverbs3",
              "containerPath": "/dev/infiniband/uverbs3",
              "permissions": [
                  "READ",
                  "WRITE",
                  "MKNOD"
              ]
              }
          ],
          "sharedMemorySize": 1143265,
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

  echo $CONTAINER_PROPERTIES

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
fi


# Function to submit job to scheduler greenland
submit_scheduler_greenland() {
    echo "Submit job to Scheduler greenland..."

    GREENLAND_PAYLOAD='
    {
        "JobName": "'${JOB_NAME}'",
        "InitiativeId": "'${INITIATIVE_ID}'",
        "InstanceCount": '${NUM_NODES}',
        "InstanceType": "'${INSTANCE_TYPE}'",
        "IsProduction": '${IS_PRODUCTION}',
        "JobType": "OBX",
        "region": "'${REGION}'",
        "Role": "'${ROLE}'",
        "BatchJobDefinitionParameters": {
            "jobDefinitionName": "'${JOB_NAME}-definition'",
            "type": "'${JOB_TYPE}'",
            "nodeProperties": '${NODE_PROP_STR}',
            "retryStrategy": {
                "attempts": 1,
                "evaluateOnExit": [
                    {
                        "onExitCode": "0",
                        "action": "EXIT"
                    }
                ]
            },
            "tags": '${NODE_TAG}'
        }
    }
    '

    export $(printf "AWS_ACCESS_KEY_ID=%s AWS_SECRET_ACCESS_KEY=%s AWS_SESSION_TOKEN=%s" $(aws sts assume-role \
        --role-arn $ROLE \
        --role-session-name GreenlandAPISession \
        --query "Credentials.[AccessKeyId,SecretAccessKey,SessionToken]" \
        --region us-east-1 \
        --output text))

    jq -c '.' <<< $GREENLAND_PAYLOAD

    awscurl --service execute-api -X POST -d "$(jq -c '.' <<< $GREENLAND_PAYLOAD)" https://prod.us-east-1.greenland.alloy.amazon.dev/cs/v2/submitjob --region us-east-1

    unset AWS_ACCESS_KEY_ID AWS_SECRET_ACCESS_KEY AWS_SESSION_TOKEN
    echo "Submitted job $JOB_NAME"
}


# Function to submit job to scheduler aws_batch
submit_scheduler_aws_batch() {
    echo "Submit job to Scheduler aws batch..."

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
    aws batch submit-job --job-name $JOB_NAME --job-queue $JOB_QUEUE --job-definition $JOB_DEFINITION_NAME --share-identifier $SHARE_IDENTIFIER --region $REGION --tags $NODE_TAG
    echo "Submitted job $JOB_NAME"
}


submit_local_job() {
  local gpu_args="--gpus \"device=0,1,2,3,4,5,6,7\""

  docker run ${gpu_args} \
    --ipc=host --network host --ulimit memlock=-1 --ulimit stack=67108864 \
    -v /fsx-alignment/:/fsx-alignment -v /home/:/home \
    -v /tmp/instance_storage:/tmp/instance_storage \
    --name ${USER}-local-dev-${RANDOM_TAG} \
    --rm -it "${DOCKER_IMAGE_TAG}:${RANDOM_TAG}" \
    bash
}


# Submit job based on scheduler selection
case $SCHEDULER in
    greenland)
        submit_scheduler_greenland
        ;;
    aws_batch)
        submit_scheduler_aws_batch
        ;;
    local)
        submit_local_job
        ;;
    *)
        echo "Error: Invalid scheduler name '$SCHEDULER'"
        exit 1
        ;;
esac