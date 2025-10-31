!/usr/bin/env bash
# shellcheck disable=SC1090
 
# Usage:
# # In package root directory:
# $ bash examples/aws_batch/verl_test.sh local
 
set -eu
 
REGION=ap-south-1 
USER=$(whoami)
JOB_NAME="verl_grpo_dyc2_Lpeny0-5_0-7_1-3_gamma1_verify"
NUM_NODES=1
SCHEDULER=$1  # local/aws_batch/greenland
 
ENTRY_POINT="bash /root/code/verl/examples/grpo_trainer/run_deepseek-1.5b_deepmath.sh"
RAY_START_CMD="bash /root/code/verl/examples/aws_batch/start_ray_cluster.sh &&"
 
# =========================
# Credit: Mingyu Zhao (SFAI-Verl/commit: c2e0c3ff)
# =========================

setup_scheduler_greenland() {
    echo "Setting up Scheduler greenland configuration..."
    AWS_SETUP="aws configure set --profile 'greenland' 'credential_source' 'EcsContainer'; \
        aws configure set --profile 'greenland' 'role_arn' 'arn:aws:iam::684288478426:role/GreenlandCrossAccountAccessRole'; \
        aws configure set --profile 'greenland' 'region' '${REGION}'; \
        aws configure set --profile 'greenland' s3.preferred_transfer_client crt; \
        aws configure set --profile 'greenland' s3.target_bandwidth 100Gb/s; \
        aws configure set --profile 'greenland' s3.max_concurrent_requests 32; \
        export AWS_PROFILE=greenland; "
 
    INITIATIVE_ID=Neo-post-training
    INSTANCE_TYPE=p5.48xlarge
    IS_PRODUCTION=true
    ROLE=arn:aws:iam::684288478426:role/GreenlandCrossAccountAccessRole
    
    # Add this line to use your existing Docker image
    # DOCKER_IMAGE_TAG=verl
    # USE_EXISTING_IMAGE=true
    # EXISTING_ECR_IMAGE=684288478426.dkr.ecr.us-east-1.amazonaws.com/verl:ngc-cu124-vllm0.8.5-sglang0.4.6-mcore0.12.0-te2.3-install-aws-20250601
}

 
 
# Function to setup scheduler aws_batch variables
setup_scheduler_aws_batch() {
    echo "Setting up Scheduler aws_batch configuration..."
    AWS_SETUP=""
    DOCKER_IMAGE_TAG=nemo-nile-runner
    USE_BATCH=true
    JOB_QUEUE=FS-P4DE_24XL-Training-us-west-2c
    JOB_PRIORITY=1  # range 0-100 (avoid use large number)
    SHARE_IDENTIFIER=Normal 
}
 
# Submit job based on scheduler selection
case $SCHEDULER in
    greenland)
        setup_scheduler_greenland
        ;;
    aws_batch)
        setup_scheduler_aws_batch
        ;;
    local)
        AWS_SETUP=""
        ;;
    *)
        echo "Error: Invalid scheduler name '$SCHEDULER'"
        exit 1
        ;;
esac
 
aws ecr get-login-password --region "${REGION}" | \
    docker login --username AWS --password-stdin 684288478426.dkr.ecr."${REGION}".amazonaws.com
 
 
RUNCMD="${AWS_SETUP} ${RAY_START_CMD} ${ENTRY_POINT}; sleep 86400"
echo "${RUNCMD}"
 
source ./examples/aws_batch/nile-runner-aws_batch_node_property_docker.sh "${SCHEDULER}"