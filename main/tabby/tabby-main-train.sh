#!/bin/bash
# tabby-main-train.sh

# Exit immediately if any command fails
set -e

CLUSTER=$1
PROCESS=$2
DATASET=$3
LR=$4

# Print info
nvidia-smi
echo "${CLUSTER}.${PROCESS}: training for dataset ${DATASET} with learning rate ${LR}"

# Unzip and enter directory
tar -xzf structureddata.tar.gz
cd structureddata/models/tabby

# Configure args (using case statement for cleaner string matching)
case "$DATASET" in
    cern)
        max_epochs=2
        ;;
    olist)
        max_epochs=4
        ;;
    bayesian)
        max_epochs=7
        ;;
    *)
        max_epochs=10
        ;;
esac

checkpoint_dir="/staging/groups/cs_geodes/sd/tabby/${DATASET}/main_${CLUSTER}.${PROCESS}"

# Run training
python trainplain.py \
    -t \
    -p "$checkpoint_dir" \
    -d "$DATASET" \
    -e "$max_epochs" \
    -lr "$LR" \
    -l1 \
    --local \
    -eff \
    -mh \
    -n 0
