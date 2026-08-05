#!/bin/bash
# tabby-main-sample.sh

# Exit immediately if any command fails
set -e

CLUSTER=$1
PROCESS=$2
DATASET=$3
IND=$4 # if >=0, will sample from this path. if -1, will choose path according to $PROCESS
TARGET_PATH1=$5
TARGET_PATH2=$6
TARGET_PATH3=$7
N=$8

PATHS=("$TARGET_PATH1" "$TARGET_PATH2" "$TARGET_PATH3")

if [ "$IND" -ge 0 ]; then
    TARGET_PATH="${PATHS[$IND]}"
else
    TARGET_PATH="${PATHS[$PROCESS]}"
fi

# Print info
nvidia-smi
echo "${CLUSTER}.${PROCESS}: sampling ${N} samples for dataset ${DATASET}"
echo "Path: ${TARGET_PATH}"

# Unzip and enter directory
tar -xzf structureddata.tar.gz
cd structureddata/models/tabby

# Run sampling
# NOTE: Replaced "$checkpoint_dir" with "$TARGET_PATH" — adjust if checkpoint_dir is distinct!
python trainplain.py \
    -p "$TARGET_PATH" \
    -d "$DATASET" \
    -l1 \
    --local \
    -eff \
    -mh \
    -n "$N"
