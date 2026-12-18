#!/bin/bash
export CUDA_VISIBLE_DEVICES=0

MODEL_NAME="GDAvatar"
CONFIG_PATH="./config/gdavatar.yaml"

DATA_ROOT="/path/to/your/data/insta"
OUTPUT_ROOT="./output"

DATASETS=(
    bala
    wojtek_1
)

# Head avatar reconstruction
for DATASET_NAME in "${DATASETS[@]}"; do

    DATASET_PATH="${DATA_ROOT}/${DATASET_NAME}"

    python train_mono_avatar.py \
        --model_name $MODEL_NAME \
        --config $CONFIG_PATH \
        --root_path $DATASET_PATH \
        --workspace ${OUTPUT_ROOT}/${DATASET_NAME} \
        --name 01

done

# Editable Gaussian map generation
for DATASET_NAME in "${DATASETS[@]}"; do

    DATASET_PATH="${DATA_ROOT}/${DATASET_NAME}"

    python train_neural_baking.py \
        --config $CONFIG_PATH \
        --root_path $DATASET_PATH \
        --workspace ${OUTPUT_ROOT}/${DATASET_NAME} \
        --name 01

done

# Texture editing
for DATASET_NAME in "${DATASETS[@]}"; do

    DATASET_PATH="${DATA_ROOT}/${DATASET_NAME}"

    python avatar_edit_baked.py \
        --config $CONFIG_PATH \
        --root_path $DATASET_PATH \
        --workspace ${OUTPUT_ROOT}/${DATASET_NAME} \
        --name 01

done
