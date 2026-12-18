#!/bin/bash
export CUDA_VISIBLE_DEVICES=0

MODEL_NAME="FateAvatar"
CONFIG_PATH="./config/fateavatar.yaml"

DATA_ROOT="/media/work/E/data_sl/FateAvatar/data/insta"
OUTPUT_ROOT="./output/test"

DATASETS=(
    bala
)


#命令一
for DATASET_NAME in "${DATASETS[@]}"; do

    DATASET_PATH="${DATA_ROOT}/${DATASET_NAME}"

    python train_mono_avatar.py \
        --model_name $MODEL_NAME \
        --config $CONFIG_PATH \
        --root_path $DATASET_PATH \
        --workspace ${OUTPUT_ROOT}/${DATASET_NAME} \
        --name 01

done

#命令二
for DATASET_NAME in "${DATASETS[@]}"; do

    DATASET_PATH="${DATA_ROOT}/${DATASET_NAME}"

    python train_neural_baking.py \
        --config $CONFIG_PATH \
        --root_path $DATASET_PATH \
        --workspace ${OUTPUT_ROOT}/${DATASET_NAME} \
        --name 01

done

#命令三
for DATASET_NAME in "${DATASETS[@]}"; do

    DATASET_PATH="${DATA_ROOT}/${DATASET_NAME}"

    python avatar_edit_baked.py \
        --config $CONFIG_PATH \
        --root_path $DATASET_PATH \
        --workspace ${OUTPUT_ROOT}/${DATASET_NAME} \
        --name 01

done


# # 交叉重演 --root_path 源数据集 --dst_path目标数据集

# export CUDA_VISIBLE_DEVICES=1

# cross
# python avatar_reenact.py \
#     --config ./config/fateavatar.yaml \
#     --model_name FateAvatar \
#     --root_path /media/work/E/data_sl/FateAvatar/data/insta/wojtek_1 \
#     --dst_path /media/work/E/data_sl/FateAvatar/data/insta/justin \
#     --workspace ./output/test_pose_optimize/wojtek_1 \
#     --name wojtek_1



# # re
# export CUDA_VISIBLE_DEVICES=0
# python avatar_reenact.py \
#     --config ./config/fateavatar.yaml \
#     --model_name FateAvatar \
#     --root_path /media/work/E/data_sl/FateAvatar/data/insta/bala \
#     --dst_path /media/work/E/data_sl/FateAvatar/data/insta/bala \
#     --workspace /media/work/E/data_sl/fate/626/output/test1_xiuzheng_uv/bala \
#     --name 01