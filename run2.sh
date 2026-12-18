# export CUDA_VISIBLE_DEVICES=0
# # # 训练命令
# # python train_mono_avatar.py \
# #     --model_name FateAvatar \
# #     --config config/fateavatar.yaml \
# #     --root_path data/insta/bala \
# #     --workspace output \
# #     --name 01

# MODEL_NAME="FateAvatar"
# CONFIG_PATH="./config/fateavatar.yaml"
# DATASET_PATH="/media/work/E/data_sl/FateAvatar/data/insta/bala"
# EXP_DIR="./output/test1"
# EXP_NAME="01"

# #一、从数据集重建头
# python train_mono_avatar.py --model_name $MODEL_NAME --config $CONFIG_PATH --root_path $DATASET_PATH \
#     --workspace $EXP_DIR --name $EXP_NAME

# #二、生成后头的监督
# # python train_generate_pseudo.py \
# #     --model_name $MODEL_NAME \
# #     --config $CONFIG_PATH \
# #     --workspace $EXP_DIR \
# #     --name $EXP_NAME

# #三、补全后头的重建
# # python train_full_avatar.py --model_name $MODEL_NAME --config $CONFIG_PATH --root_path $DATASET_PATH \
# #     --workspace $EXP_DIR --name $EXP_NAME

# # #四、baking
# # python train_neural_baking.py --config $CONFIG_PATH --root_path $DATASET_PATH \
# #     --workspace $EXP_DIR --name $EXP_NAME

# # #五、编辑
# # python avatar_edit_baked.py --config $CONFIG_PATH --root_path $DATASET_PATH \
# #     --workspace $EXP_DIR --name $EXP_NAME 

# #四、五添加--use_full_head_resume代表生成全头的baking及edit
# #如果不需要后头 或许执行一、四、五就可以

# # 交叉重演 --root_path 源数据集 --dst_path目标数据集
# # python avatar_reenact.py \
# #     --config <CONFIG_PATH> \
# #     --model_name <MODEL_NAME> \
# #     --root_path <ROOT_PATH>
# #     --dst_path <DATASET_PATH> \
# #     --workspace <EXP_DIR> \
# #     --name <EXP_NAME> \



#!/bin/bash
export CUDA_VISIBLE_DEVICES=0

MODEL_NAME="FateAvatar"
CONFIG_PATH="./config/fateavatar.yaml"

DATA_ROOT="/media/work/E/data_sl/FateAvatar/data/imavatar"
OUTPUT_ROOT="./output/test_imavatar"

DATASETS=(
    yufeng
)



for DATASET_NAME in "${DATASETS[@]}"; do

    DATASET_PATH="${DATA_ROOT}/${DATASET_NAME}"

    python train_mono_avatar.py \
        --model_name $MODEL_NAME \
        --config $CONFIG_PATH \
        --root_path $DATASET_PATH \
        --workspace ${OUTPUT_ROOT}/${DATASET_NAME} \
        --name 01

done