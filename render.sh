#!/bin/bash
export CUDA_VISIBLE_DEVICES=0

python avatar_reenact.py \
    --config ./config/gdavatar.yaml \
    --model_name GDAvatar \
    --root_path /path/to/your/data/insta/bala \
    --dst_path /path/to/your/data/insta/bala \
    --workspace ./output/bala \
    --name 01
