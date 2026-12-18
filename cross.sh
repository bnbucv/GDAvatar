#!/bin/bash
export CUDA_VISIBLE_DEVICES=0

python avatar_reenact.py \
    --config ./config/gdavatar.yaml \
    --model_name GDAvatar \
    --root_path /path/to/your/data/insta/wojtek_1 \
    --dst_path /path/to/your/data/insta/justin \
    --workspace ./output/test/wojtek_1 \
    --name 01
