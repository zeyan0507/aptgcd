#!/bin/bash

# 这个脚本是 CUB 实验的标准启动入口。
# 做了两件小事：
# 1. 自动切到 torch/ 目录，避免从别的位置运行时报相对路径错误
# 2. 如果 OMP_NUM_THREADS 没设好，就兜底成 1，避免 libgomp 告警

set -e
set -x

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}/.."

if ! [[ "${OMP_NUM_THREADS:-}" =~ ^[1-9][0-9]*$ ]]; then
    export OMP_NUM_THREADS=1
fi

# 下面这些参数对应当前使用的 CUB 训练配置。
python train.py \
    --dataset_name 'cub' \
    --batch_size 128 \
    --grad_from_block 11 \
    --epochs 60 \
    --num_workers 8 \
    --use_ssb_splits \
    --sup_weight 0.35 \
    --weight_decay 5e-5 \
    --transform 'imagenet' \
    --lr 0.12 \
    --eval_funcs 'v2' \
    --warmup_teacher_temp 0.07 \
    --teacher_temp 0.04 \
    --warmup_teacher_temp_epochs 30 \
    --memax_weight 2 \
    --thr 0.7 \
    --warmup_model_dir '../pretrained/dino_vitbase16_pretrain.pth' \
    --exp_name cub_aptgcd
 