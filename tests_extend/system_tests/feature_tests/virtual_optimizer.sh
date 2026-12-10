#!/bin/bash
# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.
set -e

export CUDA_DEVICE_MAX_CONNECTIONS=1
source "tests_extend/system_tests/env_npu.sh"
export CPU_AFFINITY_CONF=1,lazy_bind:0

NPUS_PER_NODE=${NPU_PER_NODE:-8}
MASTER_ADDR=${MASTER_ADDR:-localhost}
MASTER_PORT=${MASTER_PORT:-6001}
NNODES=1
NODE_RANK=0

TRAIN_ITERS=20
SAVE_INTERVAL=10
CHECKPOINT_PATH=${CKPT_DIR:-./ckpt_virtual_optimizer}

DISTRIBUTED_ARGS=(
    --nproc_per_node "$NPUS_PER_NODE"
    --nnodes "$NNODES"
    --node_rank "$NODE_RANK"
    --master_addr "$MASTER_ADDR"
    --master_port "$MASTER_PORT"
)

MODEL_ARGS=(
    --tensor-model-parallel-size 1
    --pipeline-model-parallel-size 1
    --transformer-impl local
    --num-layers 4
    --hidden-size 256
    --num-attention-heads 8
    --seq-length 256
    --max-position-embeddings 256
    --no-masked-softmax-fusion
    --no-bias-gelu-fusion
    --no-bias-dropout-fusion
    --no-bias-swiglu-fusion
    --no-rope-fusion
)

DATA_ARGS=(
    --mock-data
    --tokenizer-type NullTokenizer
    --vocab-size 512
    --split 100,0,0
    --num-workers 0
)

TRAIN_ARGS=(
    --micro-batch-size 2
    --global-batch-size 16
    --train-iters "$TRAIN_ITERS"
    --lr 0.00015
    --min-lr 0.00001
    --lr-decay-iters "$TRAIN_ITERS"
    --weight-decay 0.01
    --seed 1234
    --hidden-dropout 0
    --attention-dropout 0
    --no-gradient-accumulation-fusion
    --bf16
    --distributed-backend nccl
)

OPTIMIZER_ARGS=(
    --virtual-optimizer all
    --use-distributed-optimizer
    --overlap-grad-reduce
    --overlap-param-gather
)

OUTPUT_ARGS=(
    --log-interval 1
    --eval-iters 0
    --eval-interval "$TRAIN_ITERS"
    --save-interval "$SAVE_INTERVAL"
    --ckpt-format torch
)

# Run from the prepared Megatron-LM root, as with the other feature STs.
torchrun "${DISTRIBUTED_ARGS[@]}" pretrain_gpt.py \
    "${MODEL_ARGS[@]}" "${DATA_ARGS[@]}" "${TRAIN_ARGS[@]}" \
    "${OPTIMIZER_ARGS[@]}" "${OUTPUT_ARGS[@]}" \
    --save "$CHECKPOINT_PATH" --exit-interval "$SAVE_INTERVAL"

torchrun "${DISTRIBUTED_ARGS[@]}" pretrain_gpt.py \
    "${MODEL_ARGS[@]}" "${DATA_ARGS[@]}" "${TRAIN_ARGS[@]}" \
    "${OPTIMIZER_ARGS[@]}" "${OUTPUT_ARGS[@]}" \
    --load "$CHECKPOINT_PATH" --save "$CHECKPOINT_PATH" \
    --use-checkpoint-opt_param-scheduler --exit-on-missing-checkpoint
