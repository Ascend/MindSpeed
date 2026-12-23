#!/bin/bash
# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.
#
# entry file: pretrain_gpt_fpg.py (MoE feature precision guarding driver)
#
# The baseline and feature runs use this script with the same configuration.
# ALLGATHER_FLAG is the only feature switch:
#   empty -> feature off
#   --moe-allgather-overlap-comm -> feature on
#
# Both sides disable moe-npu-fast-ops because enabling AllGather overlap also
# disables it automatically. Sequence length defaults to 2048 because the
# feature-off grouped-GEMM backward runs out of HBM at 4096 on 8x910B3.

echo "------ARGUMENTS LIST --------"
for ARGUMENT in "$@"
do
   KEY=${ARGUMENT%%=*}
   VALUE=${ARGUMENT#*=}

   export "$KEY"="$VALUE"
   echo "$KEY=$VALUE"
done
echo "---------------------------------"
set -exo pipefail

if [[ -z ${EXTRA_ARGS} ]]; then
    echo "no additional params"
    ADDITIONAL_PARAMS=
else
    ADDITIONAL_PARAMS=${EXTRA_ARGS}
fi

ENV_NPU="$(dirname "$0")/../env_npu.sh"
if [ -f "$ENV_NPU" ]; then
    . "$ENV_NPU"
fi

export CUDA_DEVICE_MAX_CONNECTIONS=1
export STREAMS_PER_DEVICE=32

NPU_PER_NODE=${NPU_PER_NODE:-8}
MASTER_ADDR=${MASTER_ADDR:-localhost}
MASTER_PORT=${MASTER_PORT:-6010}
NNODES=1
NODE_RANK=0
WORLD_SIZE=$((NPU_PER_NODE * NNODES))

TP_SIZE=${TP_SIZE:-2}
PP_SIZE=${PP_SIZE:-2}
EP_SIZE=${EP_SIZE:-2}
SEED=${SEED:-1234}
SEQ_LENGTH=${SEQ_LENGTH:-2048}
MBS=${MBS:-1}
GBS=${GBS:-4}
TRAIN_ITERS=${TRAIN_ITERS:-2000}
ALLGATHER_FLAG=${ALLGATHER_FLAG:-}
FAST_OPS_FLAG=${FAST_OPS_FLAG:---no-moe-npu-fast-ops}

DISTRIBUTED_ARGS="
    --nproc_per_node $NPU_PER_NODE \
    --nnodes $NNODES \
    --node_rank $NODE_RANK \
    --master_addr $MASTER_ADDR \
    --master_port $MASTER_PORT
"

GPT_ARGS="
    --transformer-impl transformer_engine \
    --tensor-model-parallel-size ${TP_SIZE} \
    --pipeline-model-parallel-size ${PP_SIZE} \
    --sequence-parallel \
    --num-layers-per-virtual-pipeline-stage 1 \
    --use-flash-attn \
    --use-fused-rotary-pos-emb \
    --use-distributed-optimizer \
    --overlap-grad-reduce \
    --overlap-param-gather \
    --reuse-fp32-param \
    --optimizer-selection fused_torch_adamw \
    --num-layers 4 \
    --hidden-size 12288 \
    --num-attention-heads 96 \
    --seq-length ${SEQ_LENGTH} \
    --max-position-embeddings 4096 \
    --micro-batch-size ${MBS} \
    --global-batch-size ${GBS} \
    --train-iters ${TRAIN_ITERS} \
    --lr 5.0e-7 \
    --lr-decay-iters 320000 \
    --lr-decay-style cosine \
    --clip-grad 1.0 \
    --weight-decay 0.1 \
    --adam-beta1 0.9 \
    --adam-beta2 0.95 \
    --init-method-std 0.006 \
    --disable-bias-linear \
    --no-gradient-accumulation-fusion \
    --position-embedding-type rope \
    --no-bias-gelu-fusion \
    --no-bias-dropout-fusion \
    --attention-dropout 0.0 \
    --hidden-dropout 0.0 \
    --bf16 \
    --seed ${SEED} \
"

MOE_ARGS="
    --expert-model-parallel-size ${EP_SIZE} \
    --num-experts 4 \
    --moe-permutation-async-comm \
    --moe-grouped-gemm \
    --gemm-gradient-accumulation-fusion \
    --moe-token-dispatcher-type allgather \
    ${ALLGATHER_FLAG} \
    ${FAST_OPS_FLAG} \
    --moe-router-topk 2 \
    --moe-aux-loss-coeff 0.02 \
"

RECOMPUTE_ARGS="
    --recompute-activation-function \
    --recompute-activation-function-num-layers 2 \
    --recompute-norm \
    --recompute-norm-num-layers 1 \
    --enable-recompute-layers-per-pp-rank \
"

DATA_ARGS=(
    --data-path "${DATA_PATH:-/home/dataset/enwiki/my-t5_text_sentence}"
    --tokenizer-type GPT2BPETokenizer
    --vocab-file "${VOCAB_FILE:-/home/dataset/enwiki/gpt2-vocab.json}"
    --merge-file "${MERGE_FILE:-/home/dataset/enwiki/gpt2-merges.txt}"
    --vocab-size 50257
    --num-workers 4
    --split 949,50,1
)

OUTPUT_ARGS="
    --log-interval 1 \
    --save-interval 10000 \
    --eval-interval 10000 \
    --eval-iters 0 \
"

echo "== ALLGATHER_FLAG='${ALLGATHER_FLAG}' FAST_OPS='${FAST_OPS_FLAG}' TP=$TP_SIZE PP=$PP_SIZE EP=$EP_SIZE SEED=$SEED SEQ=$SEQ_LENGTH MBS=$MBS GBS=$GBS TRAIN_ITERS=$TRAIN_ITERS =="

entrypoint=pretrain_gpt.py
if [[ -n ${FPG_MOE_WEIGHTS_MODE:-} || -n ${FPG_MOE_WEIGHTS_DIR:-} ]]; then
    export FPG_MOE_WEIGHTS_MODE=${FPG_MOE_WEIGHTS_MODE:-load}
    export FPG_MOE_WEIGHTS_DIR="${FPG_MOE_WEIGHTS_DIR:-${INITIAL_WEIGHTS_DIR:?an initial weights directory is required}}"
    entrypoint="$(dirname "${BASH_SOURCE[0]}")/pretrain_moe_same_weights.py"
fi

torchrun $DISTRIBUTED_ARGS "$entrypoint" \
    $GPT_ARGS \
    $MOE_ARGS \
    $RECOMPUTE_ARGS \
    "${DATA_ARGS[@]}" \
    $OUTPUT_ARGS \
    ${ADDITIONAL_PARAMS:+$ADDITIONAL_PARAMS}

set +x
