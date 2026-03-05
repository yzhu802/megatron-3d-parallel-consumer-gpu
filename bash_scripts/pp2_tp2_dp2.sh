#!/bin/bash
set -e
EXPERIMENT_DIR="$( cd "$( dirname "$0" )" && pwd )"
PROJ_DIR=$( dirname ${EXPERIMENT_DIR})
MEGATRON_PATCH_PATH=${PROJ_DIR}/Pai-Megatron-Patch
ROOT_PATH=$( dirname $( dirname ${PROJ_DIR}))


# --- 1. 定义核心路径 ---
# HuggingFace源模型
HF_SOURCE_PATH="${ROOT_PATH}public/huggingface-models/Qwen/Qwen3-4B"

echo "use the following hf base model:"
echo ${HF_SOURCE_PATH}

# Megatron格式模型
PRETRAIN_CHECKPOINT_PATH="${MEGATRON_PATCH_PATH}/qwen-checkpoints" 
# 转换脚本和训练基础脚本
CONVERT_SCRIPT_PATH="${MEGATRON_PATCH_PATH}/toolkits/distributed_checkpoints_convertor/scripts/qwen3/run_2x4GPU.sh"
TRAIN_SCRIPT_PATH="${MEGATRON_PATCH_PATH}/examples/qwen3/run_mcore_qwen3.sh" 

# --- 2. 定义动态参数  ---
BATCH_SIZE=${1}          # micro batch size （单gpu实际处理batch size）
GLOBAL_BATCH_SIZE=${2}   # 默认 global batch size (对应更新的逻辑batch size)
SEQ_LEN=${3:-1024} # 测试两种长度:1024,128
MP_VP=${4:-0} #默认不开启，每块18层，可以测试6(分3个stage)和3(分6个stage)
SP=${5:-false} # 默认不开启
DO_CONVERSION=${6:-"false"} #默认不转换，只在第一次运行时传入true


# --- 3. 如有需要运行转换模型格式的脚本 ---
if [ "${DO_CONVERSION}" = "true" ]; then
    echo "==========================================================="
    echo "Running model conversion script..."
    echo "==========================================================="
    
    bash ${CONVERT_SCRIPT_PATH} \
        4B \
        ${HF_SOURCE_PATH} \
        ${PRETRAIN_CHECKPOINT_PATH} \
        false \
        true \
        bf16
    
    echo "==========================================================="
    echo "Model conversion complete. Proceeding to training."
    echo "==========================================================="
else
    echo "==========================================================="
    echo "Skipping conversion."
    echo "==========================================================="
fi


# --- 3. 定义此方案的固定参数 ---
ENV="dlc"                       
MODEL_SIZE="4B"
PAD_LEN=${SEQ_LEN}
# -- 并行策略 --
TP=2
PP=2
EP=1         #专家并行度。只对moe模型生效
ETP=1        #专家张量并行度
FL="true"    # 使用 Flash Attention
CP=1
# -- 训练模式 --
SFT="false"                     # 我们进行预训练
AC="full"                       # 激活检查点,全部重算，每step增加30%时间
# 训练日志
OUTPUT_BASEPATH="${EXPERIMENT_DIR}/train_logs" 
SAVE_INTERVAL=500
DATASET_PATH="${EXPERIMENT_DIR}/idx_dataset/idx_dataset_content_document" 
VALID_DATASET_PATH=${DATASET_PATH} # 继续预训练其实不用填写
TRAIN_TOKENS=$((12000 * SEQ_LEN))   # 预训练的总Token数，TRAIN_ITERS=$(( ${TRAIN_TOKENS} / ${GLOBAL_BATCH_SIZE} / ${SEQ_LEN} ))
WARMUP_TOKENS=$((TRAIN_TOKENS / 20))  # 预热的Token数 

# 这些参数恢复使用
LR="2e-6"
MIN_LR="2e-7"
PR="bf16"
DO="true"  # true:两个数据并行组各自储存一半的优化器
OPTIMIZER_OFFLOAD="false" # false:不将优化器拆卸到内存 


# --- 4. 调用原始的、复杂的脚本 ---
# 将上面定义的所有变量，按照原始脚本的顺序($1, $2, ... $26)传入
TRAIN_ARGS=(
    "$ENV"
    "$MODEL_SIZE"
    "$BATCH_SIZE"
    "$GLOBAL_BATCH_SIZE"
    "$LR"
    "$MIN_LR"
    "$SEQ_LEN"
    "$PAD_LEN"
    "$PR"
    "$TP"
    "$PP"
    "$CP"
    "$ETP"
    "$EP"
    "$SP"
    "$DO"
    "$FL"
    "$SFT"
    "$AC"
    "$OPTIMIZER_OFFLOAD"
    "$SAVE_INTERVAL"
    "$DATASET_PATH"
    "$VALID_DATASET_PATH"
    "$PRETRAIN_CHECKPOINT_PATH"
    "$TRAIN_TOKENS"
    "$WARMUP_TOKENS"
    "$OUTPUT_BASEPATH"
)

# 步骤二：使用一个干净的 if/else 结构来决定如何调用脚本。
# 因为所有参数都在数组里，所以调用命令本身非常短，不再有重复代码。
if [ "${MP_VP}" -ne 0 ]; then
    echo "Virtual Pipeline is enabled: MP_VP=${MP_VP}"
    # 以 "MP_VP=value command" 的形式调用，这是设置环境变量的标准方式
    MP_VP=${MP_VP} bash "${TRAIN_SCRIPT_PATH}" "${TRAIN_ARGS[@]}"
else
    echo "Virtual Pipeline is disabled."
    # 直接调用，不设置 MP_VP 环境变量
    bash "${TRAIN_SCRIPT_PATH}" "${TRAIN_ARGS[@]}"
fi

echo "Script finished."





