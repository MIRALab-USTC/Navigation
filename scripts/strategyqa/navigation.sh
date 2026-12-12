#!/bin/bash
set -euo pipefail

# ======================== USER SETTINGS ========================
SLM_GPUS=0
EMBEDDING_GPU=1
NUM_EXAMPLES=2061

# Input model/data paths. Relative paths are resolved from the project root.
MODEL_NAME=Llama-3.2-3B-Instruct
MODEL_ROOT=models/slm
EMBEDDING_MODEL_PATH=models/embedding/e5_mistral_7b_instruct
DATA_PATH=data/strategyqa/strategyqa_uni.jsonl
NAVIGATION_CONFIG=configs/strategyqa.yaml

# Advanced run settings.
RUN_ID=""
MAX_TOKENS=10000
# Empty preserves the existing vLLM default. Set 0.50 only for a local test.
GPU_MEMORY_UTILIZATION=""
THRESHOLD=0.5
DATABASE_ROOT=navigation_db/strategyqa/runs
# ==============================================================
# API settings are read from .env: LLM_API_URL / LLM_API_KEY / LLM_MODEL

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
project_root="$(cd "${script_dir}/../.." && pwd)"
cd "$project_root"

slm_gpu_array=()
IFS=',' read -ra raw_slm_gpus <<< "$SLM_GPUS"
for gpu in "${raw_slm_gpus[@]}"; do
    gpu="${gpu//[[:space:]]/}"
    if ! [[ "$gpu" =~ ^[0-9]+$ ]]; then
        echo "SLM_GPUS must be one GPU or comma-separated numeric GPU IDs: $SLM_GPUS" >&2
        exit 1
    fi
    slm_gpu_array+=("$gpu")
done
if [[ ${#slm_gpu_array[@]} -eq 0 ]]; then
    echo "SLM_GPUS must contain at least one physical GPU ID." >&2
    exit 1
fi
if ! [[ "$EMBEDDING_GPU" =~ ^[0-9]+$ ]]; then
    echo "EMBEDDING_GPU must be a non-negative integer: $EMBEDDING_GPU" >&2
    exit 1
fi
for ((i=0; i<${#slm_gpu_array[@]}; i++)); do
    for ((j=i+1; j<${#slm_gpu_array[@]}; j++)); do
        if [[ "${slm_gpu_array[$i]}" == "${slm_gpu_array[$j]}" ]]; then
            echo "Duplicate GPU in SLM_GPUS is not valid for tensor parallelism." >&2
            exit 1
        fi
    done
done

# The SLM list comes first, so vLLM TP uses logical devices 0..N-1.
# Add E5 only if it is not already among the SLM devices.
visible_gpus=("${slm_gpu_array[@]}")
embedding_logical=-1
for ((i=0; i<${#visible_gpus[@]}; i++)); do
    if [[ "${visible_gpus[$i]}" == "$EMBEDDING_GPU" ]]; then
        embedding_logical=$i
        break
    fi
done
if [[ $embedding_logical -lt 0 ]]; then
    embedding_logical=${#visible_gpus[@]}
    visible_gpus+=("$EMBEDDING_GPU")
fi

slm_tp=${#slm_gpu_array[@]}
slm_physical_csv="$(IFS=,; echo "${slm_gpu_array[*]}")"
visible_csv="$(IFS=,; echo "${visible_gpus[*]}")"
slm_logical_list="$(IFS=,; seq -s, 0 $((slm_tp-1)))"

if [[ -z "$RUN_ID" ]]; then
    RUN_ID="run_$(date +%Y%m%d_%H%M%S)"
fi
model_path="${MODEL_ROOT}/${MODEL_NAME}"
mode="navigation"
database_path="${DATABASE_ROOT}/${RUN_ID}/templates.json"
output_parent="results/strategyqa/${MODEL_NAME}/${mode}"
output_dir="${output_parent}/${RUN_ID}"
log_dir="logs/strategyqa/${MODEL_NAME}/${mode}"
mkdir -p "$output_parent" "$log_dir"
log_file="${log_dir}/${RUN_ID}.log"

if [[ -e "$database_path" || -d "${DATABASE_ROOT}/${RUN_ID}" || -d "$output_dir" ]]; then
    echo "RUN_ID already has a database or result directory: $RUN_ID" >&2
    echo "Use a new RUN_ID to keep batches isolated." >&2
    exit 1
fi
if [[ ! -f "$DATA_PATH" ]]; then
    echo "Data file not found: $DATA_PATH" >&2
    exit 1
fi
if [[ ! -d "$model_path" ]]; then
    echo "SLM directory not found: $model_path" >&2
    exit 1
fi
if [[ ! -d "$EMBEDDING_MODEL_PATH" ]]; then
    echo "Embedding model directory not found: $EMBEDDING_MODEL_PATH" >&2
    exit 1
fi
if [[ ! -f "$NAVIGATION_CONFIG" ]]; then
    echo "Navigation config not found: $NAVIGATION_CONFIG" >&2
    exit 1
fi
if ! [[ "$NUM_EXAMPLES" =~ ^[1-9][0-9]*$ ]]; then
    echo "NUM_EXAMPLES must be a positive integer: $NUM_EXAMPLES" >&2
    exit 1
fi

python - "$DATA_PATH" "$NUM_EXAMPLES" <<'PY'
import json
import sys
path, requested = sys.argv[1], int(sys.argv[2])
count = 0
with open(path, "r", encoding="utf-8") as handle:
    for line_number, line in enumerate(handle, 1):
        if not line.strip():
            continue
        item = json.loads(line)
        missing = {"context", "question", "answer"} - item.keys()
        if missing:
            raise SystemExit(f"Line {line_number} misses {sorted(missing)}")
        count += 1
if count < requested:
    raise SystemExit(f"Requested {requested} examples, but only {count} are available")
print(f"Data OK: {count} rows; Navigation will process {requested}")
PY

export CUDA_VISIBLE_DEVICES="$visible_csv"
echo "Run ID: $RUN_ID"
echo "Input order: original dataset order"
echo "SLM physical GPUs: $slm_physical_csv"
echo "SLM logical GPUs: $slm_logical_list; tensor_parallel_size=$slm_tp"
echo "E5 physical GPU: $EMBEDDING_GPU -> logical GPU $embedding_logical"
echo "CUDA_VISIBLE_DEVICES: $visible_csv"
echo "Database: $database_path"
echo "Results: $output_dir"
echo "Log: $log_file"
vllm_extra_args=()
if [[ -n "$GPU_MEMORY_UTILIZATION" ]]; then
    vllm_extra_args+=(--gpu_memory_utilization "$GPU_MEMORY_UTILIZATION")
    echo "vLLM gpu_memory_utilization override: $GPU_MEMORY_UTILIZATION"
else
    echo "vLLM gpu_memory_utilization: existing default (not overridden)"
fi

python eval_navigation.py \
    --model_name_or_path "$model_path" \
    --save_dir "$output_parent" \
    --data_path "$DATA_PATH" \
    --database_path "$database_path" \
    --embedding_model_path "$EMBEDDING_MODEL_PATH" \
    --embedding_device "$embedding_logical" \
    --threshold "$THRESHOLD" \
    --max_examples "$NUM_EXAMPLES" \
    --max_tokens "$MAX_TOKENS" \
    --run_id "$RUN_ID" \
    --tensor_parallel_size "$slm_tp" \
    --slm_physical_gpus "$slm_physical_csv" \
    --embedding_physical_gpu "$EMBEDDING_GPU" \
    "${vllm_extra_args[@]}" \
    --navigation_config "$NAVIGATION_CONFIG" \
    2>&1 | tee -a "$log_file"
