#!/bin/bash
set -e

echo "Installing dependencies..."
pip install -q -r requirements.txt

echo "Starting phishing detection training..."
python train.py \
    --model_id "Qwen/Qwen2.5-1.5B-Instruct" \
    --num_labels 2 \
    --max_length 512 \
    --epochs 1 \
    --train_batch_size 8 \
    --eval_batch_size 8 \
    --gradient_accumulation_steps 4 \
    --learning_rate 1e-4 \
    --weight_decay 0.01 \
    --warmup_ratio 0.03 \
    --lora_r 16 \
    --lora_alpha 32 \
    --lora_dropout 0.05 \
    --use_rslora \
    "$@"
