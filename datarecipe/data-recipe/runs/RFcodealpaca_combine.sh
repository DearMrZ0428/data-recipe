#!/bin/bash
result_base="../test_results"
GPU_NUMBER=0
log_file="duration_log_codealpaca_rf_combine.txt"
model_list=("CodeGen-350M-Mono" "Starcoder-1B" "Deepseek-Coder-1.3B-Base" "Deepseek-Coder-6.7B-Base" "Magicoder-DS-6.7B" "CodeLlama-7B-hf" "Llama-2-7B-hf")
checkpoint_list=('521' '1042' '1563' '2084' '2605' '3126')
task_list=("humaneval" "conala" "mbpp" "odex" "mbppplus" "humanevalplus")
dataset="RFcodealpaca_combine"
tuning_epoch_size="50"
tuning_batch_size="4"
tuning_grdacc_size="8"
tuning_learning_rate="5e-05"
tuning_weight_decay="0.01"
optim="adafactor"
ckpt_path="ckpt_results_rf"
for model in "${model_list[@]}"
do
  for task in "${task_list[@]}"
  do
    for checkpoint in "${checkpoint_list[@]}"
    do
      start_time=$(date +%s)
      new_directory="${result_base}"/"${task}"/"${model}"_"${dataset}"_"${tuning_epoch_size}"_"${tuning_batch_size}"_"${tuning_grdacc_size}"_"${tuning_learning_rate}"_"${tuning_weight_decay}"_"${optim}"
      if [ ! -d "$new_directory" ]; then
          mkdir -p "$new_directory"
          echo "Directory '$new_directory' created successfully."
      else
          echo "Directory '$new_directory' already exists."
      fi
      CUDA_VISIBLE_DEVICES="${GPU_NUMBER}" python  ../main.py \
      --model ../checkpoints/"${model}"_"${dataset}"_"${tuning_epoch_size}"_"${tuning_batch_size}"_"${tuning_grdacc_size}"_"${tuning_learning_rate}"_"${tuning_weight_decay}"_"${optim}"/checkpoint-"${checkpoint}" \
      --tokenizer ../../../models/"${model}" \
      --metric_output_path "${new_directory}"  \
      --save_generations_path "${new_directory}"/generations_rf.json \
      --save_references_path "${new_directory}"/references_rf.json \
      --result_accumulation_path "${result_base}"/"${task}"/"${ckpt_path}".csv \
      --tasks "${task}" \
      --max_length_generation 512 \
      --temperature 0.2 \
      --do_sample True  \
      --n_samples 1 \
      --batch_size 1  \
      --allow_code_execution \
      --save_generations  \
      --save_references \
      --trust_remote_code
    done
    end_time=$(date +%s)
    duration=$((end_time - start_time))
    echo "${model} || ${dataset} || ${task} || ${duration}" >> "$log_file"
  done
done
