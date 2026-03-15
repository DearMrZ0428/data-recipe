#!/bin/bash
result_base="../test_results"
GPU_NUMBER=0
log_file="duration_log_ds_combine.txt"
task_list=("humaneval" "conala" "mbpp" "odex" "mbppplus" "humanevalplus")
dataset="RFds_combine"
tuning_epoch_size="50"
tuning_batch_size="4"
tuning_grdacc_size="8"
tuning_learning_rate="5e-05"
tuning_weight_decay="0.01"
optim="adafactor"
ckpt_path="ckpt_results_rf"

model_list=("CodeGen-350M-Mono")
checkpoint_list=('180' '360' '540' '720' '900' '1080' '1260')
# Loop through each set of hyperparameters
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
          # If it already exists, print a message
          echo "Directory '$new_directory' already exists."
      fi
      CUDA_VISIBLE_DEVICES="${GPU_NUMBER}" python  ../main.py \
      --model ../checkpoints/"${model}"_"${dataset}"_"${tuning_epoch_size}"_"${tuning_batch_size}"_"${tuning_grdacc_size}"_"${tuning_learning_rate}"_"${tuning_weight_decay}"_"${optim}"/checkpoint-"${checkpoint}" \
      --tokenizer ../../../models/"${model}" \
      --metric_output_path "${new_directory}"  \
      --save_generations_path "${new_directory}"/generations.json \
      --save_references_path "${new_directory}"/references.json \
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






model_list=("Starcoder-1B")
checkpoint_list=('174' '348' '522' '696' '870' '1044')

# Loop through each set of hyperparameters
for model in "${model_list[@]}"
do
  for task in "${task_list[@]}"
  do
    for checkpoint in "${checkpoint_list[@]}"
    do
      start_time=$(date +%s)
  #    new_directory="${result_base}"/"${task}"/"${model}"_"${dataset}"_"${tuning_epoch_size}"_"${tuning_batch_size}"_"${tuning_grdacc_size}"_"${tuning_learning_rate}"_"${tuning_weight_decay}"_"${tuning_save_freq}"_ckpt"${checkpoint}"_"${optim}"
      new_directory="${result_base}"/"${task}"/"${model}"_"${dataset}"_"${tuning_epoch_size}"_"${tuning_batch_size}"_"${tuning_grdacc_size}"_"${tuning_learning_rate}"_"${tuning_weight_decay}"_"${optim}"
      # Check if the directory already exists
      if [ ! -d "$new_directory" ]; then
          # If it doesn't exist, create the directory
          mkdir -p "$new_directory"
          echo "Directory '$new_directory' created successfully."
      else
          # If it already exists, print a message
          echo "Directory '$new_directory' already exists."
      fi

  #    --model ../checkpoints/"${model}"_"${dataset}"_"${tuning_epoch_size}"_"${tuning_batch_size}"_"${tuning_grdacc_size}"_"${tuning_learning_rate}"_"${tuning_weight_decay}"_"${tuning_save_freq}"_"${optim}"/checkpoint-"${checkpoint}" \
      #      CUDA_VISIBLE_DEVICES="${GPU_NUMBER}" accelerate launch  ../main.py \
      CUDA_VISIBLE_DEVICES="${GPU_NUMBER}" python  ../main.py \
      --model ../checkpoints/"${model}"_"${dataset}"_"${tuning_epoch_size}"_"${tuning_batch_size}"_"${tuning_grdacc_size}"_"${tuning_learning_rate}"_"${tuning_weight_decay}"_"${optim}"/checkpoint-"${checkpoint}" \
      --tokenizer ../../../models/"${model}" \
      --metric_output_path "${new_directory}"  \
      --save_generations_path "${new_directory}"/generations.json \
      --save_references_path "${new_directory}"/references.json \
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





model_list=("Deepseek-Coder-1.3B-Base" "Deepseek-Coder-6.7B-Base" "Magicoder-DS-6.7B")
checkpoint_list=('169' '338' '507' '676')

# Loop through each set of hyperparameters
for model in "${model_list[@]}"
do
  for task in "${task_list[@]}"
  do
    for checkpoint in "${checkpoint_list[@]}"
    do
      start_time=$(date +%s)
  #    new_directory="${result_base}"/"${task}"/"${model}"_"${dataset}"_"${tuning_epoch_size}"_"${tuning_batch_size}"_"${tuning_grdacc_size}"_"${tuning_learning_rate}"_"${tuning_weight_decay}"_"${tuning_save_freq}"_ckpt"${checkpoint}"_"${optim}"
      new_directory="${result_base}"/"${task}"/"${model}"_"${dataset}"_"${tuning_epoch_size}"_"${tuning_batch_size}"_"${tuning_grdacc_size}"_"${tuning_learning_rate}"_"${tuning_weight_decay}"_"${optim}"
      # Check if the directory already exists
      if [ ! -d "$new_directory" ]; then
          # If it doesn't exist, create the directory
          mkdir -p "$new_directory"
          echo "Directory '$new_directory' created successfully."
      else
          # If it already exists, print a message
          echo "Directory '$new_directory' already exists."
      fi

  #    --model ../checkpoints/"${model}"_"${dataset}"_"${tuning_epoch_size}"_"${tuning_batch_size}"_"${tuning_grdacc_size}"_"${tuning_learning_rate}"_"${tuning_weight_decay}"_"${tuning_save_freq}"_"${optim}"/checkpoint-"${checkpoint}" \
      #      CUDA_VISIBLE_DEVICES="${GPU_NUMBER}" accelerate launch  ../main.py \
      CUDA_VISIBLE_DEVICES="${GPU_NUMBER}" python  ../main.py \
      --model ../checkpoints/"${model}"_"${dataset}"_"${tuning_epoch_size}"_"${tuning_batch_size}"_"${tuning_grdacc_size}"_"${tuning_learning_rate}"_"${tuning_weight_decay}"_"${optim}"/checkpoint-"${checkpoint}" \
      --tokenizer ../../../models/"${model}" \
      --metric_output_path "${new_directory}"  \
      --save_generations_path "${new_directory}"/generations.json \
      --save_references_path "${new_directory}"/references.json \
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









model_list=("Llama-2-7B-hf" "CodeLlama-7B-hf")
checkpoint_list=('171' '342')

# Loop through each set of hyperparameters
for model in "${model_list[@]}"
do
  for task in "${task_list[@]}"
  do
    for checkpoint in "${checkpoint_list[@]}"
    do
      start_time=$(date +%s)
  #    new_directory="${result_base}"/"${task}"/"${model}"_"${dataset}"_"${tuning_epoch_size}"_"${tuning_batch_size}"_"${tuning_grdacc_size}"_"${tuning_learning_rate}"_"${tuning_weight_decay}"_"${tuning_save_freq}"_ckpt"${checkpoint}"_"${optim}"
      new_directory="${result_base}"/"${task}"/"${model}"_"${dataset}"_"${tuning_epoch_size}"_"${tuning_batch_size}"_"${tuning_grdacc_size}"_"${tuning_learning_rate}"_"${tuning_weight_decay}"_"${optim}"
      # Check if the directory already exists
      if [ ! -d "$new_directory" ]; then
          # If it doesn't exist, create the directory
          mkdir -p "$new_directory"
          echo "Directory '$new_directory' created successfully."
      else
          # If it already exists, print a message
          echo "Directory '$new_directory' already exists."
      fi

  #    --model ../checkpoints/"${model}"_"${dataset}"_"${tuning_epoch_size}"_"${tuning_batch_size}"_"${tuning_grdacc_size}"_"${tuning_learning_rate}"_"${tuning_weight_decay}"_"${tuning_save_freq}"_"${optim}"/checkpoint-"${checkpoint}" \
      CUDA_VISIBLE_DEVICES="${GPU_NUMBER}" accelerate launch  ../main.py \
      --model ../checkpoints/"${model}"_"${dataset}"_"${tuning_epoch_size}"_"${tuning_batch_size}"_"${tuning_grdacc_size}"_"${tuning_learning_rate}"_"${tuning_weight_decay}"_"${optim}"/checkpoint-"${checkpoint}" \
      --tokenizer ../../../models/"${model}" \
      --metric_output_path "${new_directory}"  \
      --save_generations_path "${new_directory}"/generations.json \
      --save_references_path "${new_directory}"/references.json \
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



