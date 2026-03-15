#!/bin/bash


#result_base="../test_results"
result_base="../test_results_ckpt"
dataset="odex"
GPU_NUMBER=0


# Model Selection Part
model="codegen-350M-mono"
tuning_epoch_size="100"
tuning_batch_size="4"
tuning_grdacc_size="8"
tuning_learning_rate="5e-05"
tuning_weight_decay="0.05"
tuning_save_freq="50"
checkpoint_list=('50' '100' '150' '200' '250' '300' '350' '400' '450' '500')
optim=""

model="starcoder-1b"
tuning_epoch_size="100"
tuning_batch_size="4"
tuning_grdacc_size="8"
tuning_learning_rate="5e-05"
tuning_weight_decay="0.01"
tuning_save_freq="50"
checkpoint_list=('50' '100' '150' '200' '250' '300' '350' '400' '450' '500')
optim=""

model="Magicoder-DS-6.7B"
tuning_epoch_size="100"
tuning_batch_size="4"
tuning_grdacc_size="1"
tuning_learning_rate="0.0002"
tuning_weight_decay="0.01"
tuning_save_freq="50"
checkpoint_list=('50' '100' '150' '200' '250' '300' '350' '400' '450' '500')
optim=""

model="Llama-2-7b-hf"
tuning_epoch_size="100"
tuning_batch_size="4"
tuning_grdacc_size="1"
tuning_learning_rate="0.0002"
tuning_weight_decay="0.01"
tuning_save_freq="50"
checkpoint_list=('50' '100' '150' '200' '250' '300' '350' '400' '450' '500')
optim=""

model="deepseek-coder-6.7b-instruct"
tuning_epoch_size="100"
tuning_batch_size="4"
tuning_grdacc_size="1"
tuning_learning_rate="0.0002"
tuning_weight_decay="0.01"
tuning_save_freq="50"
checkpoint_list=('50' '100' '150' '200' '250' '300' '350' '400' '450' '500')
checkpoint_list=('50' '100' '150' '200' '250' '300' '350' '400' '450' '500', '800', '1000', '2000', '4000', '5000')
optim=""
#
#model="deepseek-coder-6.7b-base"
#tuning_epoch_size="100"
#tuning_batch_size="4"
#tuning_grdacc_size="1"
#tuning_learning_rate="0.0002"
#tuning_weight_decay="0.01"
#tuning_save_freq="50"
#checkpoint_list=('50' '100' '150' '200' '250' '300' '350' '400' '450' '500')
#optim=""
#
#model="CodeLlama-13b-Instruct"
#tuning_epoch_size="10"
#tuning_batch_size="4"
#tuning_grdacc_size="4"
#tuning_learning_rate="5e-05"
#tuning_weight_decay="0.01"
#tuning_save_freq="50"
#checkpoint_list=('50' '100' '150' '200' '250' '300' '350' '400' '450' '500')
#optim="adafactor"
#
#model="CodeLlama-13b-Instruct"
#tuning_epoch_size="100"
#tuning_batch_size="4"
#tuning_grdacc_size="4"
#tuning_learning_rate="5e-05"
#tuning_weight_decay="0.01"
#tuning_save_freq="50"
#checkpoint_list=('50' '100' '150' '200' '250' '300' '350' '400' '450' '500')
#optim="adamw_torch"


# Task Selection Part
task_list=("humaneval" "conala" "mbpp" "odex" "mbppplus" "humanevalplus")
#task="humaneval"
#task="conala"
#task="mbpp"
#task="apps-competition"
#task="odex"
#task="mbppplus"
#task="humanevalplus"

# Loop through each set of hyperparameters
for checkpoint in "${checkpoint_list[@]}"
do
  for task in "${task_list[@]}"
  do
    if [ -n "$optim" ]; then
      new_directory="${result_base}"/"${task}"/"${model}"_"${dataset}"_"${tuning_epoch_size}"_"${tuning_batch_size}"_"${tuning_grdacc_size}"_"${tuning_learning_rate}"_"${tuning_weight_decay}"_"${tuning_save_freq}"_ckpt"${checkpoint}"_"${optim}"
      model_path=../checkpoints/"${model}"_"${dataset}"_"${tuning_epoch_size}"_"${tuning_batch_size}"_"${tuning_grdacc_size}"_"${tuning_learning_rate}"_"${tuning_weight_decay}"_"${tuning_save_freq}"_"${optim}"/checkpoint-"${checkpoint}"
    else
      new_directory="${result_base}"/"${task}"/"${model}"_"${dataset}"_"${tuning_epoch_size}"_"${tuning_batch_size}"_"${tuning_grdacc_size}"_"${tuning_learning_rate}"_"${tuning_weight_decay}"_"${tuning_save_freq}"_ckpt"${checkpoint}"
      model_path=../checkpoints/"${model}"_"${dataset}"_"${tuning_epoch_size}"_"${tuning_batch_size}"_"${tuning_grdacc_size}"_"${tuning_learning_rate}"_"${tuning_weight_decay}"_"${tuning_save_freq}"/checkpoint-"${checkpoint}"
    fi

    # Check if the directory already exists
    if [ ! -d "$new_directory" ]; then
        # If it doesn't exist, create the directory
        mkdir -p "$new_directory"
        echo "Directory '$new_directory' created successfully."
    else
        # If it already exists, print a message
        echo "Directory '$new_directory' already exists."
    fi

    CUDA_VISIBLE_DEVICES="${GPU_NUMBER}" accelerate launch  ../main.py \
    --model $model_path \
    --tokenizer ../../../models/"${model}" \
    --metric_output_path "${new_directory}"  \
    --save_generations_path "${new_directory}"/generations.json \
    --save_references_path "${new_directory}"/references.json \
    --result_accumulation_path "${result_base}"/"${task}"/ckpt_results.csv \
    --tasks "${task}" \
    --max_length_generation 512 \
    --temperature 0.2 \
    --do_sample True  \
    --n_samples 1 \
    --batch_size 1  \
    --precision fp32  \
    --allow_code_execution \
    --save_generations  \
    --save_references \
    --trust_remote_code
  done
done
