#!/bin/bash
GPU_NUMBER=0
model_list=('Llama-2-7b-hf' 'CodeLlama-7b-hf' 'Magicoder-DS-6.7B' 'codegen-350M-mono' 'deepseek-coder-1.3b-base' 'deepseek-coder-6.7b-base''starcoder-1b')
result_base="../test_results"
task="human"
task="humaneval"
task="conala"
task="mbpp"
task="apps-competition"
task="odex"
task="mbppplus"
task="humanevalplus"

for model in "${model_list[@]}"
do
  new_directory="${result_base}"/"${task}"/"${model}"
  if [ ! -d "$new_directory" ]; then
      mkdir -p "$new_directory"
      echo "Directory '$new_directory' created successfully."
  else
      echo "Directory '$new_directory' already exists."
  fi

  CUDA_VISIBLE_DEVICES="${GPU_NUMBER}" accelerate launch  ../main.py \
  --model ../../../models/"${model}" \
  --metric_output_path "${new_directory}"  \
  --save_generations_path "${new_directory}"/generations.json \
  --save_references_path "${new_directory}"/references.json \
  --result_accumulation_path "${result_base}"/"${task}"/original_results.csv \
  --tasks "${task}" \
  --max_length_generation 512 \
  --temperature 0.2 \
  --do_sample True  \
  --n_samples 1 \
  --batch_size 1  \
  --precision bf16  \
  --allow_code_execution  \
  --save_generations  \
  --save_references \
  --trust_remote_code
done
