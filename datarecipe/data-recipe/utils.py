import json
from datasets import load_dataset, DatasetDict
from sklearn.model_selection import train_test_split

def load_conala_train_dataset():
    datasets = load_dataset("...../conala", split='train')
    intent_column = "intent"
    code_column = "snippet"
    return datasets, intent_column, code_column
def load_RFconala_train_dataset():
    datasets = load_dataset("...../RFconala")['train']
    intent_column = "prompt"
    code_column = "code"
    return datasets, intent_column, code_column
def load_codealpaca_train_dataset():
    datasets = load_dataset("...../codealpaca-filtered", split='train')
    intent_column = "nl"
    code_column = "cmd"
    return datasets, intent_column, code_column
def load_codealpaca_test_dataset():
    datasets = load_dataset("...../codealpaca-filtered")["test"]
    intent_column = "nl"
    code_column = "cmd"
    return datasets, intent_column, code_column
def load_codealpaca_design_train_dataset():
    datasets = load_dataset("...../codealpaca_design", split='train')
    intent_column = "prompt"
    code_column = "code"
    return datasets, intent_column, code_column
def load_odex_train_dataset():
    dataset = load_dataset("...../odex")["train"]
    intent_column = "intent"
    code_column = "predictions"
    return dataset, intent_column, code_column
def load_humaneval_test_dataset():
    dataset = load_dataset("...../openai_humaneval", split="test")
    intent_column = "prompt"
    code_column = "canonical_solution"
    return dataset, intent_column, code_column
def load_ds_train_dataset():
    datasets = load_dataset("...../ds1000-s")['train']
    intent_column = "instruction"
    code_column = "output"
    return datasets, intent_column, code_column
def load_mbpp_train_dataset():
    datasets = load_dataset("...../mbpp")['train']
    intent_column = "text"
    code_column = "code"
    return datasets, intent_column, code_column
def load_mbppsemantic_train_dataset():
    datasets = load_dataset("...../mbppsemantic")['train']
    intent_column = "prompt"
    code_column = "code"
    return datasets, intent_column, code_column
def load_RFcodealpaca_combine_train_dataset():
    datasets = load_dataset("...../RFcodealpaca_combine", split='train')
    intent_column = "prompt"
    code_column = "code"
    return datasets, intent_column, code_column
def load_RFconala_combine_train_dataset():
    datasets = load_dataset("...../RFconala_combine", split='train')
    intent_column = "prompt"
    code_column = "code"
    return datasets, intent_column, code_column
def load_RFds_combine_train_dataset():
    datasets = load_dataset("...../RFds_combine", split='train')
    intent_column = "prompt"
    code_column = "code"
    return datasets, intent_column, code_column
def load_RFmbpp_combine_train_dataset():
    datasets = load_dataset("...../RFmbpp_combine", split='train')
    intent_column = "prompt"
    code_column = "code"
    return datasets, intent_column, code_column
def load_RFodex_combine_train_dataset():
    datasets = load_dataset("...../RFodex_combine", split='train')
    intent_column = "prompt"
    code_column = "code"
    return datasets, intent_column, code_column


def write_to_csv(file_name, header_list, data):
    import csv
    # Check if the file exists
    try:
        with open(file_name, 'r', newline='') as csvfile:
            reader = csv.reader(csvfile)
            # Check if the header is present
            if not any(reader):
                # Write the header if the file is empty
                with open(file_name, 'a', newline='') as csvfile:
                    csv_writer = csv.writer(csvfile)
                    csv_writer.writerow(header_list)
    except FileNotFoundError:
        # Create the file and write the header if it doesn't exist
        with open(file_name, 'w', newline='') as csvfile:
            csv_writer = csv.writer(csvfile)
            csv_writer.writerow(header_list)

    # Append the data to the CSV file
    with open(file_name, 'a', newline='') as csvfile:
        csv_writer = csv.writer(csvfile)
        csv_writer.writerow(data)

def save_checkpoint_results(dst_path: str, task_name: str, results: dict):
    header_list = list()
    for metric in results[task_name]:
        header_list.append(metric)
    for param in results['config']:
        if param == 'model':
            header_list.append('model_name')
            header_list.append('dataset_name')
            header_list.append('tuning_epoch')
            header_list.append('tuning_batch')
            header_list.append('tuning_grd_acc')
            header_list.append('tuning_learning_rate')
            header_list.append('tuning_weight_decay')
            header_list.append('tuning_save_freq')
            header_list.append('check_point')
        else:
            header_list.append(param)

    csv_line = list()
    for metric in results[task_name]:
        csv_line.append(results[task_name][metric])
    for param in results['config']:
        if param == 'model':
            check_point = results['config'][param].split('/')[-1]
            model_path = results['config'][param].split('/')[-2]
            model_name = model_path.split('_')[0]
            dataset_name = model_path.split('_')[1]
            tuning_epoch_size = model_path.split('_')[2]
            tuning_batch_size = model_path.split('_')[3]
            tuning_grdacc_size = model_path.split('_')[4]
            tuning_learning_rate = model_path.split('_')[5]
            tuning_weight_decay = model_path.split('_')[6]
            tuning_save_freq = model_path.split('_')[7]
            csv_line.extend([model_name, dataset_name, tuning_epoch_size, tuning_batch_size, tuning_grdacc_size, tuning_learning_rate, tuning_weight_decay, tuning_save_freq, check_point])
        else:
            csv_line.append(results['config'][param])
    write_to_csv(dst_path, header_list, csv_line)

def save_original_results(dst_path: str, task_name: str, results: dict):
    # Header creation
    header_list = list()
    for metric in results[task_name]:
        header_list.append(metric)
    for param in results['config']:
        header_list.append(param)

    csv_line = list()
    for metric in results[task_name]:
        csv_line.append(results[task_name][metric])
    for param in results['config']:
        csv_line.append(results['config'][param])
    write_to_csv(dst_path, header_list, csv_line)

def read_file(file_path):
    with open(file_path, 'r', encoding='utf-8') as file:
        content = file.read()
    return content


def write_file(file_path, content):
    with open(file_path, 'w', encoding='utf-8') as file:
        file.write(content)

def write_append_file(file_path, content):
    with open(file_path, 'a', encoding='utf-8') as file:
        file.write(content + '\n')





