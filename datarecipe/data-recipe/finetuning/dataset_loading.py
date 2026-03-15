import random
import torch
import json, sys, os

from tqdm import tqdm
from transformers import AutoTokenizer
from datasets import load_dataset
from utils import *
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.dirname(SCRIPT_DIR))

class BaseDataset(torch.utils.data.Dataset):
    def __init__(self, dataset, max_tokens, tokenizer_path, intent_column, code_column, test_inclusion):
        self.dataset = dataset
        self.max_tokens = max_tokens
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, use_auth_token=True)
        self.samples = []  # Should be set in initialize()

        self.intent_column = intent_column
        self.code_column = code_column
        self.test_inclusion = test_inclusion

        self.initialize(self.tokenizer)


    def initialize(self, tokenizer):
        all_samples = []
        skipped_problems = []
        all_samples_dict = {}
        count = 0
        for idx in tqdm(range(len(self.dataset))):
            sample = self.dataset[idx]
            question_str = sample[self.intent_column]

            try:
                # solutions = json.loads(sample[self.code_column])
                solutions = [sample[self.code_column]]
            except ValueError:
                skipped_problems.append(idx)
                print('Value Error while parsing the solutions...')
                # continue

            if self.test_inclusion == True:
                if 'apps' in self.dataset:
                    starter_code = ("" if len(sample["starter_code"]) == 0 else sample["starter_code"])
                    try:
                        input_outpout = json.loads(sample["input_output"])
                        fn_name = (None if not input_outpout.get("fn_name") else input_outpout["fn_name"])
                    except ValueError:
                        fn_name = None
                    answer_type = ("\nUse Standard Input format\n" if not fn_name else "\nUse Call-Based format\n")
                #TODO
                elif 'xxxxx' in self.dataset:
                    pass

            # Read all the solutions
            for solution in solutions:
                # sample = (question_str, starter_code, solution, answer_type)
                # sample = (question_str, solution, answer_type)
                sample = (question_str, solution)
                # remove samples with long questions
                # q_str = ("\nQUESTION:\n" + question_str + "\n" + starter_code + "\n" + answer_type + "\nANSWER:\n")
                # q_str = ("\nQUESTION:\n" + question_str + "\n" + answer_type + "\nANSWER:\n")
                q_str = ("\nQUESTION:\n" + question_str + "\nANSWER:\n")
                if len(tokenizer(q_str)["input_ids"]) >= self.max_tokens:
                    count += 1
                    continue
                all_samples.append(sample)
                if question_str in all_samples_dict:
                    all_samples_dict[question_str].append(sample)
                else:
                    all_samples_dict[question_str] = [sample]

        print('===========================================================')
        print(f"Loaded {len(all_samples)} samples")
        print(f"Skipped {len(skipped_problems)} problems because no solution was found")
        print(f"Skipped {count} problems because the prompt was too long")
        print('===========================================================')
        self.samples = all_samples
        self.samples_dict = all_samples_dict

    def __len__(self):
        return len(self.samples)

    def pack_samples(self, idx):
        """
        Repeatedly pick question, answer pairs from self.dataroot until we hit max_tokens.
        This will not include the tokens for the QUESTION and ANSWER prompt, as well as the
        self.question_prefix. These will be added later and the total input will be
        truncated if necessary.

        Always include the sample at idx at the beginning.
        """
        curr_num_tokens = 0
        curr_samples = []

        # curr_q, curr_s, curr_a, curr_q_prefix = self.samples[idx]
        curr_q, curr_a = self.samples[idx]

        while curr_num_tokens < self.max_tokens:

            # Never remove. Fixes stalling bug.
            curr_q = curr_q[:150000]
            # curr_s = curr_s[:150000]
            curr_a = curr_a[:150000]

            # TODO change to one tokenizer call
            curr_num_tokens += len(self.tokenizer.tokenize(curr_q))
            # curr_num_tokens += len(self.tokenizer.tokenize(curr_s))
            curr_num_tokens += len(self.tokenizer.tokenize(curr_a))

            # curr_samples.append((curr_q, curr_s, curr_a, curr_q_prefix))
            curr_samples.append((curr_q, curr_a))

            # curr_q, curr_s, curr_a, curr_q_prefix = random.choice(self.samples)
            curr_q, curr_a = random.choice(self.samples)

        return curr_samples

    def __getitem__(self, idx):
        def sample_gpt_task(raw_samples, max_tokens, tokenizer):
            """
            Create the true sample used for the GPT task
            """

            input_ids = []
            label_ids = []

            # for q_str, s_str, a_str, answer_type in raw_samples:
            for q_str, a_str in raw_samples:
                # Loss is not calculated on this
                # q_str = ("\nQUESTION:\n" + q_str + "\n" + s_str + "\n" + answer_type + "\nANSWER:\n")
                q_str = ("\nQUESTION:\n" + q_str + "\n" + "\nANSWER:\n")
                question_token_ids = tokenizer(q_str)["input_ids"]
                answer_token_ids = tokenizer(a_str)["input_ids"] + [tokenizer.eos_token_id]

                input_ids.extend(question_token_ids + answer_token_ids)
                # labels must be of same size as inputs, -100 to ignore first tokens
                label_ids.extend([-100] * len(question_token_ids))
                label_ids.extend(answer_token_ids)

            # Sanity check
            assert len(input_ids) == len(label_ids)

            # Cut off the excess
            input_ids = input_ids[:max_tokens]
            label_ids = label_ids[:max_tokens]

            # TODO replace with a simple HF function/datacollator ?
            return {
                "input_ids": torch.LongTensor(input_ids),
                "labels": torch.LongTensor(label_ids),
            }

        raw_samples = self.pack_samples(idx)
        output_samples = sample_gpt_task(
            raw_samples,
            max_tokens=self.max_tokens,
            tokenizer=self.tokenizer,
        )
        return output_samples

if __name__ == "__main__":
    model = 'Salesforce/codegen-350M-mono'
    dataset_name = 'codealpaca'

    # Do sanity checking
    # dataset = load_dataset(dataset_name, split="train")
    # dataset.shuffle(seed=0)

    test_inclusion = False
    dataset_loading_func = globals().get(f"load_{dataset_name}_train_dataset")
    dataset, intent_column, code_column = dataset_loading_func()


    tokenizer = AutoTokenizer.from_pretrained(model)
    dataset = BaseDataset(dataset, max_tokens=1024, tokenizer_path=model, intent_column=intent_column, code_column=code_column, test_inclusion=test_inclusion)
    # print(dataset)
