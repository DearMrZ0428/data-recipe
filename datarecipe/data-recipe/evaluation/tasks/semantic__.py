"""Program Synthesis with Large Language Models
https://arxiv.org/abs/2108.07732

The benchmark consists of around 1,000 crowd-sourced Python programming problems,
designed to be solvable by entry level programmers, covering programming fundamentals,
standard library functionality, and so on. Each problem consists of a task description,
code solution and 3 automated test cases. As described in the paper, a subset of the data
has been hand-verified by the authors.

Homepage:: https://github.com/google-research/google-research/tree/master/mbpp
"""

from evaluation.base import Task
from evaluation.tasks.custom_metrics.code_eval import compute_code_eval

_CITATION = """
@article{semantic2024,
  title={Semantic},
  author={Semantic},
  journal={Semantic},
  year={2024}
}
"""


class SEMANTIC(Task):
    DATASET_PATH = "/path/to/the/semantic"
    def __init__(self):
        super().__init__(
            stop_words=["\nclass", "\nassert", '\n"""', "\nprint", "\nif", "\n<|/", "\n```"],
            requires_execution=True,
        )

    def get_dataset(self):
        # return self.dataset["test"]
        # print(self.dataset)
        dataset = self.dataset['test']
        assert (
                len(dataset) == 500
        ), "please ensure you have the latest version of SEMANTIC dataset, try deleting its old cache"
        return dataset

    def get_prompt(self, doc):
        pre_prompt = '''Please answer either [POSITIVE] or [NEGATIVE]. If the following text and code are correlated, [POSITIVE], [NEGATIVE] otherwise. DO NOT REPEAT THE INPUT.'''
        query = doc["query"]
        prompt = f'"""\n{pre_prompt}\n{query}"""\n'
        return prompt

    def get_reference(self, doc):
        return doc["label"]

    def postprocess_generation(self, generation, idx):
        """Defines the postprocessing for a LM generation.
        :param generation: str
            code generation from LM
        :param idx: int
            index of doc in the dataset to which the generation belongs
        """
        prompt = self.get_prompt(self.dataset["test"][idx])
        generation = generation[len(prompt) :]
        return self._stop_at_stop_token(generation, self.stop_words)


    def process_results(self, generations, references):
        """Takes the list of LM generations and evaluates them against ground truth references,
        returning the metric for the generations.
        :param generations: list(list(str))
            list of lists containing generations
        :param references: list(str)
            list of str containing refrences
        """
        pass
