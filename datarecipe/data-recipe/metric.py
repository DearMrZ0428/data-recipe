import csv, json, os, subprocess
from tqdm import tqdm
import numpy as np

def pass_at_k(n, c, k):
    """
    :param n: total number of samples
    :param c: number of correct samples
    :param k: k in pass@$k$
    """
    if n - c < k:
        return 1.0
    return 1.0 - np.prod(1.0 - k / np.arange(n - c + 1, n + 1))
def calculate_pass_metrics(predictions, references, k):
    correct_predictions = 0
    for preds, ref in zip(predictions, references):
        top_k_preds = preds[:k]
        if ref in top_k_preds:
            correct_predictions += 1
    return pass_at_k(len(references), correct_predictions, k)
