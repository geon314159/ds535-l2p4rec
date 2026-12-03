import gc
import pickle
import random
import sys
from datetime import datetime

import numpy as np
import pandas as pd
import torch


def print_command_with_args(args, start):
    print("\n[Running start]" if start else "\n[Running end]")
    print(f"[Time] {datetime.now()}")
    print(f"[CMD] {'python -u ' + ' '.join(sys.argv)}")
    print(f"[Args] {vars(args)}\n")


def load_pickle(path):
    file_path = path + ".pickle"
    with open(file_path, "rb") as f:
        data = pickle.load(f)
    print(f"[LOAD] {file_path}")
    return data


def set_random_seed(random_seed):
    torch.manual_seed(random_seed)
    torch.cuda.manual_seed(random_seed)
    torch.cuda.manual_seed_all(random_seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    np.random.seed(random_seed)
    random.seed(random_seed)


def get_gpu_memory():
    gc.collect()
    torch.cuda.empty_cache()


def print_cl_result(block_results, cl_result):
    """Per-block metrics, then RA / LA / H_mean. scripts/summarize.py reads these lines from the log."""
    for key, item in block_results.items():
        print(f"\t\t[Eval_{key}]")
        print(f"\t\t{item}\n")
    print("\t\t[CL Result]")
    for cl_metric in ["RA", "LA", "H_mean"]:
        print(f"\t\t{cl_metric}: {cl_result[cl_metric]}")


def cl_result_to_csv(cl_total_test_result, eval_K_list, file_path):
    """One column per (block, RA | LA | H_mean), one row per metric@K."""
    rs_metrics = [f"{M}@{K}" for K in eval_K_list for M in ["H", "M", "N"]]
    df = pd.DataFrame(index=rs_metrics)
    for block_id, block_cl_result in enumerate(cl_total_test_result):
        for cl_metric, values in block_cl_result.items():
            for rs_metric, value in values.items():
                df.at[rs_metric, f'After D{block_id} {cl_metric}'] = value
    num_block = len(cl_total_test_result)
    col_1 = [f"After D{i}" for i in range(num_block) for _ in range(3)]
    col_2 = ["RA", "LA", "H_mean"] * num_block
    df.columns = pd.MultiIndex.from_arrays([col_1, col_2])
    df.to_csv(file_path, header=True)
    print(f"[SAVE CL Result as DataFrame into CSV] {file_path}")


def pairwise_cos_distance(x1, x2):
    """Cosine distance (0 to 2) between every row of x1 and every row of x2."""
    return 1 - torch.mm(L2_normalization(x1), L2_normalization(x2).T)


def L2_normalization(x):
    norms = torch.clamp(torch.norm(x, dim=-1, keepdim=True), min=1e-8)
    return x / norms + 1e-8
