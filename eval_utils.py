"""Evaluation: full ranking over the items seen so far, and RA / LA / H over the blocks."""
from copy import deepcopy
from time import time

import numpy as np
import torch
from tqdm import tqdm


def _metrics_from_ranks(ranks, eval_K_list):
    """Hit, MRR and NDCG at each K from 1-based target ranks."""
    out = {}
    mrr_base = 1 / ranks
    ndcg_base = (1 / np.log2(ranks + 1)) / (1 / np.log2(1 + 1))
    for K in eval_K_list:
        hit = ranks <= K
        out[f"H@{K}"] = round(hit.mean(), 4)
        out[f"M@{K}"] = round((mrr_base * hit).mean(), 4)
        out[f"N@{K}"] = round((ndcg_base * hit).mean(), 4)
    return out


def evaluate(model, dataloader, seen_item_ids, device, eval_K_list, mode, train_item_ids=None):
    """Rank every candidate item for each target of the loader's dataset in `mode` ('Valid' or 'Test').

    seen_item_ids: the candidates, i.e. all items that have appeared in the stream up to the evaluated block
    (its test window included). Items the user has already interacted with stay among the candidates.
    train_item_ids: if given, Hit@K is also reported separately for seen targets (the item is in this set, the
    items of the training data up to the evaluated block) and unseen targets."""
    start = time()
    ranks, targets = [], []
    model.eval()
    keep_mask = None

    with torch.no_grad():
        dataloader.dataset.mode = mode
        for batch in tqdm(dataloader):
            batch = {key: value.to(device) for key, value in batch.items()}
            scores = model.predict(**batch)
            target_items = batch['target_item']

            if keep_mask is None:
                keep_mask = torch.zeros(scores.shape[1], dtype=torch.bool, device=scores.device)
                keep_mask[torch.tensor(list(seen_item_ids), dtype=torch.long, device=scores.device)] = True
                keep_mask[0] = False      # padding

            non_pad = target_items.view(-1) != 0
            assert keep_mask[target_items.view(-1)[non_pad]].all(), 'a test target is not among the candidates'
            scores[:, ~keep_mask] = -np.inf

            sorted_indices = torch.argsort(scores, descending=True, dim=1)
            pos_rank = (sorted_indices == target_items.view(-1, 1)).nonzero()[:, 1] + 1     # 1-based
            ranks = np.append(ranks, pos_rank[non_pad].cpu().numpy())
            targets.append(target_items.view(-1)[non_pad].cpu().numpy())

    targets = np.concatenate(targets) if targets else np.array([], dtype=np.int64)
    result = _metrics_from_ranks(ranks, eval_K_list)

    if train_item_ids is not None and len(ranks) > 0:
        seen = np.isin(targets, np.fromiter(train_item_ids, dtype=np.int64))
        for tag, sel in (('seen', seen), ('unseen', ~seen)):
            result[f'n_{tag}'] = int(sel.sum())      # an empty group reports 0.0; use n_* to tell
            sub = _metrics_from_ranks(ranks[sel], eval_K_list) if sel.any() else {}
            for K in eval_K_list:
                result[f"H@{K}_{tag}"] = sub.get(f"H@{K}", 0.0)

    result["infer_time"] = f"{time() - start:.4f} secs"
    return result


def continual_evaluate(prev_LA_sum, cur_block_id, eval_dataloader_list, seen_item_ids_list, model, device, args, mode,
                       train_item_ids_list):
    """Evaluate the current model on blocks 0..cur_block_id.

    RA: mean over these blocks of the current model's metric. LA: mean over these blocks of the metric each block
    had right after its own training (prev_LA_sum holds the sum over the earlier blocks). H_mean: their harmonic mean.
    Returns ({'RA', 'LA', 'H_mean'}, {block name: metrics})."""
    print(f"\n\t[{mode}]")
    LA = deepcopy(prev_LA_sum)
    RA = {key: 0. for key in LA}
    H_mean = {}
    block_results = {}

    for b in range(cur_block_id + 1):
        result = evaluate(model, eval_dataloader_list[b], seen_item_ids_list[b], device, args.eval_K_list, mode,
                          train_item_ids=train_item_ids_list[b])
        block_results[f"block_{b}"] = result
        for metric in RA:
            RA[metric] += result[metric]
            if b == cur_block_id:
                LA[metric] += result[metric]

    n_blocks = (cur_block_id + 1e-8) + 1
    for metric in RA:
        RA[metric] /= n_blocks
        LA[metric] /= n_blocks
        H_mean[metric] = (2 * RA[metric] * LA[metric]) / (RA[metric] + LA[metric] + 1e-8)
        RA[metric] = round(RA[metric], 4)
        LA[metric] = round(LA[metric], 4)
        H_mean[metric] = round(H_mean[metric], 4)

    return {'RA': RA, 'LA': LA, 'H_mean': H_mean}, block_results
