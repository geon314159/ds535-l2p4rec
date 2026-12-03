"""Train one method on a stream of blocks and evaluate it after every block.

For each block: build the block's dataset, train (or load the block-0 model), update the method's buffer,
then evaluate on the validation and test sets of all blocks seen so far (RA, LA, H_mean)."""
import os
from copy import deepcopy
from datetime import timedelta
from time import time

import numpy as np
import pandas as pd
import torch
from torch.nn import BCEWithLogitsLoss
from torch.optim import Adam, AdamW
from torch.utils.data import DataLoader

from cl.ader import AderDataset, ExemplarBuffer
from cl.l2p import PromptPool
from cl.raie import RAIE
from cl.replay import ReplayBuffer
from config import get_config
from data_loader import BlockDataset, MixedDataset
from eval_utils import continual_evaluate
from gts_split import eval_target_events, load_windows
from models.CSR import CSR
from models.item_table import ItemTable
from models.lm_item_emb import LMItemEmb
from models.SASRec import SASRec
from train_utils import train
from utils import cl_result_to_csv, load_pickle, print_cl_result, print_command_with_args, set_random_seed

# options that decide the block-0 model; a stored block-0 model is loaded only if they agree
D0_KEYS = ('data', 'window_size', 'valid_users', 'num_train_neg', 'batch_size', 'lr', 'max_epoch', 'val_cycle',
           'warm_epoch', 'early_stop', 'random_seed', 'model', 'hidden_dims', 'dropout_rate', 'num_layers', 'num_heads')


def build_model(args, device):
    if args.model == 'CSTRec':
        model = CSR(args.max_user, args.max_item, args.hidden_dims, args.num_CSR_layer, args.num_CSR_head,
                    args.dropout_rate, args.window_size, args.CSR_std_lambda, args.num_PKA_neighbor,
                    args.CSR_temperature, True, True, args.num_C, args.C_length, args.num_H, args.H_length,
                    args.matching_loss_lambda, device)
        model.toggle_csn(args.use_csn)
        return model
    return SASRec(args.max_item, args.hidden_dims, args.num_layers, args.num_heads, args.dropout_rate,
                  args.window_size, device)


def d0_mismatch(saved, args):
    """{option: (now, stored)} for the block-0 options that differ from those of a stored block-0 model."""
    now = vars(args)
    diff = {k: (now[k], saved[k]) for k in D0_KEYS if k in saved and saved[k] != now[k]}
    if bool(saved.get('lm_emb')) != bool(args.lm_emb):
        diff['lm_emb'] = (args.lm_emb, saved.get('lm_emb'))
    return diff


def loader(dataset, args, shuffle):
    return DataLoader(dataset, args.batch_size, shuffle=shuffle, drop_last=False, pin_memory=True, num_workers=1)


def main(args):
    set_random_seed(args.random_seed)
    device = torch.device('cpu' if args.device == 'cpu' or not torch.cuda.is_available() else f'cuda:{args.device}')
    if device.type == 'cuda':
        torch.cuda.set_device(device)       # the negative sampler allocates on the current device
    print(f'[Device: {device} | Seed: {args.random_seed}]')
    print(f'[Model: {args.model} | CL: {args.CL}]')

    model = build_model(args, device)
    if args.lm_emb:
        model.item_emb = LMItemEmb(np.load(args.lm_emb), args.hidden_dims)
        assert model.item_emb.Z.shape[0] == args.max_item + 1, 'the embedding file needs max_item + 1 rows'
    model = model.to(device)
    criterion = BCEWithLogitsLoss()

    # losses printed per epoch
    losses = {'total_loss': 0., 'pos_loss': 0., 'neg_loss': 0.}
    if args.CL == 'ADER':
        losses['kd_loss'] = 0.
    if args.CL in ('CSTRec', 'L2P'):
        losses['matching_loss'] = 0.
    if args.model == 'CSTRec':
        losses['std_loss'] = 0.

    replay_buffer = ReplayBuffer(args.replay_total) if args.CL in ('Replay', 'RAIE') else None
    ader_buffer = ExemplarBuffer(args.ader_exemplar_size) if args.CL == 'ADER' else None
    raie = None
    frozen_optimizer = None     # --freeze_after_d0: one Adam kept over blocks 1 and later
    retrain_state = None        # --retrain_d0: the block-0 model

    data_path = os.path.join(args.data_folder, args.data)
    windows = load_windows(os.path.join(data_path, 'meta.json'))
    test_events = set()                 # test targets of the blocks so far; never used as training targets
    seen_user_ids, seen_item_ids = set(), set()
    seen_train_item_ids = set()         # items that have appeared in training data: candidates of the negative sampler
    seen_item_ids_list = []             # per block: items seen up to the block (training and test windows)
    seen_train_item_ids_list = []       # per block: items seen in training data up to the block (seen / unseen targets)
    user_hist_items = {}                # user -> items of the earlier blocks
    eval_dataloader_list = []
    metrics = [f'{m}@{k}' for k in args.eval_K_list for m in ('H', 'M', 'N')]
    prev_valid_LA_sum = {m: 0. for m in metrics}
    prev_test_LA_sum = {m: 0. for m in metrics}
    cl_total_test_result = []
    epoch_log = []

    for block_id in range(args.num_block):
        print(f'\n[Train_block_id:{block_id}]')
        block_t0 = time()

        # ── data ──────────────────────────────────────────────────────────────
        window = windows[block_id]
        block = load_pickle(os.path.join(data_path, f'block_{block_id}'))
        eval_block = load_pickle(os.path.join(data_path, f'block_{block_id}_eval')) if window.has_eval else None
        cur_user_ids = set(block.user_id)
        cur_item_ids = set(block.item_id)
        if eval_block is not None:
            cur_item_ids |= set(eval_block.item_id)
        new_user_ids = cur_user_ids - seen_user_ids
        print(f'user:{len(cur_user_ids)}(new:{len(new_user_ids)}), item:{len(cur_item_ids)}, interactions:{len(block)}')
        new_train_ids = set(block.item_id) - seen_train_item_ids
        seen_train_item_ids |= set(block.item_id)

        dataset = BlockDataset(block, eval_block, window, args.window_size, args.num_train_neg, args.random_seed,
                               device, excluded_target_events=test_events, valid_users=args.valid_users,
                               drop_test_targets_from_context=args.cst_drop_test_ctx)
        # the next block's training data starts inside this block's test window, so these events are excluded there
        test_events |= eval_target_events(eval_block)

        if args.freeze_after_d0 and block_id >= 1:
            table = model.item_table.add_block(block_id, new_train_ids)     # input vectors of the new items
            if args.freeze_new_items:
                table.weight.requires_grad_(False)
            else:
                frozen_optimizer.add_param_group({'params': [table.weight], 'lr': args.lr, 'weight_decay': 0.0})

        seen_user_ids |= cur_user_ids
        seen_item_ids |= cur_item_ids
        seen_item_ids_list.append(set(seen_item_ids))
        seen_train_item_ids_list.append(set(seen_train_item_ids))

        # Negatives come from all items seen in training data so far, not only this block's, because the
        # evaluation ranks all seen items. A user's items of the earlier blocks are never that user's negatives.
        dataset.train_seq_items = set(seen_train_item_ids)
        dataset.user_prev_items = {u: set(items) for u, items in user_hist_items.items()}
        for u, items in dataset.User.items():
            user_hist_items.setdefault(u, set()).update(items)

        dataloader = loader(dataset, args, shuffle=True)
        eval_dataloader_list.append(deepcopy(loader(dataset, args, shuffle=False)))
        new_user_ids &= set(dataset.user_context)

        if block_id >= 1:
            # The original code evaluated the new users here, which drew one number from the global random
            # generator. The evaluation is removed; the draw is kept so that results match the paper's runs.
            torch.empty((), dtype=torch.int64).random_()

        if args.model == 'CSTRec' and block_id >= 1 and args.update:
            model.update_history(eval_dataloader_list[-2])

        # ── training data with past instances ─────────────────────────────────
        if args.CL == 'Replay' and block_id >= 1 and len(replay_buffer) > 0:
            dataloader = loader(MixedDataset(dataset, replay_buffer.get()), args, shuffle=True)
        if args.CL == 'ADER':
            model.lambda_kd = 0.0
            if block_id >= 1 and len(ader_buffer) > 0:
                old_items, cur_items = len(seen_item_ids_list[-2]), len(seen_item_ids_list[-1])
                n_ex, n_train = len(ader_buffer), len(dataset.data_instances)
                model.lambda_kd = args.ader_lambda * ((old_items / cur_items) * (n_ex / n_train)) ** 0.5
                print(f'\t[ADER] lambda_kd={model.lambda_kd:.4f} | exemplar={n_ex} | train={n_train}')
                dataloader = loader(AderDataset(dataset, ader_buffer, args.max_item), args, shuffle=True)
        print(f'# data_instances: {len(dataset)}')

        # ── train ─────────────────────────────────────────────────────────────
        if block_id == 0 and args.d0_ckpt and os.path.exists(args.d0_ckpt):
            ck = torch.load(args.d0_ckpt, map_location=device)
            diff = d0_mismatch(ck['args'], args)
            assert not diff, f'{args.d0_ckpt} was trained with other block-0 options (now, stored): {diff}'
            epoch_log += ck['train_results']
            model.load_state_dict(ck['state'])
            print(f'\t[D0 ckpt] loaded {args.d0_ckpt}')
        elif args.CL == 'RAIE' and block_id >= 1:
            # backbone frozen; RAIE trains its adapters and the target items' rows
            ds = MixedDataset(dataset, replay_buffer.get()) if len(replay_buffer) > 0 else dataset
            raie.train_block(ds, len(dataset.data_instances), dataset.valid_instances, seen_item_ids_list[-1],
                             block_id, test=dataset.eval_instances)
        else:
            frozen = args.freeze_after_d0 and block_id >= 1
            if frozen:
                optimizer = frozen_optimizer
            else:
                if args.retrain_d0 and block_id >= 1:
                    model.load_state_dict(retrain_state)
                optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=0.0 if block_id == 0 else args.reg)
            best_model_param, train_results, best_optimizer_state = train(
                dataloader, model, device, criterion, optimizer, losses, block_id,
                eval_dataloader_list, seen_item_ids_list, new_user_ids, args)
            epoch_log += train_results
            model.load_state_dict(best_model_param)
            model = model.to(device)
            if block_id == 0 and args.d0_ckpt:
                tmp = f'{args.d0_ckpt}.tmp{os.getpid()}'        # another run never reads a half-written file
                torch.save({'state': best_model_param, 'train_results': train_results,
                            'args': {k: getattr(args, k) for k in D0_KEYS + ('lm_emb',)}}, tmp)
                os.replace(tmp, args.d0_ckpt)
                print(f'\t[D0 ckpt] saved {args.d0_ckpt}')
            if frozen:
                # Adam continues from the best epoch, like the parameters
                frozen_optimizer.load_state_dict(best_optimizer_state)

        # ── after training: adapters and buffers ──────────────────────────────
        if args.CL == 'RAIE' and block_id == 0:
            raie = RAIE(model, args)
        if args.CL == 'Replay' and not (args.retrain_d0 and block_id == 0):
            replay_buffer.add(dataset)
            assert not args.retrain_d0 or replay_buffer.is_complete(), '--replay_total is too small for --retrain_d0'
        if args.CL == 'RAIE':
            replay_buffer.add(dataset)
        if args.CL == 'ADER':
            ader_buffer.rebuild(dataset, model, device, seen_item_ids_list[-1])

        # ── evaluation on all blocks so far ───────────────────────────────────
        print('\n\t[Best valid result]')
        cl_valid, valid_blocks = continual_evaluate(prev_valid_LA_sum, block_id, eval_dataloader_list,
                                                    seen_item_ids_list, model, device, args, 'Valid',
                                                    seen_train_item_ids_list)
        print_cl_result(valid_blocks, cl_valid)
        cl_test, test_blocks = continual_evaluate(prev_test_LA_sum, block_id, eval_dataloader_list,
                                                  seen_item_ids_list, model, device, args, 'Test',
                                                  seen_train_item_ids_list)
        print_cl_result(test_blocks, cl_test)
        cl_total_test_result.append(cl_test)
        for m in metrics:       # LA uses each block's result right after its own training
            prev_valid_LA_sum[m] += valid_blocks[f'block_{block_id}'][m]
            prev_test_LA_sum[m] += test_blocks[f'block_{block_id}'][m]

        if args.cl_result_save_path:
            cl_result_to_csv(cl_total_test_result, args.eval_K_list, file_path=args.cl_result_save_path)
            pd.DataFrame(epoch_log).to_csv(
                os.path.join(os.path.dirname(args.cl_result_save_path), f'train_log_rs{args.random_seed}.csv'),
                index=False)
        print(f'[Block Time] block_{block_id}: {timedelta(seconds=time() - block_t0)}')

        # ── end of block 0: set up what a method adds to the block-0 model ────
        if block_id == 0:
            if args.retrain_d0:
                retrain_state = deepcopy(model.state_dict())
            if args.d0_ckpt:
                # the same random state whether block 0 was trained or loaded (prompt initialization below)
                set_random_seed(args.random_seed)
            if args.freeze_after_d0:
                for p in model.parameters():
                    p.requires_grad_(False)
                model.item_table = ItemTable(model.item_emb.weight, sorted(seen_train_item_ids)).to(device)
                groups = []
                if args.CL == 'L2P':
                    model.prompt_pool = PromptPool(args.l2p_pool_size, args.l2p_top_k, args.l2p_prompt_len,
                                                   args.hidden_dims).to(device)
                    model.prompt_pool.random_select = args.l2p_random_select
                    model.l2p_lambda = args.l2p_lambda
                    groups.append({'params': [model.prompt_pool.P, model.prompt_pool.K], 'lr': args.l2p_lr})
                # output item vectors start from the block-0 item vectors and are trained apart from the inputs
                model.out_emb = torch.nn.Embedding.from_pretrained(
                    model.item_table.full_matrix().clone(), freeze=False).to(device)
                groups.append({'params': [model.out_emb.weight], 'lr': args.out_lr})
                frozen_optimizer = Adam(groups, weight_decay=0.0)


if __name__ == '__main__':
    args = get_config()
    t0 = time()
    print_command_with_args(args, start=True)
    main(args)
    print_command_with_args(args, start=False)
    print(f'[Total time] {timedelta(seconds=time() - t0)}')
