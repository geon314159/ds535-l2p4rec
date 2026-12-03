"""Training loop of one block: epochs, validation every few epochs, early stopping."""
from copy import deepcopy
from time import time

from tqdm import tqdm

from eval_utils import evaluate
from utils import get_gpu_memory


def train_epoch(dataloader, model, device, criterion, optimizer, epoch_losses):
    start = time()
    dataloader.dataset.mode = 'Train'
    print('\t[Negative Sampling]')
    dataloader.dataset.neg_sampling_train()      # new negatives every epoch

    model.train()
    for batch in tqdm(dataloader):
        batch = {k: v.to(device) for k, v in batch.items()}
        batch_losses = model.loss(criterion, **batch)
        optimizer.zero_grad()
        if batch_losses['total_loss'].requires_grad:
            batch_losses['total_loss'].backward()
            optimizer.step()
        for key in epoch_losses:
            if key in batch_losses:
                epoch_losses[key] += batch_losses[key].item()

    for key in epoch_losses:
        epoch_losses[key] = round(epoch_losses[key] / len(dataloader), 4)
    epoch_losses['training_time'] = f'{time() - start:.4f} secs'
    return epoch_losses


def train(dataloader, model, device, criterion, optimizer, losses, block_id,
          eval_dataloader_list, seen_item_ids_list, new_user_ids, args):
    """Train one block. Returns the parameters and the optimizer state of the epoch with the best validation
    Hit@20 on this block, and the per-epoch losses. The optimizer state is returned because the frozen-backbone
    methods keep one Adam across blocks and must restore it together with the parameters."""
    patience = 0
    best_valid_score = -1.0     # below any score, so the first validation is always stored
    best_model_param = deepcopy({k: v.cpu() for k, v in model.state_dict().items()})
    best_optimizer_state = deepcopy(optimizer.state_dict())
    train_results = []
    is_cstrec = args.CL == 'CSTRec'
    if is_cstrec:
        model.block_id = block_id

    best_epoch = 0
    for epoch in range(1, args.max_epoch + 1):
        print(f'\n\t[Epoch:{epoch}/{args.max_epoch}]')

        # CSTRec: refresh the pool assignments at the first epoch and then every few epochs
        if is_cstrec and block_id >= 1 and (epoch - 1) % args.update_current_cycle == 0:
            model.get_current_interests(eval_dataloader_list[-1])
        if is_cstrec and model.use_history and (epoch - 1) % args.update_historical_cycle == 0:
            model.get_historical_interests(eval_dataloader_list[-1])
        if is_cstrec and block_id >= 1 and args.PKA and (epoch - 1) % args.PKA_cycle == 0:
            model.update_history_new_users(eval_dataloader_list[-1], new_user_ids)

        epoch_result = train_epoch(dataloader, model, device, criterion, optimizer, deepcopy(losses))
        print(f'\t{epoch_result}')
        epoch_result['block_id'] = block_id
        epoch_result['epoch'] = epoch
        train_results.append(deepcopy(epoch_result))

        if epoch == 1 or epoch % args.val_cycle == 0:
            print('\n\t[Valid]')
            eval_result = evaluate(model, eval_dataloader_list[-1], seen_item_ids_list[-1], device,
                                   args.eval_K_list, mode='Valid')
            print(f'\t\t[block_{block_id}] {eval_result}')
            target_score = eval_result['H@20']

            if best_valid_score < target_score:
                print(f'\n\t\tBest: {best_valid_score:.4f} → {target_score:.4f}')
                best_valid_score, best_epoch = target_score, epoch
                best_model_param = deepcopy({k: v.cpu() for k, v in model.state_dict().items()})
                best_optimizer_state = deepcopy(optimizer.state_dict())
                patience = 0
            elif epoch > args.warm_epoch:
                patience += args.val_cycle
                print(f'\n\t\t[Patience:{patience}/{args.early_stop}]')
                if patience >= args.early_stop:
                    print('\t[Early Stopping]')
                    break

        get_gpu_memory()

    print(f'\t[train end] block {block_id}: best_epoch={best_epoch} last_epoch={epoch} best_valid={best_valid_score:.4f}')
    return best_model_param, train_results, best_optimizer_state
