"""Command-line options. The defaults are the values used in the paper unless scripts/run.sh sets another one."""
import argparse

# number of users and items of each stream (ids start at 1; 0 is padding)
DATASETS = {
    'amazon_vg_gts':     {'max_user': 11657,  'max_item': 5335},      # Amazon Video Games, blocks 0-3
    'amazon_movies_gts': {'max_user': 126604, 'max_item': 56602},     # Amazon Movies & TV, blocks 0-5
}


def get_config():
    p = argparse.ArgumentParser()

    # data
    p.add_argument('--data_folder', type=str, default='./datasets')
    p.add_argument('--data', type=str, required=True, choices=sorted(DATASETS))
    p.add_argument('--num_block', type=int, required=True, help='number of blocks, block 0 included')
    p.add_argument('--window_size', type=int, default=10, help='input length')
    p.add_argument('--valid_users', type=int, default=2000,
                   help='users per block whose last training target is held out for validation')

    # training
    p.add_argument('--num_train_neg', type=int, default=2, help='sampled negatives per target')
    p.add_argument('--batch_size', type=int, default=256)
    p.add_argument('--lr', type=float, default=0.0005)
    p.add_argument('--reg', type=float, default=0., help='weight decay of AdamW in blocks 1 and later')
    p.add_argument('--max_epoch', type=int, default=100)
    p.add_argument('--val_cycle', type=int, default=5, help='validate every this many epochs')
    p.add_argument('--warm_epoch', type=int, default=10, help='no early stopping before this epoch')
    p.add_argument('--early_stop', type=int, default=10, help='stop after this many epochs without improvement')
    p.add_argument('--random_seed', type=int, default=0)
    p.add_argument('--device', type=str, default='0', help="GPU index, or 'cpu'")
    p.add_argument('--eval_K_list', type=lambda s: [int(x) for x in s.split(',')], default=[5, 10, 20])

    # output
    p.add_argument('--cl_result_save_path', type=str, default=None, help='CSV of RA / LA / H_mean after each block')
    p.add_argument('--d0_ckpt', type=str, default=None,
                   help='block-0 model: loaded if the file exists, else block 0 is trained and stored here. '
                        'Methods that share a block-0 model start from the same file.')

    # model
    p.add_argument('--model', type=str, default='SASRec', choices=['SASRec', 'CSTRec'])
    p.add_argument('--CL', type=str, default='none', choices=['none', 'Replay', 'ADER', 'RAIE', 'CSTRec', 'L2P'],
                   help='none: fine-tuning. L2P: L2P4Rec. CSTRec goes with --model CSTRec.')
    p.add_argument('--hidden_dims', type=int, default=64)
    p.add_argument('--dropout_rate', type=float, default=0.1)
    p.add_argument('--num_layers', type=int, default=2)
    p.add_argument('--num_heads', type=int, default=2)
    p.add_argument('--lm_emb', type=str, default=None,
                   help='.npy of item text embeddings Z (row i = item i, row 0 = padding). '
                        'The item vectors become W Z with a trained linear map W.')

    # Replay, Retraining, ADER, RAIE
    p.add_argument('--replay_total', type=int, default=None,
                   help='Replay and RAIE: number of stored training sequences over all past blocks')
    p.add_argument('--retrain_d0', action='store_true',
                   help='Retraining: with --CL Replay, restart every block from the block-0 model and train on the '
                        'training sequences of all blocks after block 0 (--replay_total must hold all of them)')
    p.add_argument('--ader_exemplar_size', type=int, default=200, help='ADER: number of exemplars')
    p.add_argument('--ader_lambda', type=float, default=0.8, help='ADER: base weight of the distillation loss')
    p.add_argument('--lora_r', type=int, default=8, help='RAIE: LoRA rank (alpha = 2r)')

    # CSTRec
    p.add_argument('--num_CSR_layer', type=int, default=2)
    p.add_argument('--num_CSR_head', type=int, default=2)
    p.add_argument('--CSR_std_lambda', type=float, default=0.)
    p.add_argument('--use_csn', action='store_true', help='continual sequential normalization')
    p.add_argument('--update', action='store_true', help="update the users' history states at the start of a block")
    p.add_argument('--num_C', type=int, default=30, help='number of current interests')
    p.add_argument('--C_length', type=int, default=20)
    p.add_argument('--num_H', type=int, default=30, help='number of historical interests')
    p.add_argument('--H_length', type=int, default=10)
    p.add_argument('--matching_loss_lambda', type=float, default=0.001)
    p.add_argument('--update_current_cycle', type=int, default=5)
    p.add_argument('--update_historical_cycle', type=int, default=5)
    p.add_argument('--PKA', action='store_true', help="initialize new users' history from their neighbors")
    p.add_argument('--num_PKA_neighbor', type=int, default=20)
    p.add_argument('--PKA_cycle', type=int, default=5)
    p.add_argument('--CSR_temperature', type=float, default=1.0)
    p.add_argument('--cst_drop_test_ctx', action='store_true',
                   help="leave the earlier blocks' test targets out of the sequences that update the user memory")

    # L2P4Rec and its ablations
    p.add_argument('--freeze_after_d0', action='store_true',
                   help='freeze the backbone and the input item vectors after block 0 (implied by --CL L2P). '
                        'With --CL none this is L2P4Rec without the prompt pool.')
    p.add_argument('--untie_output', action='store_true',
                   help='train output item vectors apart from the input vectors after block 0 '
                        '(needed with --freeze_after_d0)')
    p.add_argument('--freeze_new_items', action='store_true',
                   help='input vectors of items that appear after block 0 stay at their initial value '
                        '(W Z with --lm_emb); without it they are trained')
    p.add_argument('--l2p_pool_size', type=int, default=4, help='number of prompts M')
    p.add_argument('--l2p_top_k', type=int, default=1, help='prompts selected per input N')
    p.add_argument('--l2p_prompt_len', type=int, default=2, help='tokens per prompt L_p')
    p.add_argument('--l2p_lambda', type=float, default=0.5, help='weight of the key-matching loss')
    p.add_argument('--l2p_lr', type=float, default=0.03, help='learning rate of the prompts and keys')
    p.add_argument('--out_lr', type=float, default=None, help='learning rate of the output item vectors (default: --lr)')
    p.add_argument('--l2p_random_select', action='store_true',
                   help='ablation: select prompts at random instead of by the query')

    args = p.parse_args()
    args.max_user, args.max_item = DATASETS[args.data]['max_user'], DATASETS[args.data]['max_item']
    if args.CL == 'L2P':
        args.freeze_after_d0 = True
    if args.out_lr is None:
        args.out_lr = args.lr

    assert (args.model == 'CSTRec') == (args.CL == 'CSTRec'), '--model CSTRec goes with --CL CSTRec'
    assert not args.freeze_after_d0 or (args.untie_output and args.CL in ('none', 'L2P')), \
        '--freeze_after_d0 needs --untie_output and --CL none or L2P'
    assert not args.untie_output or args.freeze_after_d0, '--untie_output needs --freeze_after_d0 or --CL L2P'
    assert args.CL != 'RAIE' or args.replay_total, '--CL RAIE needs --replay_total'
    assert args.CL != 'Replay' or args.replay_total, '--CL Replay needs --replay_total'
    assert not args.retrain_d0 or args.CL == 'Replay', '--retrain_d0 needs --CL Replay'
    return args
