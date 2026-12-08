"""Rebuild the tables of the paper from the run logs.

    python scripts/summarize.py results

Expects results/<stream>/<row>/log_rs<seed>.txt as written by scripts/run_all.sh
(stream: vg, movies; rows: see ROWS below). Rows or seeds that are missing are skipped.

a[t][b] is a metric on the test targets of block b after training block t.
RA_t = mean_b<=t a[t][b], LA_t = mean_b<=t a[b][b], H_t = harmonic mean of RA_t and LA_t.
Mean and population standard deviation are taken over the seeds.
"""
import ast
import re
import sys
from pathlib import Path

import numpy as np

STREAMS = {'vg': ('Video Games', 3), 'movies': ('Movies & TV', 5)}   # name, last block T
MAIN = [('retrain', 'Retraining'), ('ft', 'Fine-tuning'), ('replay2', 'Replay (2%)'), ('replay10', 'Replay (10%)'),
        ('ader2', 'ADER (2%)'), ('ader10', 'ADER (10%)'), ('raie', 'RAIE'), ('cstrec', 'CSTRec'), ('l2p4rec', 'L2P4Rec (Ours)')]
MAIN_LM = [('lm_ft', 'Fine-tuning'), ('lm_replay2', 'Replay (2%)'), ('lm_replay10', 'Replay (10%)'),
           ('lm_ader2', 'ADER (2%)'), ('lm_ader10', 'ADER (10%)'), ('lm_raie', 'RAIE'), ('lm_cstrec', 'CSTRec'),
           ('l2p4rec', 'L2P4Rec (Ours)')]
ABLATION = [('l2p4rec', 'L2P4Rec (Ours)'), ('nopool', 'without prompt pool'), ('oneprompt', 'one shared prompt'),
            ('random', 'pool of four, random selection')]
ID_TABLE = [('id_nopool', 'ID, without pool'), ('id_pool', 'ID, with pool'), ('nopool', 'Language, without pool'),
            ('l2p4rec', 'Language, with pool = L2P4Rec (Ours)')]


def test_matrix(log_text):
    """{t: {b: metrics}} from the [Test] part of every training block in a log."""
    parts = re.split(r'\[Train_block_id:(\d+)\]', log_text)
    m = {}
    for i in range(1, len(parts), 2):
        t, body = int(parts[i]), parts[i + 1]
        if '[Test]' not in body:
            continue
        test = body.split('[Test]')[-1].split('[CL Result]')[0]
        for b, d in re.findall(r'\[Eval_block_(\d+)\]\s*\n\s*(\{.*\})', test):
            m.setdefault(t, {})[int(b)] = ast.literal_eval(d)
    return m


def ra_la_h(m, t, metric):
    ra = np.mean([m[t][b][metric] for b in range(t + 1)])
    la = np.mean([m[b][b][metric] for b in range(t + 1)])
    return ra, la, 2 * ra * la / (ra + la)


def seen_unseen(m, T):
    """Hit@10 of the final model on seen / unseen targets of all blocks, and the two target counts."""
    out = []
    for key, n in (('H@10_seen', 'n_seen'), ('H@10_unseen', 'n_unseen')):
        total = sum(m[T][b][n] for b in m[T])
        out += [sum(m[T][b][key] * m[T][b][n] for b in m[T]) / total, total]
    return out[0], out[2], out[1], out[3]


def load(root, stream, row, T):
    runs = []
    for p in sorted((Path(root) / stream / row).glob('log_rs*.txt')):
        m = test_matrix(p.read_text(errors='replace'))
        if T in m and len(m[T]) == T + 1:
            runs.append(m)
    return runs


def cell(values):
    return f'{np.mean(values):.4f}±{np.std(values):.4f}'


def table(header, rows):
    print('| ' + ' | '.join(header) + ' |\n|' + '---|' * len(header))
    for r in rows:
        print('| ' + ' | '.join(r) + ' |')
    print()


def main(root):
    for heading, spec in (('Main table', MAIN), ('Language item vectors for every method', MAIN_LM)):
        for stream, (name, T) in STREAMS.items():
            for metric, label in (('H@10', 'Hit@10'), ('N@10', 'NDCG@10')):
                rows = []
                for row, title in spec:
                    runs = load(root, stream, row, T)
                    if runs:
                        v = np.array([[ra_la_h(m, t, metric) for t in range(1, T + 1)] for m in runs])   # seed, block, (RA, LA, H)
                        rows.append([f'{title} (n={len(runs)})'] + [cell(v[:, t, k]) for t in range(T) for k in range(3)])
                if rows:
                    print(f'## {heading}, {name}, {label}')
                    table(['Method'] + [f'B{t} {k}' for t in range(1, T + 1) for k in ('RA', 'LA', 'H')], rows)
    for title, spec in (('Ablation of the prompt pool (Hit@10, last block)', ABLATION),
                        ('ID item vectors (Hit@10, last block)', ID_TABLE)):
        rows = []
        for row, label in spec:
            r = [label]
            for stream, (_, T) in STREAMS.items():
                runs = load(root, stream, row, T)
                v = np.array([ra_la_h(m, T, 'H@10') for m in runs]) if runs else None
                r += [cell(v[:, k]) for k in range(3)] if runs else ['-'] * 3
            rows.append(r)
        print(f'## {title}')
        table(['Row'] + [f'{n} {k}' for n, _ in STREAMS.values() for k in ('RA', 'LA', 'H')], rows)
    rows, counts = [], ['# of targets']
    for row, label in MAIN:
        r = [label]
        for stream, (_, T) in STREAMS.items():
            runs = load(root, stream, row, T)
            if not runs:
                r += ['-', '-']
                continue
            v = np.array([seen_unseen(m, T) for m in runs])
            r += [f'{v[:, 0].mean():.4f}', f'{v[:, 1].mean():.4f}']
            if row == MAIN[-1][0]:
                counts += [f'{int(v[0, 2]):,}', f'{int(v[0, 3]):,}']
        rows.append(r)
    print('## Seen and unseen targets, final model (Hit@10)')
    table(['Method'] + [f'{n} {k}' for n, _ in STREAMS.values() for k in ('seen', 'unseen')], rows + [counts])


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'results')
