# L2P4Rec

Experiment code of the DS535 project. It trains and evaluates L2P4Rec (Ours) and the comparison methods
(Retraining, Fine-tuning, Replay, ADER, RAIE, CSTRec) on two Amazon Reviews 2023 datasets (Video Games, Movies & TV).

## 1. Installation

Python 3.10

    pip install -r requirements.txt

## 2. Data preparation

1. Download four files from Amazon Reviews 2023:
   `Video_Games.csv.gz`, `Movies_and_TV.csv.gz`, `meta_Video_Games.jsonl.gz`, `meta_Movies_and_TV.jsonl.gz`
2. Build the block files.

       python data_prep/build_video_games.py Video_Games.csv.gz   datasets/amazon_vg_gts
       python data_prep/build_movies_tv.py   Movies_and_TV.csv.gz datasets/amazon_movies_gts

3. Build the item texts and embed them with SFR-Embedding-Mistral.

       python data_prep/build_item_texts.py datasets/amazon_vg_gts     meta_Video_Games.jsonl.gz   texts_vg.tsv
       python data_prep/build_item_texts.py datasets/amazon_movies_gts meta_Movies_and_TV.jsonl.gz texts_movies.tsv
       python data_prep/embed_items.py texts_vg.tsv     parts_vg     0 1
       python data_prep/embed_items.py texts_vg.tsv     parts_vg     merge 1 data/Z_vg.npy
       python data_prep/embed_items.py texts_movies.tsv parts_movies 0 1
       python data_prep/embed_items.py texts_movies.tsv parts_movies merge 1 data/Z_movies.npy

## 3. Running

    bash scripts/run.sh <data> <row> <seed> [gpu]      # one row of the paper's tables, one seed
    bash scripts/run_all.sh [gpu]                      # every row, both datasets, seeds 0-2
    python scripts/summarize.py results                # the paper's tables from the logs

- `<data>`: `vg` (Video Games), `movies` (Movies & TV)
- `<row>`: a Row in the table below
- Output: `log_rs<seed>.txt` and `cl_result_rs<seed>.csv` in `results/<data>/<row>/`
- Rows starting with `lm_`: the comparison methods with the same language item vectors as L2P4Rec in place of their ID item vectors. `lm_cstrec` uses CSTRec's default settings, and `run_all.sh` runs it on Video Games only.

<div align="center">

| Row | Method |
|---|---|
| `retrain` | Retraining |
| `ft` | Fine-tuning |
| `replay2`, `replay10` | Replay (2%, 10%) |
| `ader2`, `ader10` | ADER (2%, 10%) |
| `raie` | RAIE |
| `cstrec` | CSTRec |
| `l2p4rec` | L2P4Rec (Ours) |
| `nopool`, `oneprompt`, `random` | w/o prompt pool, one shared prompt, random selection |
| `id_nopool`, `id_pool` | ID item vectors (w/o pool, with pool) |
| `lm_ft`, `lm_replay2`, `lm_replay10`, `lm_ader2`, `lm_ader10`, `lm_raie`, `lm_cstrec` | Comparison methods with language item vectors |

</div>

## 4. Files

<div align="center">

| File | Content |
|---|---|
| `main.py` | Main loop |
| `config.py` | Options |
| `train_utils.py`, `eval_utils.py` | Training, evaluation |
| `data_loader.py`, `gts_split.py` | Dataset, block split |
| `models/SASRec.py` | SASRec, L2P4Rec |
| `cl/l2p.py` | Prompt pool |
| `models/item_table.py`, `models/lm_item_emb.py` | Item vectors |
| `cl/replay.py` | Replay, Retraining |
| `cl/ader.py` | ADER |
| `cl/raie.py` | RAIE |
| `models/CSR.py` | CSTRec |
| `data_prep/` | Data preparation |
| `scripts/` | Run scripts, result tables |
| `tests/` | Basic checks |

</div>
