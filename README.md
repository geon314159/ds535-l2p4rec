# L2P4Rec

DS535 프로젝트의 실험 코드입니다. L2P4Rec(Ours)과 비교 방법(Retraining, Fine-tuning, Replay, ADER, RAIE, CSTRec)을
Amazon Reviews 2023의 두 데이터(Video Games, Movies & TV)에서 학습하고 평가합니다.

## 1. 설치

Python 3.10

    pip install -r requirements.txt

## 2. 데이터 준비

1. Amazon Reviews 2023에서 파일 네 개를 받습니다:
   `Video_Games.csv.gz`, `Movies_and_TV.csv.gz`, `meta_Video_Games.jsonl.gz`, `meta_Movies_and_TV.jsonl.gz`
2. 블록 파일을 만듭니다.

       python data_prep/build_video_games.py Video_Games.csv.gz   datasets/amazon_vg_gts
       python data_prep/build_movies_tv.py   Movies_and_TV.csv.gz datasets/amazon_movies_gts

3. 아이템 설명 글을 만들고 SFR-Embedding-Mistral로 임베딩합니다.

       python data_prep/build_item_texts.py datasets/amazon_vg_gts     meta_Video_Games.jsonl.gz   texts_vg.tsv
       python data_prep/build_item_texts.py datasets/amazon_movies_gts meta_Movies_and_TV.jsonl.gz texts_movies.tsv
       python data_prep/embed_items.py texts_vg.tsv     parts_vg     0 1
       python data_prep/embed_items.py texts_vg.tsv     parts_vg     merge 1 data/Z_vg.npy
       python data_prep/embed_items.py texts_movies.tsv parts_movies 0 1
       python data_prep/embed_items.py texts_movies.tsv parts_movies merge 1 data/Z_movies.npy

## 3. 실행

    bash scripts/run.sh <데이터> <행> <시드> [gpu]     # 논문 표의 한 행, 시드 하나
    bash scripts/run_all.sh [gpu]                      # 모든 행, 두 데이터, 시드 0~2
    python scripts/summarize.py results                # 로그에서 논문의 표 만들기

- `<데이터>`: `vg` (Video Games), `movies` (Movies & TV)
- `<행>`: 아래 표의 Row
- 결과: `results/<데이터>/<행>/` 의 `log_rs<시드>.txt`, `cl_result_rs<시드>.csv`
- `lm_` 로 시작하는 행: 비교 방법의 ID 아이템 벡터를 L2P4Rec 과 같은 언어 아이템 벡터로 바꾼 실행입니다. `lm_cstrec` 은 CSTRec 의 기본 설정이고, `run_all.sh` 는 Video Games 에서만 돌립니다.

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

## 4. 파일 구성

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
