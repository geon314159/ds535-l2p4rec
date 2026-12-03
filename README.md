# L2P4Rec

DS535 프로젝트의 실험 코드입니다. 우리 방법(L2P4Rec)과 비교 방법(Retraining, Fine-tuning, Replay, ADER, RAIE, CSTRec)을
Amazon Reviews 2023의 두 데이터(Video Games, Movies & TV)에서 학습하고 평가합니다.

## 1. 무엇을 하는 코드인가

- 데이터를 시간 순서로 여러 블록으로 나눕니다. 블록 0으로 모델을 먼저 학습하고, 이후 블록이 올 때마다 모델을 이어서 학습합니다.
- 블록을 하나 학습할 때마다 지금까지 본 모든 블록의 시험 데이터로 평가합니다.
  - RA: 지금 모델이 지금까지의 블록들에서 내는 평균 성능 (예전 것을 얼마나 기억하는가)
  - LA: 각 블록을 학습한 직후 그 블록에서 낸 성능의 평균 (새것을 얼마나 잘 배우는가)
  - H: RA와 LA의 조화 평균
- L2P4Rec은 블록 0 뒤에 SASRec 본체를 고정하고, 작은 프롬프트 묶음(프롬프트 풀)과 출력 쪽 아이템 벡터만 학습합니다.
  아이템 벡터는 아이템 설명 글을 언어 모델로 임베딩한 값에서 만듭니다.

## 2. 설치

Python 3.10에서 아래를 실행합니다. 논문의 실행은 실행 하나당 GPU 하나를 썼습니다.

    pip install -r requirements.txt

## 3. 데이터 준비

1. Amazon Reviews 2023에서 파일 네 개를 받습니다:
   `Video_Games.csv.gz`, `Movies_and_TV.csv.gz` (평점 파일), `meta_Video_Games.jsonl.gz`, `meta_Movies_and_TV.jsonl.gz` (아이템 정보).
2. 블록 파일을 만듭니다.

       python data_prep/build_video_games.py Video_Games.csv.gz   datasets/amazon_vg_gts
       python data_prep/build_movies_tv.py   Movies_and_TV.csv.gz datasets/amazon_movies_gts

3. 아이템 설명 글을 만들고 SFR-Embedding-Mistral로 임베딩합니다 (L2P4Rec과 그 변형에만 필요).

       python data_prep/build_item_texts.py datasets/amazon_vg_gts     meta_Video_Games.jsonl.gz   texts_vg.tsv
       python data_prep/build_item_texts.py datasets/amazon_movies_gts meta_Movies_and_TV.jsonl.gz texts_movies.tsv
       python data_prep/embed_items.py texts_vg.tsv     parts_vg     0 1
       python data_prep/embed_items.py texts_vg.tsv     parts_vg     merge 1 data/Z_vg.npy
       python data_prep/embed_items.py texts_movies.tsv parts_movies 0 1
       python data_prep/embed_items.py texts_movies.tsv parts_movies merge 1 data/Z_movies.npy

## 4. 실행

    bash scripts/run.sh <데이터> <행> <시드> [gpu]     # 논문 표의 한 행을 시드 하나로
    bash scripts/run_all.sh [gpu]                      # 모든 행, 두 데이터, 시드 0~2, 끝나면 표 출력
    python scripts/summarize.py results                # 로그에서 논문의 표를 다시 만듦

- `<데이터>`: `vg` (Video Games) 또는 `movies` (Movies & TV)
- `<행>`: 아래 표의 이름

| 행 | 내용 |
|---|---|
| `retrain` | Retraining: 블록마다 블록 0 모델에서 다시 시작해 그동안의 데이터 전부로 학습 |
| `ft` | Fine-tuning: 새 블록 데이터만으로 이어서 학습 |
| `replay2`, `replay10` | Replay: 지난 학습 시퀀스의 2%, 10%를 저장해 함께 학습 |
| `ader2`, `ader10` | ADER: 저장한 예시에 지식 증류를 더함 |
| `raie` | RAIE |
| `cstrec` | CSTRec |
| `l2p4rec` | L2P4Rec (우리 방법) |
| `nopool`, `oneprompt`, `random` | 프롬프트 풀 분석: 풀 없음, 프롬프트 하나, 무작위 선택 |
| `id_nopool`, `id_pool` | 언어 임베딩 대신 ID 아이템 벡터를 쓴 L2P4Rec |

실행 결과는 `results/<데이터>/<행>/` 아래에 생깁니다: 로그 `log_rs<시드>.txt`, 블록별 RA / LA / H 표 `cl_result_rs<시드>.csv`.

블록 0 모델은 여러 방법이 같이 씁니다. 처음 필요한 실행이 학습해서 `results/<데이터>/block0/`에 저장하고,
같은 시드의 다음 실행들은 그 파일을 불러옵니다. 그래서 한 데이터·시드에서는 `ft`와 `nopool`을 먼저 돌리면 좋습니다.

하이퍼파라미터를 바꿔 보려면 환경 변수 `EXTRA_ARGS`로 넘깁니다. 예: `EXTRA_ARGS="--out_lr 1e-4" bash scripts/run.sh movies l2p4rec 0`

## 5. 파일 구성

| 파일 | 내용 |
|---|---|
| `main.py` | 블록을 차례로 도는 전체 흐름: 데이터, 학습, 버퍼 갱신, 평가 |
| `config.py` | 옵션과 기본값 |
| `train_utils.py`, `eval_utils.py` | 한 블록의 학습과 조기 종료; Hit / MRR / NDCG, RA, LA, H 계산 |
| `data_loader.py`, `gts_split.py` | 블록의 학습 창, 검증·시험 타깃, 음성 샘플링 |
| `models/SASRec.py` | CSTRec을 뺀 모든 방법의 본체. L2P4Rec의 프롬프트 경로 포함 |
| `cl/l2p.py` | 프롬프트 풀: 키로 프롬프트를 고르는 부분과 키 맞추기 손실 |
| `models/item_table.py`, `models/lm_item_emb.py` | 고정된 입력 아이템 벡터; 글 임베딩에서 만드는 아이템 벡터 |
| `cl/replay.py`, `cl/ader.py`, `cl/raie.py`, `models/CSR.py` | Replay·Retraining, ADER, RAIE, CSTRec |
| `data_prep/` | 공개 데이터에서 블록, 아이템 글, 글 임베딩을 만드는 스크립트 |
| `tests/test_basic.py` | CPU에서 몇 초 걸리는 간단한 확인 (`python tests/test_basic.py`) |

## 6. 참고

- 모든 방법은 같은 손실(음성 샘플을 쓴 binary cross-entropy)로 학습합니다.
- RAIE(`cl/raie.py`)와 CSTRec(`models/CSR.py`)은 각 논문의 공식 코드를 옮긴 것입니다.
- 코드의 주석과 옵션 설명은 영어입니다.
