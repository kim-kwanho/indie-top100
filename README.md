# 인디 Top100 유사성

숭실대 AI데이터분석및실습(21501755) Final Tutorial · **김관호 · 주재찬** · 마감 2026-12-21

멜론 2026년 9월 인디 월간 Top100(`GN0500`)에서 상위권 프로필과 가깝지만 순위가 낮은 곡을 탐색한다. 곡 하나당 표 한 행이다. 공유 노트북은 [analysis.ipynb](analysis.ipynb), 일정은 [plan.md](plan.md)이다.

## 시작하기

저장소 루트에서 의존성을 설치한다.

```bash
pip install -r requirements.txt
```

`data/songs_analysis.parquet`가 있으면 음원과 MERT 추론 없이 노트북을 위에서부터 실행한다. 연구 질문·프로필 검정·후보 결과는 노트북 11절과 21–25절에 있다. `MERT_CACHE`는 별도 MERT 캐시를 다시 읽을 때만 설정하며, 값이 없으면 Parquet에 저장된 시퀀스를 쓴다.

```python
import pandas as pd

analysis_df = pd.read_parquet('data/songs_analysis.parquet')
analysis_df[['rank', 'title', 'artist', 'tempo_bpm', 'vocals']].head()
```

한 행에는 원본 31열, 표준화 음향, PCA 좌표, 소스 비중, 하이라이트 시각, 6×768 MERT 시퀀스, 이웃 요약이 함께 있다. 표를 특징 파일에서 다시 만들 때는 `python src/preprocess_and_eda.py`를 쓴다.

## 연구 질문과 후보 점수

연구 질문은 “상위권(1–50위) 곡의 공통 특징을 정의하고, 이 특징과 가깝지만 순위가 낮은 하위권(51–100위) 곡을 찾을 수 있는가?”이다. **과소평가 후보**는 상위권 프로필과의 유사도 순위는 높지만 차트 순위가 낮은 곡이라는 조작적 정의이며, 실제 과소평가나 음악적 가치를 증명하지 않는다.

사람 기준 9개 특징은 바꾸지 않는다. 소스 비중은 제곱근 변환한 뒤 거리 눈금으로 표준화하고, 소스 단독 민감도 비교에는 Hellinger 거리를 쓴다. 프로필 거리는 상위권 50곡과 각 하위권 곡의 평균 거리다. 지도 점수는 가수 연결 그룹을 분리한 반복 교차검증의 OOF 점수만 사용한다. 각 기준의 하위권 상위 5곡을 합치고, 두 기준에 함께 든 곡을 먼저 살펴본다.

| 검증 | 결과 | 해석 |
| --- | --- | --- |
| 상위권 응집도 | 곡 단위 p=0.0394; 가수 구성 고정 p=0.0683 | 가수 구성 민감도가 있어 강한 프로필 근거로 단정하지 않음 |
| 순위 분류 | 로지스틱 AUC 0.404, 랜덤 포레스트 0.417; 순열 p=0.941, 0.922 | 우연 기준보다 나은 구분 근거 없음. OOF 점수는 탐색 순위 |
| 후보 합의 | 9곡의 합집합, 두 점수 교집합 1곡 | 후보 목록이며 과소평가 증명이 아님 |
| 관점 안정성 | 음향·소스 Jaccard 0.429, MERT 0.111 | 후보가 관점에 따라 달라짐 |

후보 확인을 위해 후보와 비후보 대조 곡을 섞은 블라인드 청취를 준비한다. Cohen’s kappa는 두 평가자의 독립 판정 일치도를 평가하는 용도이며, 라벨 수집 전에는 계산하지 않는다.

## 분석 흐름

```mermaid
flowchart TD
  A[차트 · librosa · 소스 비중] --> B[100곡 × 31열 검증]
  B --> C[음향 6개 표준화 · PCA]
  B --> D[소스 4개 구성]
  E[로컬 음원] --> F[하이라이트 10초]
  F --> G[전후 30초 · MERT 6×768]
  C --> H[analysis_df]
  D --> H
  G --> H
  H --> I[분포 · 상관 · 세 관점 이웃]
  I --> J[상위권 50곡 프로필]
  J --> L[응집도 순열검정]
  J --> M[프로필 거리 · OOF 점수]
  L --> N[하위권 후보 합집합]
  M --> N
  N --> O[관점별 Jaccard · 블라인드 청취]
  O --> K[결론: 탐색 후보와 한계]
```

1. 차트, librosa 특징, Demucs 소스 비중을 곡 ID로 맞추고 100곡 × 31열을 확인한다.
2. 음향 6개는 Z-score 뒤 PCA로, 소스 4개는 제곱근 변환 뒤 구성으로 본다.
3. 로컬 음원에서 반복성과 에너지로 하이라이트 10초를 고르고, 전후를 포함한 30초를 MERT 6×768로 남긴다.
4. 원본과 가공값을 `analysis_df` 한 표로 저장한다.
5. 상위권 프로필의 응집도를 검정하고, 두 기준으로 하위권 후보를 정한 뒤 관점 안정성과 블라인드 청취를 확인한다.

세 거리의 눈금은 서로 다르다. 한 거리 계산에 열을 모두 넣지 않는다. 순위는 거리의 입력이 아니다.

| 관점 | 거리 |
| --- | --- |
| 전곡 음향 | 표준화한 여섯 특징의 유클리드 거리 |
| 소스 구성 | 네 비중의 Hellinger 거리 |
| 하이라이트 MERT | 같은 상대 위치 여섯 구간의 코사인 거리를 평균 |

## 음원에서 하이라이트와 MERT를 다시 뽑을 때

배포된 Parquet를 읽는 실행에는 이 단계가 필요 없다. 음원에서 새로 뽑을 때만 `pip install -r requirements-mert.txt`를 설치한다. 음원 파일명은 `audio/{melon_song_id}.mp3`이다. `.wav`, `.flac`도 읽는다.

1. 하이라이트를 계산한다. 10초 크로마의 반복성과 에너지를 보고, 전후 30초가 가능한 후보 중 하나를 고른다. 중심이 `h`이면 여섯 구간의 시작은 `h−15, h−10, h−5, h, h+5, h+10`초다.

```bash
python src/extract_highlight_context.py --chart data/songs.csv --audio-dir audio --output ../audio_job/highlight_context_1_100_detections.json --workers 2
```

2. 그 결과를 MERT로 수치화한다. 모델은 `m-a-p/MERT-v1-95M`의 고정 revision이다. 5초 구간을 24 kHz로 넣고, 마지막 은닉층을 구간 안에서 평균한 뒤 각각 L2 정규화한다. 여섯 벡터는 시간 순서를 유지하고 다시 평균하지 않는다.

```bash
python src/extract_mert_context.py --chart data/songs.csv --audio-dir audio --detections ../audio_job/highlight_context_1_100_detections.json --cache ../audio_job/mert_context_1_100_cache.parquet --model-cache ../.tools/hf_cache --threads 4
```

3. 캐시를 곡 ID로 붙여 통합표를 만든다.

```bash
python src/preprocess_and_eda.py --mert-cache ../audio_job/mert_context_1_100_cache.parquet
```

다섯 곡(1·4·49·63·84위)만 먼저 보려면 두 명령에 `--ranks 1,4,49,63,84`를 붙인다. 이미 받은 모델은 `--offline`을 쓸 수 있다. 탐지 JSON과 캐시는 재개용 로컬 파일이며 저장소에 올리지 않는다. 실패한 시퀀스는 0으로 채우지 않는다.

## 데이터

| 위치 | 역할 |
| --- | --- |
| `data/songs.csv` | 차트와 곡 ID |
| `data/features_merged_1_100.csv` | librosa와 소스 비중을 합친 100곡·31열 |
| `data/features_librosa_*.csv`, `data/features_stem_*.csv` | 수집·추출 입력. 순위별 librosa 스크립트는 제거했고 결과 CSV만 둔다 |
| `data/midi_pilot_check.csv`, `data/stem_proportion_pilot.csv` | 추출 방법 파일럿 기록 |
| `data/songs_analysis.parquet` | EDA와 가설검정에 쓰는 통합표 |
| `data/*QA.md`, `data/REPORT_LIBROSA_51_100.md` | 추출·병합 점검 기록 |
| `analysis.ipynb` | 공유 분석 노트북 |
| `highlight_context_pilot.ipynb` | 하이라이트 설정을 확인한 5곡 파일럿 |
| `stem_wrangling.ipynb` | 소스 비중을 병합하기 전 정제 |
| `analysis/EDA_NOTES.md` | 원본과 가공값을 구분하는 설명 |
| `src/` | 추출·검증·가공 코드 |
| `docs/` | 역할 분담과 가설검정 절차 |

수집·추출 CSV 10개는 보존한다. 표준화, PCA 좌표, 곡 쌍 거리, 군집 요약은 통합표와 노트북 출력으로 본다.

## 소스 비중

MIDI 파일럿 3곡은 모두 단일 `Electric Piano`라 악기 구성 표가 되지 않았다. 이후 Demucs의 `vocals`, `drums`, `bass`, `other` 에너지 비중을 쓴다. 네 값의 합은 1이고, `other`는 기타 하나가 아니라 나머지 소스다. 곡 사이 차이는 Hellinger 거리로 본다.

```bash
python src/merge_and_validate_features.py
python src/validate_stem_features.py
python src/merge_stem_and_librosa.py
```

음원에서 소스 비중을 다시 뽑을 때만 `src/extract_stem_proportions.py`를 실행한다.

## 해석할 때

- 결측, 무한값, ID 불일치, 소스 범위 오류는 원인을 확인한다. IQR 밖 값과 특이한 이웃은 검토 표시이며 자동 삭제 기준이 아니다.
- PCA 그림의 가까움과 원래 특징 공간의 거리를 구분한다.
- 현재 하이라이트는 `highlight_center_sec_v2`이다. 원본의 `highlight_start_sec`와 `highlight_repeat`는 이전 기록이다.
- 하이라이트 선택에 에너지를 썼으므로, 중심 에너지가 높다는 사실만으로 별도 검증 결과를 만들지 않는다.
- MERT 6×768은 5초 구간의 순서를 보존한다. 구간 안의 음표 순서나 곡 전체의 반복 횟수는 이번 비교가 아니다.

## 문서와 저장

| 문서 | 내용 |
| --- | --- |
| [역할 분담](docs/wrangling_role_split.md) | 통합표 가공과 가설검정 인계 |
| [EDA 기준](analysis/EDA_NOTES.md) | 원본·파생값과 곡 관계 |
| [가설검정 파이프라인](docs/hypothesis_testing_pipeline.md) | 입력 계약, 가설 명세, 결론 작성 |
| [과제 계획](plan.md) | 주제, 일정, 제출 요건 |

공유 노트북은 한 번에 한 사람이 수정한다. `workspace_*.ipynb`와 `*.local.ipynb`는 로컬 전용이다.

저장소에는 수치 CSV, 통합 Parquet, 코드, 노트북, 문서를 둔다. 음원, MIDI, Demucs 파형, 모델 가중치, 추출 캐시는 제외한다. 팀 음원은 [Google Drive](https://drive.google.com/drive/folders/1z-rfdb1jnYziGA6kTZAYu-e1DWyJVyDI)에 있다.
