# 인디 Top100 유사성

숭실대 AI데이터분석및실습(21501755) Final Tutorial · **김관호 · 주재찬** · 마감 2026-12-21

멜론 2026년 9월 인디 월간 Top100(`GN0500`) 100곡의 공통점을 본다. 곡 하나당 표 한 행이다. 공유 노트북은 [analysis.ipynb](analysis.ipynb), 일정은 [plan.md](plan.md)이다.

## 시작하기

저장소 루트에서 의존성을 설치한다.

```bash
pip install -r requirements.txt
```

`data/songs_analysis.parquet`가 있으면 음원과 MERT 추론 없이 노트북을 위에서부터 실행한다. 11절에서 유사 문장과 거리 가설을 적고, 그 절의 결론에서 귀무가설 기각 여부를 읽는다.

```python
import pandas as pd

analysis_df = pd.read_parquet('data/songs_analysis.parquet')
analysis_df[['rank', 'title', 'artist', 'tempo_bpm', 'vocals']].head()
```

한 행에는 원본 31열, 표준화 음향, PCA 좌표, 소스 비중, 하이라이트 시각, 6×768 MERT 시퀀스, 이웃 요약이 함께 있다. 표를 특징 파일에서 다시 만들 때는 `python src/preprocess_and_eda.py`를 쓴다.

## 이번 가설

11절은 상위권에서 유사하다고 본 특징이 하위권에도 있는지를 순위 가중 거리로 본다. 카파는 유사 문장이 사람과 컴퓨터에 같이 적용되는지만 확인하고, 본 가설이 아니다. 카파는 0.0000이다.

| 항목 | 내용 |
| --- | --- |
| 연구 질문 | 상위권에서 유사하다고 본 특징이 하위권에도 있는가 |
| 귀무가설 | 그 특징이 하위권에는 없다 |
| 대립가설 | 임계값 안 51–100위 곡 수가 순위를 섞었을 때보다 많다 |
| 거리 | 1–50위만으로 표준화한 여덟 특징. 가중은 `51 - 순위` |
| 임계값 | 1–50위 거리의 90백분위수. 포함 곡 수를 보고 다시 고르지 않음 |
| 검정 | 순위 라벨 9,999번, 씨앗 0. 더 많이 포함되는 방향의 p를 0.05과 비교 |
| 결과 | 포함 34곡, 귀무 평균 43.0, p 0.9872. 귀무가설을 기각하지 않음 |

사람 표시는 이 거리의 정답이 아니다. 결과를 순위의 원인으로 읽지 않는다. 하이라이트 분위기 거리의 이전 순열과 부록 A·B는 11절 결론이 아니다.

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
  I --> J[11절 순위 가중 거리 검정]
  J --> K[부록: 군집 · 순위별 평균]
```

1. 차트, librosa 특징, Demucs 소스 비중을 곡 ID로 맞추고 100곡 × 31열을 확인한다.
2. 음향 6개는 Z-score 뒤 PCA로, 소스 4개는 제곱근 변환 뒤 구성으로 본다.
3. 로컬 음원에서 반복성과 에너지로 하이라이트 10초를 고르고, 전후를 포함한 30초를 MERT 6×768로 남긴다.
4. 원본과 가공값을 `analysis_df` 한 표로 저장한다.
5. 분포, 상관, 세 관점의 이웃을 본 뒤 11절에서 순위 가중 거리를 검정한다.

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
