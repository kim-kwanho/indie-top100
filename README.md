# 인디 Top100 유사성

숭실대 AI데이터분석및실습(21501755) Final Tutorial  
**김관호 · 주재찬**  
마감: 2026-12-21

멜론 2026년 9월 인디 월간 Top100(`GN0500`)에서 곡들의 음향적 공통점을 탐색한다. 빠르기·에너지·음색을 요약한 librosa 특징, Demucs 소스 구성, 사전학습 음악 모델 MERT의 표현을 비교해 가설을 구체화한다.

기본 관측 단위는 **곡 1개 = 표 1행**이다. 수집·추출 원본은 보존하고, 분석에서 쓰는 원본 특징과 가공값은 **하나의 `analysis_df`**로 연결한다. 제출물은 GitHub Pages의 노트북·HTML이며, 과제 요건과 일정은 [plan.md](plan.md)에 있다.

## 분석 흐름

```text
차트·librosa 특징·Demucs 소스 비중
                 ↓ 곡 ID 대조·범위·결측·구성비 검증
           원본 100곡 × 31열
                 ├─ 음향 6개 → Z-score → PCA 2D·3D
                 ├─ 소스 4개 → 제곱근 변환 → 구성 비교
로컬 음원 ─ MERT 파일럿·고정 설정 추출 → 음악 벡터
                 ↓ 곡 ID 일대일 결합
        analysis_df → data/songs_analysis.parquet
                 ↓
        분포·상관·표현별 이웃·검토 후보
                 ↓
         연구 질문 확정 → 가설검정·해석
```

PCA 좌표는 음향 특징의 요약이며 MERT는 음악 표현을 추가하는 방법이다. 새 열을 모두 하나의 거리 계산에 넣지 않고 음향·소스·MERT를 구분해 비교한다. 순위는 음악 거리의 입력에서 제외하고, 가공 설정을 순위와의 유의성으로 고르지 않는다.

## 시작하기

저장소 루트에서 실행한다.

```bash
pip install -r requirements.txt
```

[analysis.ipynb](analysis.ipynb)를 위에서부터 실행하면 입력 검증과 기존 EDA, 통합 분석표 작성 과정을 따라갈 수 있다. 기존 재실행 명령 `python src/preprocess_and_eda.py`도 통합 데이터 가공 진입점으로 사용한다.

만들어진 분석표는 다음과 같이 읽는다.

```python
import pandas as pd

analysis_df = pd.read_parquet('data/songs_analysis.parquet')
analysis_df[['rank', 'title', 'artist', 'tempo_bpm', 'vocals']].head()
```

한 행에는 원본 31열, 표준화 음향 특징, PCA 좌표, 변환한 소스 비중, MERT 벡터, QA 표시와 곡별 이웃 요약을 함께 둔다. Parquet는 MERT 같은 벡터 열을 자료형과 함께 저장한다. 분석에서 실제 사용할 열은 질문에 맞춰 선택한다. 원래 단위의 평균 차이를 물을 때는 표준화값이나 PCA 점수로 바꾸지 않는다.

MERT 추출에는 로컬 음원이 필요하다. 먼저 3~5곡에서 처리·차원·시간을 확인하고 모델 revision·layer·구간·집계 규칙을 고정한 뒤 전곡으로 확대한다. 실행 상태와 실패 사유를 확인하며, 실패한 벡터를 0으로 채우지 않는다. 분산된 짧은 구간의 평균 벡터는 곡의 표본 요약이고 하이라이트 Sequence는 아니다.

### MERT를 음원에서 다시 추출하기

배포된 통합 Parquet를 읽거나 그 안의 벡터로 분석표를 다시 만들 때는 모델 추론이 필요하지 않다. 음원에서 새로 추출할 때만 MERT 의존성을 설치한다.

```bash
pip install -r requirements-mert.txt
```

음원을 `audio/{melon_song_id}.mp3` 형태로 둔 경우, 아래 명령으로 세 곡을 먼저 확인한다. `--audio-dir`는 실제 음원 폴더로 지정하며, 폴더가 여러 개면 같은 옵션을 반복할 수 있다.

```bash
python src/extract_mert_features.py --chart data/songs.csv --audio-dir audio --cache ../audio_job/mert_cache.parquet --model-cache ../.tools/hf_cache --ranks 1,25,50 --threads 4
```

파일럿의 추출 상태와 소요 시간을 확인한 뒤 같은 명령에서 `--ranks 1,25,50`을 빼면 100곡을 처리한다. 음원 내용 해시와 추출 설정이 같은 성공 행은 캐시에서 재사용한다. 캐시는 실행 재개를 위한 로컬 작업 파일이며 분석 인계 파일과 구분한다. 모델과 캐시를 이미 내려받은 환경에서는 `--offline`을 추가할 수 있다.

추출 후 캐시를 곡 ID로 연결해 최종 분석표를 만든다.

```bash
python src/preprocess_and_eda.py --mert-cache ../audio_job/mert_cache.parquet
```

사용 모델은 `m-a-p/MERT-v1-95M`의 고정 revision이다. 24 kHz로 처리한 5초 구간을 곡 길이의 15·30·50·70·85% 위치에서 가져온다. 마지막 은닉층을 시간 평균하고 각 구간을 L2 정규화한 뒤, 구간 평균을 다시 L2 정규화한다. 설정·행별 fingerprint·벡터 차원과 유한값을 검사하므로 다른 설정의 캐시를 섞어 사용하지 않는다. 음원 길이가 기존 librosa 입력과 2초 넘게 다르면 자동 삭제하지 않고 검토 표시를 남긴다.

## 데이터와 디렉터리

| 위치 | 역할 |
| --- | --- |
| `data/songs.csv` | 차트와 곡 식별 정보 |
| `data/features_merged_1_100.csv` | librosa와 소스 비중을 합친 100곡·31열 입력 |
| `data/features_librosa_*.csv`, `data/features_stem_*.csv` | 수집·추출·병합 검증을 재현하는 입력 |
| `data/midi_pilot_check.csv`, `data/stem_proportion_pilot.csv` | 추출 방법 파일럿 기록 |
| `data/songs_analysis.parquet` | 후속 EDA·가설검정에 인계할 통합 분석표 |
| `data/*QA.md`, `data/REPORT_LIBROSA_51_100.md` | 추출·병합 점검 기록 |
| `analysis.ipynb` | 공유 분석 노트북 |
| `stem_wrangling.ipynb` | 소스 비중의 병합 전 정제 |
| `analysis/` | 초기 탐색 그림과 분석 설명. 현재 변환·모델 설정은 최종 Parquet 메타데이터에 보관 |
| `src/` | 추출·검증·가공 코드 |
| `docs/` | 역할 분담·가설검정 절차 |

수집·추출 단계의 입력 CSV 10개를 보존한다. 분석 단계에서 만들던 표준화·좌표·곡 쌍 거리·군집 요약 CSV는 통합표와 노트북 출력으로 대체한다. 곡 쌍 거리는 필요할 때 통합표의 해당 표현에서 다시 계산한다.

## 소스 비중을 만든 과정

악기 비중 추출 후보로 MIDI 파일럿 3곡을 확인했지만 모두 단일 `Electric Piano`로 나와 악기 구성 표를 만들 수 없었다. 이후 Demucs가 분리한 `vocals`, `drums`, `bass`, `other`의 에너지 비중을 사용했다.

네 비중은 합이 1인 구성비다. `other`는 기타(guitar)만이 아니라 나머지 소스다. 네 값을 독립된 네 악기 변수로 해석하지 않고, 전체 구성의 차이를 Hellinger 거리로 비교한다. 에너지 비중은 악기 개수나 청각적 중요도와 같지 않다.

추출·병합을 다시 확인하려면 다음을 실행한다.

```bash
python src/merge_and_validate_features.py
python src/validate_stem_features.py
python src/merge_stem_and_librosa.py
```

음원에서 다시 추출하는 코드는 `src/extract_librosa_1_50.py`, `src/extract_librosa_51_100.py`, `src/extract_stem_proportions.py`다. Demucs·MIDI 파일럿은 각 추출 도구의 설치 환경이 필요하다.

## 검토와 해석 기준

- 곡 ID로 차트·librosa·소스 표를 일대일 연결하고 원본 수치가 유지되는지 확인한다.
- 결측·무한값·ID 불일치·소스 범위 오류는 원인을 확인한다. IQR 밖 값과 특이한 이웃은 검토 표시이며 자동 삭제·대체 기준이 아니다.
- PCA 2D·3D는 표현의 일부를 보여준다. 그림의 가까움과 원래 특징 공간의 거리를 구분한다.
- `highlight_repeat`는 반복 횟수가 아니라 크로마 유사도 점수다. `highlight_start_sec`에는 기존 시간 변환의 한계가 있어 실제 후렴 시작으로 단정하지 않는다.
- 곡별 평균·표준편차와 MERT 평균 벡터에는 시간 순서가 없다. Sequence·반복 위치·위치 가중치는 별도의 추출·검증이 필요하다.
- 같은 자료의 EDA에서 고른 가설은 탐색적 검정으로 보고한다. 순위와 특징의 연관성을 인기의 원인으로 해석하지 않는다.

## 협업 문서

| 문서 | 내용 |
| --- | --- |
| [역할 분담](docs/wrangling_role_split.md) | 재찬의 통합표 가공과 관호의 가설검정 인계 |
| [EDA 기준](analysis/EDA_NOTES.md) | 원본·파생값의 구분과 곡 관계 해석 |
| [가설검정 파이프라인](docs/hypothesis_testing_pipeline.md) | 입력 계약, 가설 명세, 검정과 결론 작성 |
| [과제 계획](plan.md) | 주제·일정·제출 요건 |

공유 노트북은 한 번에 한 사람이 수정하고 개인 실험용 `workspace_*.ipynb`·`*.local.ipynb`는 로컬에서만 사용한다.

저장소에는 수치 특징 CSV·통합 Parquet, 코드·노트북, 그림과 문서를 올린다. 음원·MIDI·Demucs 파형·모델 가중치는 올리지 않는다. 팀 음원은 [Google Drive](https://drive.google.com/drive/folders/1z-rfdb1jnYziGA6kTZAYu-e1DWyJVyDI)에 있으며 로컬 파일명은 `{melon_song_id}.mp3` 또는 `.wav`, `.flac`다.
